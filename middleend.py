from __future__ import annotations

import argparse
import importlib
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    ppx: float
    ppy: float
    fx: float
    fy: float
    model: str = ""
    coeffs: tuple[float, ...] = ()


@dataclass
class MiddleendConfig:
    depth_radius: int = 9
    min_valid_depth_count: int = 8
    output_unit: str = "mm"


def median_depth_near(depth_mm: np.ndarray, x: float, y: float, radius: int, min_count: int) -> tuple[float, int]:
    height, width = depth_mm.shape[:2]
    cx = int(round(x))
    cy = int(round(y))
    x1 = max(0, cx - radius)
    y1 = max(0, cy - radius)
    x2 = min(width, cx + radius + 1)
    y2 = min(height, cy + radius + 1)
    patch = depth_mm[y1:y2, x1:x2]
    valid = patch[patch > 0]
    if valid.size < min_count:
        return 0.0, int(valid.size)
    return float(np.median(valid)), int(valid.size)


def deproject_pixel(intrinsics: CameraIntrinsics, x: float, y: float, depth_mm: float) -> dict[str, float]:
    z_mm = float(depth_mm)
    x_mm = (float(x) - intrinsics.ppx) / intrinsics.fx * z_mm
    y_mm = (float(y) - intrinsics.ppy) / intrinsics.fy * z_mm
    return {
        "x_m": x_mm / 1000.0,
        "y_m": y_mm / 1000.0,
        "z_m": z_mm / 1000.0,
        "x_mm": x_mm,
        "y_mm": y_mm,
        "z_mm": z_mm,
    }


def label_from_record(record: dict[str, Any]) -> dict[str, Any] | None:
    match = record.get("matched_head")
    if not match:
        return None
    return {
        "class_id": match.get("class_id"),
        "class_name": match.get("class_name"),
        "label": match.get("label"),
        "confidence": match.get("confidence"),
    }


def solve_labeled_positions(
    records: list[dict[str, Any]],
    depth_mm: np.ndarray,
    intrinsics: CameraIntrinsics,
    cfg: MiddleendConfig | None = None,
) -> list[dict[str, Any]]:
    cfg = cfg or MiddleendConfig()
    outputs: list[dict[str, Any]] = []
    for idx, record in enumerate(records, start=1):
        axis = record.get("axis")
        item: dict[str, Any] = {
            "index": idx,
            "label": label_from_record(record),
            "handle_confidence": record.get("confidence"),
            "valid_axis": bool(axis is not None and axis.get("valid")),
            "axis_center_xy": None,
            "depth_mm": 0.0,
            "valid_depth_count": 0,
            "camera_position": None,
            "bbox_xyxy": record.get("bbox_xyxy"),
        }
        if axis is None or not axis.get("valid"):
            item["reject_reason"] = None if axis is None else axis.get("reject_reason")
            outputs.append(item)
            continue

        x, y = [float(v) for v in axis["center_xy"]]
        depth_value, valid_count = median_depth_near(
            depth_mm,
            x,
            y,
            cfg.depth_radius,
            cfg.min_valid_depth_count,
        )
        item["axis_center_xy"] = [x, y]
        item["depth_mm"] = depth_value
        item["valid_depth_count"] = valid_count
        if depth_value > 0:
            item["camera_position"] = deproject_pixel(intrinsics, x, y, depth_value)
        outputs.append(item)
    return outputs


def annotate_labeled_positions(image: np.ndarray, positions: list[dict[str, Any]]) -> np.ndarray:
    output = image.copy()
    for item in positions:
        center = item.get("axis_center_xy")
        if center is None:
            continue
        x, y = [int(round(v)) for v in center]
        pos = item.get("camera_position")
        label = item.get("label") or {}
        class_id = label.get("class_id", "NA")
        if pos is None:
            text = f"H{class_id}: no depth"
            color = (0, 0, 255)
        else:
            text = f"H{class_id}: X={pos['x_mm']:.0f} Y={pos['y_mm']:.0f} Z={pos['z_mm']:.0f}mm"
            color = (255, 255, 255)
        cv2.circle(output, (x, y), 5, (0, 0, 255), -1)
        cv2.putText(output, text, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
    return output


def depth_to_display(depth_mm: np.ndarray, max_mm: int = 2500) -> np.ndarray:
    clipped = np.clip(depth_mm.astype(np.float32), 0, max_mm)
    normalized = (clipped * 255.0 / max(1, max_mm)).astype(np.uint8)
    colored = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    colored[depth_mm == 0] = (0, 0, 0)
    return colored


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Middleend: convert backend pixel axes and labels to camera coordinates.")
    parser.add_argument("--setting", default="setting.json")
    parser.add_argument("--device", default="", help="Override backend detector device.")
    parser.add_argument("--conf", type=float, default=-1.0, help="Override YOLO confidence. <0 uses setting.")
    parser.add_argument("--yolo-imgsz", type=int, default=0, help="Override YOLO imgsz. 0 uses setting.")
    parser.add_argument("--frames", type=int, default=0, help="0 runs until closed.")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--out", default="runs/middleend_realsense")
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--json-out", default="")
    parser.add_argument("--serial", default="")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--depth-width", type=int, default=640)
    parser.add_argument("--depth-height", type=int, default=480)
    parser.add_argument("--depth-fps", type=int, default=30)
    parser.add_argument("--depth-radius", type=int, default=9)
    parser.add_argument("--min-valid-depth-count", type=int, default=8)
    parser.add_argument("--list-realsense", action="store_true", help="List RealSense devices and stream profiles, then exit.")
    return parser.parse_args()


def resolve_output_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def require_realsense() -> Any:
    try:
        rs = importlib.import_module("pyrealsense2")
    except ImportError as exc:
        raise SystemExit(
            "pyrealsense2 is required for the RealSense CLI. Install it with:\n"
            "  uv add pyrealsense2\n"
            "or:\n"
            "  .\\.venv\\Scripts\\python.exe -m pip install pyrealsense2\n"
            f"Original error: {exc}"
        ) from exc
    return cast(Any, rs)


def realsense_devices_summary(rs: Any) -> list[dict[str, Any]]:
    devices = []
    for dev in rs.context().query_devices():
        sensors = []
        for sensor in dev.query_sensors():
            profiles = []
            for profile in sensor.get_stream_profiles():
                if not profile.is_video_stream_profile():
                    continue
                video = profile.as_video_stream_profile()
                profiles.append(
                    {
                        "stream": str(profile.stream_type()),
                        "format": str(profile.format()),
                        "width": int(video.width()),
                        "height": int(video.height()),
                        "fps": int(profile.fps()),
                    }
                )
            sensors.append({"name": sensor.get_info(rs.camera_info.name), "profiles": profiles})
        devices.append(
            {
                "name": dev.get_info(rs.camera_info.name),
                "serial": dev.get_info(rs.camera_info.serial_number),
                "firmware": dev.get_info(rs.camera_info.firmware_version),
                "sensors": sensors,
            }
        )
    return devices


def format_profile_summary(devices: list[dict[str, Any]]) -> str:
    lines = []
    for dev in devices:
        lines.append(f"{dev['name']} serial={dev['serial']} firmware={dev['firmware']}")
        for sensor in dev["sensors"]:
            lines.append(f"  sensor: {sensor['name']}")
            for profile in sensor["profiles"]:
                lines.append(
                    f"    {profile['stream']} {profile['format']} "
                    f"{profile['width']}x{profile['height']}@{profile['fps']}"
                )
    return "\n".join(lines) if lines else "<no RealSense devices found>"


def enable_stream_pair(rs: Any, config: Any, args: argparse.Namespace, color_format: Any) -> None:
    config.enable_stream(rs.stream.color, args.width, args.height, color_format, args.fps)
    config.enable_stream(rs.stream.depth, args.depth_width, args.depth_height, rs.format.z16, args.depth_fps)


def start_realsense(args: argparse.Namespace):
    rs = require_realsense()
    devices = realsense_devices_summary(rs)
    if not devices:
        raise RuntimeError("No RealSense device found.")

    errors: list[str] = []
    color_formats = [rs.format.bgr8, rs.format.rgb8, rs.format.yuyv]
    for color_format in color_formats:
        pipeline = rs.pipeline()
        config = rs.config()
        if args.serial:
            config.enable_device(args.serial)
        try:
            enable_stream_pair(rs, config, args, color_format)
            profile = pipeline.start(config)
            align = rs.align(rs.stream.color)
            depth_scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
            return pipeline, align, depth_scale, color_format
        except Exception as exc:
            errors.append(f"color_format={color_format}: {exc}")
            try:
                pipeline.stop()
            except Exception:
                pass

    message = (
        "Failed to start RealSense with requested stream pair.\n"
        f"Requested color={args.width}x{args.height}@{args.fps}, "
        f"depth={args.depth_width}x{args.depth_height}@{args.depth_fps}.\n"
        "Tried color formats: bgr8, rgb8, yuyv.\n"
        "Errors:\n  "
        + "\n  ".join(errors)
        + "\nAvailable profiles:\n"
        + format_profile_summary(devices)
    )
    raise RuntimeError(message)


def color_frame_to_bgr(color_frame: Any, color_format: Any) -> np.ndarray:
    image = np.asanyarray(color_frame.get_data())
    fmt = str(color_format)
    if "rgb8" in fmt:
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    if "yuyv" in fmt or "yuy2" in fmt:
        return cv2.cvtColor(image, cv2.COLOR_YUV2BGR_YUY2)
    return image


def intrinsics_from_realsense(depth_frame: Any) -> CameraIntrinsics:
    intr = depth_frame.profile.as_video_stream_profile().intrinsics
    return CameraIntrinsics(
        width=int(intr.width),
        height=int(intr.height),
        ppx=float(intr.ppx),
        ppy=float(intr.ppy),
        fx=float(intr.fx),
        fy=float(intr.fy),
        model=str(intr.model),
        coeffs=tuple(float(v) for v in intr.coeffs),
    )


def main() -> int:
    args = parse_args()
    if args.list_realsense:
        rs = require_realsense()
        print(json.dumps(realsense_devices_summary(rs), ensure_ascii=False, indent=2))
        return 0

    from scripts.handle_axis_pipeline import HandleAxisPipeline, load_config, serialize_records

    cfg = load_config(PROJECT_ROOT / args.setting)
    if args.device:
        cfg.device = args.device
    if args.conf >= 0:
        cfg.conf = args.conf
    if args.yolo_imgsz > 0:
        cfg.yolo_imgsz = args.yolo_imgsz

    detector = HandleAxisPipeline(cfg, root=PROJECT_ROOT)
    middle_cfg = MiddleendConfig(depth_radius=args.depth_radius, min_valid_depth_count=args.min_valid_depth_count)
    out_dir = resolve_output_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = resolve_output_path(args.json_out) if args.json_out else out_dir / "middleend_positions.jsonl"
    json_file = json_path.open("w", encoding="utf-8")

    pipeline, align, depth_scale, color_format = start_realsense(args)
    frame_id = 0
    processed = 0
    try:
        for _ in range(max(0, args.warmup)):
            pipeline.wait_for_frames()

        while True:
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            color = color_frame_to_bgr(color_frame, color_format)
            depth_raw = np.asanyarray(depth_frame.get_data())
            depth_mm = np.round(depth_raw.astype(np.float32) * depth_scale * 1000.0).astype(np.uint16)
            intrinsics = intrinsics_from_realsense(depth_frame)

            need_render = (not args.no_preview) or (args.save_every > 0 and processed % args.save_every == 0)
            start = time.perf_counter()
            records, masks, head_boxes = detector.process_frame(color, return_masks=need_render)
            positions = solve_labeled_positions(records, depth_mm, intrinsics, middle_cfg)
            rendered = None
            if need_render:
                rendered = detector.render(color, records, masks, head_boxes, mode="class_axis_box_seg")
                rendered = annotate_labeled_positions(rendered, positions)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            item = {
                "frame": frame_id,
                "time": time.time(),
                "elapsed_ms": elapsed_ms,
                "intrinsics": asdict(intrinsics),
                "depth_scale": depth_scale,
                **serialize_records(records, head_boxes),
                "labeled_positions": positions,
            }
            json_file.write(json.dumps(item, ensure_ascii=False) + "\n")
            json_file.flush()

            if args.save_every > 0 and processed % args.save_every == 0:
                if rendered is not None:
                    cv2.imwrite(str(out_dir / f"middleend_{frame_id:06d}.png"), rendered)
                cv2.imwrite(str(out_dir / f"depth_vis_{frame_id:06d}.png"), depth_to_display(depth_mm))

            valid_positions = sum(1 for item in positions if item.get("camera_position") is not None)
            print(f"frame={frame_id} handles={len(records)} valid_positions={valid_positions} elapsed_ms={elapsed_ms:.1f}")

            if not args.no_preview and rendered is not None:
                cv2.imshow("middleend labeled camera coordinates", rendered)
                cv2.imshow("aligned depth", depth_to_display(depth_mm))
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break

            frame_id += 1
            processed += 1
            if args.frames and processed >= args.frames:
                break
    finally:
        json_file.close()
        pipeline.stop()
        if not args.no_preview:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
