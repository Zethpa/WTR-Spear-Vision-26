from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Iterator

import cv2

from scripts.handle_axis_pipeline import (
    IMAGE_SUFFIXES,
    HandleAxisPipeline,
    PipelineConfig,
    iter_images,
    load_config,
    resolve_path,
    serialize_records,
)


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Handle centerline and spearhead-class inference backend.")
    parser.add_argument("--setting", default="setting.json")
    parser.add_argument("--source", default=None, help="Image, image directory, video path, or camera index.")
    parser.add_argument("--out", default=None, help="Output directory for visualized images/video and JSON.")
    parser.add_argument("--mode", default=None, choices=["class_axis", "axis_box_seg", "class_axis_box_seg", "debug"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--show", action="store_true", help="Show OpenCV preview window for video/camera input.")
    parser.add_argument("--save-video", action="store_true", help="Save rendered video for video/camera input.")
    parser.add_argument("--max-frames", type=int, default=0, help="0 means no frame limit.")
    return parser.parse_args()


def merged_config(args: argparse.Namespace) -> PipelineConfig:
    cfg = load_config(resolve_path(args.setting, PROJECT_ROOT))
    if args.source is not None:
        cfg.source = args.source
    if args.out is not None:
        cfg.output = args.out
    if args.mode is not None:
        cfg.output_mode = args.mode
    if args.device is not None:
        cfg.device = args.device
    return cfg


def resolve_source(source: str) -> Path | int:
    if str(source).isdigit():
        return int(source)
    path = Path(source)
    candidates = [
        path if path.is_absolute() else PROJECT_ROOT / path,
        PROJECT_ROOT.parent / path,
        Path.cwd() / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def is_image_source(source: Path) -> bool:
    return source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES


def image_inputs(source: Path) -> list[Path]:
    if is_image_source(source):
        return [source]
    if source.is_dir():
        return iter_images(source)
    return []


def mode_needs_masks(mode: str) -> bool:
    return mode in {"debug", "axis_box_seg", "class_axis_box_seg"}


def process_images(pipeline: HandleAxisPipeline, source: Path, out_dir: Path) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    images = image_inputs(source)
    summary = []
    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        start = time.perf_counter()
        records, masks, head_boxes = pipeline.process_frame(image, return_masks=mode_needs_masks(pipeline.cfg.output_mode))
        rendered = pipeline.render(image, records, masks, head_boxes)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        cv2.imwrite(str(out_dir / image_path.name), rendered)
        item = {
            "source": str(image_path),
            "output": str(out_dir / image_path.name),
            "elapsed_ms": elapsed_ms,
            **serialize_records(records, head_boxes),
        }
        summary.append(item)
        print(f"{image_path} handles={item['handles']} matched={item['matched']} elapsed_ms={elapsed_ms:.2f}")
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def frame_stream(source: Path | int) -> Iterator[tuple[bool, object]]:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield ok, frame
    finally:
        cap.release()


def process_video(
    pipeline: HandleAxisPipeline,
    source: Path | int,
    out_dir: Path,
    show: bool = False,
    save_video: bool = False,
    max_frames: int = 0,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    writer = None
    summary = []
    frame_idx = 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if save_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_dir / "visualized.mp4"), fourcc, fps, (width, height))

        while True:
            ok, frame = cap.read()
            if not ok:
                break
            start = time.perf_counter()
            need_render = show or writer is not None
            need_masks = need_render and mode_needs_masks(pipeline.cfg.output_mode)
            records, masks, head_boxes = pipeline.process_frame(frame, return_masks=need_masks)
            rendered = pipeline.render(frame, records, masks, head_boxes) if need_render else None
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            summary.append({"frame": frame_idx, "elapsed_ms": elapsed_ms, **serialize_records(records, head_boxes)})
            if writer is not None and rendered is not None:
                writer.write(rendered)
            if show and rendered is not None:
                cv2.imshow("vision_handle", rendered)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            print(f"frame={frame_idx} handles={len(records)} elapsed_ms={elapsed_ms:.2f}")
            frame_idx += 1
            if max_frames and frame_idx >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    cfg = merged_config(args)
    source = resolve_source(cfg.source)
    out_dir = resolve_path(cfg.output, PROJECT_ROOT)
    pipeline = HandleAxisPipeline(cfg, root=PROJECT_ROOT)

    if isinstance(source, Path) and (source.is_dir() or is_image_source(source)):
        process_images(pipeline, source, out_dir)
    else:
        process_video(pipeline, source, out_dir, show=args.show, save_video=args.save_video, max_frames=args.max_frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
