from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
from ultralytics import YOLO


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
HEAD_COLORS = {
    0: (40, 80, 255),
    1: (220, 80, 220),
    2: (40, 180, 255),
}


@dataclass
class PipelineConfig:
    yolo_model: str = "weights/spear_yolo.pt"
    unet_model: str = "weights/june4th_crop_unet.pt"
    source: str = "../test_images"
    output: str = "runs/vision_handle_output"
    device: str = "cuda"
    yolo_imgsz: int = 736
    crop_size: int = 224
    handle_class_id: int = 3
    head_class_ids: tuple[int, ...] = (0, 1, 2)
    conf: float = 0.20
    iou: float = 0.45
    threshold: float = 0.50
    min_area: int = 20
    pad_ratio: float = 0.75
    max_vertical_deviation: float = 30.0
    max_source_angle_diff: float = 20.0
    max_source_center_distance_ratio: float = 0.45
    max_axis_box_center_offset_ratio: float = 0.45
    axis_method: str = "fast_rect"
    mask_clean_mode: str = "fast"
    crop_interpolation: str = "linear"
    output_mode: str = "class_axis"


def load_config(path: str | Path = "setting.json") -> PipelineConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    normalized = {key.replace("-", "_"): value for key, value in data.items()}
    if isinstance(normalized.get("head_class_ids"), str):
        normalized["head_class_ids"] = tuple(parse_class_ids(normalized["head_class_ids"]))
    elif "head_class_ids" in normalized:
        normalized["head_class_ids"] = tuple(int(v) for v in normalized["head_class_ids"])
    return PipelineConfig(**{**PipelineConfig().__dict__, **normalized})


def parse_class_ids(text: str) -> list[int]:
    return [int(item.strip()) for item in text.split(",") if item.strip()]


def resolve_path(path: str | Path, root: Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else root / path


def iter_images(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def resolve_device(text: str) -> torch.device:
    if text.isdigit():
        return torch.device(f"cuda:{text}" if torch.cuda.is_available() else "cpu")
    if text == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(text)


def yolo_device_arg(text: str, device: torch.device) -> int | str:
    if device.type != "cuda":
        return "cpu"
    if text.isdigit():
        return int(text)
    return 0 if device.index is None else device.index


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CropUNet(nn.Module):
    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        c = base_channels
        self.down1 = DoubleConv(3, c)
        self.down2 = DoubleConv(c, c * 2)
        self.down3 = DoubleConv(c * 2, c * 4)
        self.down4 = DoubleConv(c * 4, c * 8)
        self.bridge = DoubleConv(c * 8, c * 16)
        self.pool = nn.MaxPool2d(2)
        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, kernel_size=2, stride=2)
        self.conv4 = DoubleConv(c * 16, c * 8)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, kernel_size=2, stride=2)
        self.conv3 = DoubleConv(c * 8, c * 4)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, kernel_size=2, stride=2)
        self.conv2 = DoubleConv(c * 4, c * 2)
        self.up1 = nn.ConvTranspose2d(c * 2, c, kernel_size=2, stride=2)
        self.conv1 = DoubleConv(c * 2, c)
        self.out = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(self.pool(d1))
        d3 = self.down3(self.pool(d2))
        d4 = self.down4(self.pool(d3))
        bridge = self.bridge(self.pool(d4))
        x = self.up4(bridge)
        x = self.conv4(torch.cat([x, d4], dim=1))
        x = self.up3(x)
        x = self.conv3(torch.cat([x, d3], dim=1))
        x = self.up2(x)
        x = self.conv2(torch.cat([x, d2], dim=1))
        x = self.up1(x)
        x = self.conv1(torch.cat([x, d1], dim=1))
        return self.out(x)


def load_crop_unet(path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    checkpoint = torch.load(path, map_location=device)
    args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    state = {key.removeprefix("module."): value for key, value in state.items()}
    base_channels = int(checkpoint.get("base_channels", args.get("base_channels", 24))) if isinstance(checkpoint, dict) else 24
    model = CropUNet(base_channels=base_channels)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, {"imgsz": int(args.get("imgsz", 320)), "base_channels": base_channels}


def expand_box(box: np.ndarray | list[float], width: int, height: int, pad_ratio: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    side = max(bw, bh) * (1.0 + 2.0 * pad_ratio)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    left = int(round(cx - side / 2.0))
    top = int(round(cy - side / 2.0))
    right = int(round(cx + side / 2.0))
    bottom = int(round(cy + side / 2.0))
    if left < 0:
        right -= left
        left = 0
    if top < 0:
        bottom -= top
        top = 0
    if right > width:
        left -= right - width
        right = width
    if bottom > height:
        top -= bottom - height
        bottom = height
    left = max(0, left)
    top = max(0, top)
    right = min(width, max(left + 2, right))
    bottom = min(height, max(top + 2, bottom))
    return left, top, right, bottom


def prepare_crop(image: np.ndarray, crop: tuple[int, int, int, int], crop_size: int) -> torch.Tensor:
    x1, y1, x2, y2 = crop
    crop_image = image[y1:y2, x1:x2]
    resized = cv2.resize(crop_image, (crop_size, crop_size), interpolation=cv2.INTER_CUBIC)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    normalized = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(normalized.transpose(2, 0, 1)).float()


def prepare_crop_with_interpolation(
    image: np.ndarray,
    crop: tuple[int, int, int, int],
    crop_size: int,
    interpolation: str,
) -> torch.Tensor:
    x1, y1, x2, y2 = crop
    crop_image = image[y1:y2, x1:x2]
    flag = cv2.INTER_LINEAR if interpolation == "linear" else cv2.INTER_CUBIC
    resized = cv2.resize(crop_image, (crop_size, crop_size), interpolation=flag)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    normalized = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(normalized.transpose(2, 0, 1)).float()


def largest_component(mask: np.ndarray, min_area: int) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(binary)
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = int(np.argmax(areas)) + 1
    if int(stats[best, cv2.CC_STAT_AREA]) < min_area:
        return np.zeros_like(binary)
    return (labels == best).astype(np.uint8)


def clean_prediction_mask(mask: np.ndarray, min_area: int) -> np.ndarray:
    binary = largest_component(mask, min_area)
    if int(binary.sum()) == 0:
        return binary
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    return largest_component(binary, min_area)


def clean_prediction_mask_fast(mask: np.ndarray, min_area: int) -> np.ndarray:
    return largest_component(mask, min_area)


def skeletonize(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8) * 255
    skel = np.zeros_like(binary)
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while cv2.countNonZero(binary) > 0:
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        temp = cv2.subtract(binary, opened)
        eroded = cv2.erode(binary, kernel)
        skel = cv2.bitwise_or(skel, temp)
        binary = eroded
    return (skel > 0).astype(np.uint8)


def normalize_axis_angle(angle: float) -> float:
    angle = angle % math.pi
    return angle + math.pi if angle < 0 else angle


def angle_to_unit(angle: float) -> np.ndarray:
    return np.array([math.cos(angle), math.sin(angle)], dtype=np.float64)


def vertical_deviation_deg(angle: float) -> float:
    angle = normalize_axis_angle(angle)
    return float(abs(math.degrees(math.atan2(math.sin(angle - math.pi / 2.0), math.cos(angle - math.pi / 2.0)))))


def undirected_angle_diff_deg(a: float, b: float) -> float:
    diff = abs(math.degrees(math.atan2(math.sin(a - b), math.cos(a - b))))
    return min(diff, 180.0 - diff)


def average_undirected_angle(a: float, b: float) -> float:
    x = math.cos(2.0 * a) + math.cos(2.0 * b)
    y = math.sin(2.0 * a) + math.sin(2.0 * b)
    if abs(x) < 1e-9 and abs(y) < 1e-9:
        return normalize_axis_angle(a)
    return normalize_axis_angle(0.5 * math.atan2(y, x))


def endpoints_from_angle(mask: np.ndarray, angle: float, low: float = 5.0, high: float = 95.0) -> dict | None:
    ys, xs = np.nonzero(mask > 0)
    if len(xs) < 8:
        return None
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    u = xs * cos_a + ys * sin_a
    v = -xs * sin_a + ys * cos_a
    u1 = float(np.percentile(u, low))
    u2 = float(np.percentile(u, high))
    center_v = float(np.median(v))
    x1 = u1 * cos_a - center_v * sin_a
    y1 = u1 * sin_a + center_v * cos_a
    x2 = u2 * cos_a - center_v * sin_a
    y2 = u2 * sin_a + center_v * cos_a
    return {"axis_xyxy": [float(x1), float(y1), float(x2), float(y2)], "angle_deg": float(math.degrees(angle % math.pi))}


def axis_angle(axis: dict) -> float:
    x1, y1, x2, y2 = [float(v) for v in axis["axis_xyxy"]]
    return normalize_axis_angle(math.atan2(y2 - y1, x2 - x1))


def axis_points(axis: dict) -> tuple[np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = [float(v) for v in axis["axis_xyxy"]]
    return np.array([x1, y1], dtype=np.float64), np.array([x2, y2], dtype=np.float64)


def axis_center(axis: dict) -> np.ndarray:
    p1, p2 = axis_points(axis)
    return (p1 + p2) / 2.0


def vertical_rect_axis(mask: np.ndarray) -> dict | None:
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    candidates = []
    for i in range(4):
        edge = box[(i + 1) % 4] - box[i]
        if float(np.linalg.norm(edge)) < 1.0:
            continue
        angle = normalize_axis_angle(math.atan2(float(edge[1]), float(edge[0])))
        axis = endpoints_from_angle(mask, angle)
        if axis is None:
            continue
        axis["method"] = "rect"
        axis["vertical_deviation_deg"] = vertical_deviation_deg(angle)
        candidates.append(axis)
    return min(candidates, key=lambda item: item["vertical_deviation_deg"]) if candidates else None


def fast_rect_axis(mask: np.ndarray) -> dict | None:
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 1.0:
        return None

    box = cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float64)
    moments = cv2.moments(contour)
    if abs(moments["m00"]) > 1e-6:
        center = np.array([moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]], dtype=np.float64)
    else:
        center = box.mean(axis=0)

    candidates = []
    for i in range(4):
        edge = box[(i + 1) % 4] - box[i]
        if float(np.linalg.norm(edge)) < 1.0:
            continue
        angle = normalize_axis_angle(math.atan2(float(edge[1]), float(edge[0])))
        direction = angle_to_unit(angle)
        projections = box @ direction
        center_u = float(center @ direction)
        p1 = center + (float(projections.min()) - center_u) * direction
        p2 = center + (float(projections.max()) - center_u) * direction
        candidates.append(
            {
                "method": "fast_rect",
                "axis_xyxy": [float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])],
                "angle_deg": float(math.degrees(angle)),
                "vertical_deviation_deg": vertical_deviation_deg(angle),
            }
        )
    return min(candidates, key=lambda item: item["vertical_deviation_deg"]) if candidates else None


def vertical_skeleton_axis(mask: np.ndarray) -> dict | None:
    skel = skeletonize(mask)
    ys, xs = np.nonzero(skel > 0)
    if len(xs) < 8:
        return None
    points = np.column_stack([xs, ys]).astype(np.float32)
    centered = points - points.mean(axis=0, keepdims=True)
    _, eigvecs = np.linalg.eigh(np.cov(centered, rowvar=False))
    major = eigvecs[:, -1]
    major_angle = normalize_axis_angle(math.atan2(float(major[1]), float(major[0])))
    candidates = []
    for angle in (major_angle, normalize_axis_angle(major_angle + math.pi / 2.0)):
        axis = endpoints_from_angle(skel, angle)
        if axis is None:
            continue
        axis["method"] = "skeleton"
        axis["vertical_deviation_deg"] = vertical_deviation_deg(angle)
        axis["skeleton_pixels"] = int(skel.sum())
        candidates.append(axis)
    return min(candidates, key=lambda item: item["vertical_deviation_deg"]) if candidates else None


def fused_rect_skeleton_axis(mask: np.ndarray, bbox_xyxy: list[float], cfg: PipelineConfig) -> dict | None:
    rect = vertical_rect_axis(mask)
    skeleton = vertical_skeleton_axis(mask)
    if rect is None or skeleton is None:
        return None

    rect_angle = axis_angle(rect)
    skeleton_angle = axis_angle(skeleton)
    source_angle_diff = undirected_angle_diff_deg(rect_angle, skeleton_angle)
    source_center_distance = float(np.linalg.norm(axis_center(rect) - axis_center(skeleton)))
    bx1, by1, bx2, by2 = [float(v) for v in bbox_xyxy]
    box_center = np.array([(bx1 + bx2) / 2.0, (by1 + by2) / 2.0], dtype=np.float64)
    box_scale = max(1.0, bx2 - bx1, by2 - by1)

    avg_angle = average_undirected_angle(rect_angle, skeleton_angle)
    direction = angle_to_unit(avg_angle)
    all_points = np.vstack([*axis_points(rect), *axis_points(skeleton)])
    center = all_points.mean(axis=0)
    center_u = float(center @ direction)

    endpoints = []
    for source, point in (("rect", axis_points(rect)[0]), ("rect", axis_points(rect)[1]), ("skeleton", axis_points(skeleton)[0]), ("skeleton", axis_points(skeleton)[1])):
        u = float(point @ direction)
        projected = center + (u - center_u) * direction
        endpoints.append(
            {
                "source": source,
                "point_xy": [float(point[0]), float(point[1])],
                "projected_xy": [float(projected[0]), float(projected[1])],
                "u": u,
                "distance_to_center": abs(u - center_u),
            }
        )

    lower_side = [item for item in endpoints if item["u"] < center_u]
    upper_side = [item for item in endpoints if item["u"] >= center_u]
    if not lower_side or not upper_side:
        ordered = sorted(endpoints, key=lambda item: item["u"])
        lower_side = ordered[:2]
        upper_side = ordered[2:]
    lower = min(lower_side, key=lambda item: item["distance_to_center"])
    upper = min(upper_side, key=lambda item: item["distance_to_center"])
    p1 = np.array(lower["projected_xy"], dtype=np.float64)
    p2 = np.array(upper["projected_xy"], dtype=np.float64)
    final_center = (p1 + p2) / 2.0

    deviation = vertical_deviation_deg(avg_angle)
    axis_box_center_offset = float(np.linalg.norm(final_center - box_center))
    reject_reasons = []
    if deviation > cfg.max_vertical_deviation:
        reject_reasons.append("angle_too_far_from_vertical")
    if source_angle_diff > cfg.max_source_angle_diff:
        reject_reasons.append("rect_skeleton_angle_mismatch")
    if source_center_distance > box_scale * cfg.max_source_center_distance_ratio:
        reject_reasons.append("rect_skeleton_center_mismatch")
    if axis_box_center_offset > box_scale * cfg.max_axis_box_center_offset_ratio:
        reject_reasons.append("axis_center_far_from_yolo_box")

    valid = not reject_reasons
    return {
        "method": "rect_skeleton_avg_angle_inner_endpoint",
        "valid": bool(valid),
        "reject_reason": None if valid else ",".join(reject_reasons),
        "axis_xyxy": [float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])],
        "angle_deg": float(math.degrees(avg_angle)),
        "vertical_deviation_deg": deviation,
        "source_angle_diff_deg": float(source_angle_diff),
        "source_center_distance_px": source_center_distance,
        "axis_box_center_offset_px": axis_box_center_offset,
        "box_center_xy": [float(box_center[0]), float(box_center[1])],
        "center_xy": [float(final_center[0]), float(final_center[1])],
        "length_px": float(np.linalg.norm(p2 - p1)),
        "rect_axis": rect,
        "skeleton_axis": skeleton,
    }


def translate_xyxy(values: list[float], dx: float, dy: float) -> list[float]:
    return [values[0] + dx, values[1] + dy, values[2] + dx, values[3] + dy]


def translate_point(values: list[float], dx: float, dy: float) -> list[float]:
    return [values[0] + dx, values[1] + dy]


def translate_axis(axis: dict | None, dx: float, dy: float) -> dict | None:
    if axis is None:
        return None
    axis = dict(axis)
    axis["axis_xyxy"] = translate_xyxy(axis["axis_xyxy"], dx, dy)
    axis["center_xy"] = translate_point(axis["center_xy"], dx, dy)
    axis["box_center_xy"] = translate_point(axis["box_center_xy"], dx, dy)
    for key in ("rect_axis", "skeleton_axis"):
        nested = dict(axis[key])
        nested["axis_xyxy"] = translate_xyxy(nested["axis_xyxy"], dx, dy)
        axis[key] = nested
    return axis


def translate_simple_axis(axis: dict | None, dx: float, dy: float, max_vertical_deviation: float) -> dict | None:
    if axis is None:
        return None
    axis = dict(axis)
    x1, y1, x2, y2 = [float(v) for v in axis["axis_xyxy"]]
    axis["axis_xyxy"] = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
    axis["center_xy"] = [(x1 + x2) / 2.0 + dx, (y1 + y2) / 2.0 + dy]
    axis["length_px"] = float(np.hypot(x2 - x1, y2 - y1))
    axis["valid"] = float(axis.get("vertical_deviation_deg", 0.0)) <= max_vertical_deviation
    axis["reject_reason"] = None if axis["valid"] else "angle_too_far_from_vertical"
    return axis


def compact_axis(axis: dict | None) -> dict | None:
    if axis is None:
        return None
    keys = [
        "method",
        "valid",
        "reject_reason",
        "axis_xyxy",
        "angle_deg",
        "vertical_deviation_deg",
        "source_angle_diff_deg",
        "source_center_distance_px",
        "axis_box_center_offset_px",
        "box_center_xy",
        "center_xy",
        "length_px",
    ]
    return {key: axis[key] for key in keys if key in axis}


def class_label(names: dict | list, class_id: int) -> str:
    if isinstance(names, dict):
        name = names.get(class_id, str(class_id))
    elif 0 <= class_id < len(names):
        name = names[class_id]
    else:
        name = str(class_id)
    return f"cls{class_id}:{name}"


def collect_yolo_boxes(result: Any, names: dict | list) -> list[dict]:
    detections = []
    if result.boxes is None or len(result.boxes) == 0:
        return detections
    boxes = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy().astype(float)
    classes = result.boxes.cls.cpu().numpy().astype(int)
    for box, conf, class_id in zip(boxes, confs, classes):
        x1, y1, x2, y2 = [float(v) for v in box]
        class_name = names.get(int(class_id), class_id) if isinstance(names, dict) else names[int(class_id)]
        detections.append(
            {
                "class_id": int(class_id),
                "class_name": str(class_name),
                "label": class_label(names, int(class_id)),
                "confidence": float(conf),
                "bbox_xyxy": [x1, y1, x2, y2],
                "center_xy": [(x1 + x2) / 2.0, (y1 + y2) / 2.0],
            }
        )
    return detections


def match_head_by_vertical_ray(axis: dict | None, head_boxes: list[dict]) -> dict | None:
    if axis is None or not axis.get("valid"):
        return None
    ray_x = float(axis["center_xy"][0])
    ray_y = float(axis["center_xy"][1])
    candidates = []
    for head in head_boxes:
        x1, y1, x2, y2 = head["bbox_xyxy"]
        _, head_cy = head["center_xy"]
        if x1 <= ray_x <= x2 and head_cy <= ray_y:
            candidate = dict(head)
            candidate["ray_x"] = ray_x
            candidate["ray_start_y"] = ray_y
            candidate["intersection_xy"] = [ray_x, min(max(ray_y, y1), y2)]
            candidate["vertical_distance_px"] = float(ray_y - head_cy)
            candidates.append(candidate)
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item["vertical_distance_px"], -item["confidence"]))
    matched = dict(candidates[0])
    matched["candidate_count"] = len(candidates)
    return matched


def draw_text_box(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2
    (width, height), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    x = max(0, min(x, image.shape[1] - width - 4))
    y = max(height + 4, min(y, image.shape[0] - baseline - 4))
    cv2.rectangle(image, (x - 2, y - height - 4), (x + width + 2, y + baseline + 2), (255, 255, 255), -1)
    cv2.putText(image, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


class HandleAxisPipeline:
    def __init__(self, cfg: PipelineConfig, root: Path | None = None) -> None:
        self.cfg = cfg
        self.root = root or Path.cwd()
        self.device = resolve_device(cfg.device)
        self.yolo = YOLO(str(resolve_path(cfg.yolo_model, self.root)))
        self.names = self.yolo.names
        self.unet, ckpt_args = load_crop_unet(resolve_path(cfg.unet_model, self.root), self.device)
        if cfg.crop_size <= 0:
            self.cfg.crop_size = int(ckpt_args.get("imgsz", 320))

    def clean_mask(self, mask: np.ndarray) -> np.ndarray:
        if self.cfg.mask_clean_mode == "fast":
            return clean_prediction_mask_fast(mask, self.cfg.min_area)
        return clean_prediction_mask(mask, self.cfg.min_area)

    def local_axis(self, mask: np.ndarray, local_box: list[float]) -> dict | None:
        method = self.cfg.axis_method
        if method == "fast_rect":
            return fast_rect_axis(mask)
        if method == "rect":
            return vertical_rect_axis(mask)
        if method == "skeleton":
            return vertical_skeleton_axis(mask)
        if method == "fused":
            return fused_rect_skeleton_axis(mask, local_box, self.cfg)
        raise ValueError(f"unknown axis_method: {method}")

    def translate_local_axis(self, axis: dict | None, dx: float, dy: float) -> dict | None:
        if self.cfg.axis_method == "fused":
            return translate_axis(axis, dx, dy)
        return translate_simple_axis(axis, dx, dy, self.cfg.max_vertical_deviation)

    @torch.inference_mode()
    def process_frame(self, image: np.ndarray, return_masks: bool = True) -> tuple[list[dict], list[Any], list[dict]]:
        height, width = image.shape[:2]
        result = self.yolo.predict(
            image,
            imgsz=self.cfg.yolo_imgsz,
            conf=self.cfg.conf,
            iou=self.cfg.iou,
            device=yolo_device_arg(self.cfg.device, self.device),
            verbose=False,
        )[0]
        detections = collect_yolo_boxes(result, self.names)
        handle_dets = [item for item in detections if item["class_id"] == self.cfg.handle_class_id]
        head_boxes = [item for item in detections if item["class_id"] in set(self.cfg.head_class_ids)]

        boxes = np.array([item["bbox_xyxy"] for item in handle_dets], dtype=np.float32)
        crops = [expand_box(box, width, height, self.cfg.pad_ratio) for box in boxes]
        tensors = [prepare_crop_with_interpolation(image, crop, self.cfg.crop_size, self.cfg.crop_interpolation) for crop in crops]
        records: list[dict] = []
        masks: list[Any] = []
        if not tensors:
            return records, masks, head_boxes

        batch = torch.stack(tensors).to(self.device)
        probs = torch.sigmoid(self.unet(batch)).cpu().numpy()[:, 0]
        for idx, (box, crop, prob) in enumerate(zip(boxes, crops, probs)):
            x1, y1, x2, y2 = crop
            resized_prob = cv2.resize(prob, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
            local_mask = self.clean_mask((resized_prob >= self.cfg.threshold).astype(np.uint8))
            mask_area = int(local_mask.sum())
            if mask_area < self.cfg.min_area:
                continue
            local_box = [float(box[0] - x1), float(box[1] - y1), float(box[2] - x1), float(box[3] - y1)]
            local_axis = self.local_axis(local_mask, local_box)
            axis = self.translate_local_axis(local_axis, float(x1), float(y1))
            record = {
                "confidence": float(handle_dets[idx]["confidence"]),
                "bbox_xyxy": [float(v) for v in box],
                "crop_xyxy": list(crop),
                "mask_area_px": mask_area,
                "axis": axis,
                "matched_head": match_head_by_vertical_ray(axis, head_boxes),
            }
            records.append(record)
            if return_masks:
                masks.append({"crop_xyxy": list(crop), "mask": local_mask})
        return records, masks, head_boxes

    def process_frame_fast(self, image: np.ndarray) -> tuple[list[dict], list[dict]]:
        records, _, head_boxes = self.process_frame(image, return_masks=False)
        return records, head_boxes

    def render(self, image: np.ndarray, records: list[dict], masks: list[Any], head_boxes: list[dict], mode: str | None = None) -> np.ndarray:
        mode = mode or self.cfg.output_mode
        output = image.copy()
        show_boxes = mode in {"debug", "axis_box_seg", "class_axis_box_seg"}
        show_seg = mode in {"debug", "axis_box_seg", "class_axis_box_seg"}
        show_classes = mode in {"debug", "class_axis", "class_axis_box_seg"}

        if show_seg:
            for item in masks:
                if isinstance(item, dict):
                    x1, y1, x2, y2 = [int(v) for v in item["crop_xyxy"]]
                    mask = item["mask"]
                    roi = output[y1:y2, x1:x2]
                    color = np.zeros_like(roi)
                    color[mask > 0] = (0, 220, 80)
                    output[y1:y2, x1:x2] = cv2.addWeighted(roi, 0.70, color, 0.30, 0)
                else:
                    overlay = output.copy()
                    overlay[item > 0] = (0, 220, 80)
                    output = cv2.addWeighted(output, 0.70, overlay, 0.30, 0)

        if show_boxes:
            for head in head_boxes:
                class_id = int(head["class_id"])
                color = HEAD_COLORS.get(class_id, (180, 180, 180))
                x1, y1, x2, y2 = [int(round(v)) for v in head["bbox_xyxy"]]
                cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
                draw_text_box(output, f"H{class_id} {head['confidence']:.2f}", (x1, y1 - 6), color)

        for idx, record in enumerate(records, start=1):
            bx1, by1, bx2, by2 = [int(round(v)) for v in record["bbox_xyxy"]]
            if show_boxes:
                cv2.rectangle(output, (bx1, by1), (bx2, by2), (255, 170, 0), 2)
            axis = record["axis"]
            if axis is not None and axis.get("valid"):
                x1, y1, x2, y2 = [int(round(v)) for v in axis["axis_xyxy"]]
                cv2.line(output, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cx, cy = [int(round(v)) for v in axis["center_xy"]]
                cv2.circle(output, (cx, cy), 4, (0, 0, 255), -1)
            match = record.get("matched_head")
            if show_classes and match is not None:
                ix, iy = [int(round(v)) for v in match["intersection_xy"]]
                cx = int(round(match["ray_x"]))
                cy = int(round(match["ray_start_y"]))
                color = HEAD_COLORS.get(int(match["class_id"]), (255, 255, 255))
                cv2.line(output, (cx, cy), (ix, iy), (255, 255, 255), 2)
                cv2.circle(output, (ix, iy), 5, color, -1)
                draw_text_box(output, f"{idx}->H{match['class_id']}", (bx1, by2 + 18), color)
            elif show_classes:
                draw_text_box(output, f"{idx}->NO_HEAD", (bx1, by2 + 18), (0, 0, 255))
        return output


def serialize_records(records: list[dict], head_boxes: list[dict]) -> dict:
    return {
        "handles": len(records),
        "matched": sum(1 for record in records if record.get("matched_head") is not None),
        "records": [{**record, "axis": compact_axis(record["axis"])} for record in records],
        "head_boxes": head_boxes,
    }
