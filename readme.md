# vision_handle

`vision_handle` 是面向 ROS 对接的视觉模块，用于从 RGB 图像中检测矛、提取黑柄中轴线、匹配矛头类别，并可结合 RealSense depth 输出相机坐标。

## 当前流程

1. `backend.py` 读取图片、视频或普通摄像头画面。
2. YOLO 检测 4 类目标：`0/1/2` 为三种矛头，`3` 为柄。
3. 对柄的 YOLO 框做 crop，送入 crop U-Net 得到黑柄 mask。
4. 默认使用 `fast_rect` 从 mask 提取中轴线：只保留最大连通域，然后用最小旋转矩形和轮廓中心快速估计柄方向与中点。
5. 以中轴线中点的 `x` 坐标向上作竖直射线，匹配被射线穿过且位于柄上方的矛头框，输出对应矛头类别。
6. `middleend.py` 可使用 RealSense 对齐后的 depth，在中轴线中点附近取深度中位数，并反投影为相机坐标。
7. `frontend.py` 用于视频流调试可视化。

## 文件说明

- `backend.py`：图片、视频、普通摄像头输入的检测后端。
- `middleend.py`：RealSense RGB+depth 输入，相机坐标解算。
- `frontend.py`：MJPEG 调试页面。
- `setting.json`：默认参数。
- `scripts/handle_axis_pipeline.py`：核心 YOLO、U-Net、轴线提取和类别匹配逻辑。
- `weights/spear_yolo.pt`：普通 YOLO 检测权重。
- `weights/june4th_crop_unet.pt`：crop U-Net 黑柄分割权重。

## 默认参数

`setting.json` 当前默认偏向实时运行：

```json
{
  "yolo_imgsz": 736,
  "crop_size": 224,
  "axis_method": "fast_rect",
  "mask_clean_mode": "fast",
  "crop_interpolation": "linear",
  "output_mode": "class_axis"
}
```

关键参数：

- `axis_method`
  - `fast_rect`：最快，推荐实时运行。
  - `rect`：原始 rect 方案，端点更依赖 mask 像素分布。
  - `skeleton`：骨架方案，较慢。
  - `fused`：rect+skeleton 融合，最稳但最慢。
- `mask_clean_mode`
  - `fast`：只取最大连通域。
  - 其他值：走原始连通域 + morphology close + 再取连通域。
- `crop_interpolation`
  - `linear`：更快，默认。
  - `cubic`：更慢，可能略平滑。
- `output_mode`
  - `class_axis`：只输出中轴线和类别，推荐 ROS 运行。
  - `axis_box_seg`：输出中轴线、YOLO 框和分割区域。
  - `class_axis_box_seg`：类别、中轴线、YOLO 框和分割区域。
  - `debug`：完整调试可视化。

## 环境

在 `vision_handle` 目录运行：

```bash
uv sync
```

Windows PowerShell 同样可用：

```powershell
uv sync
```

## backend 用法

图片或图片目录：

```bash
uv run python backend.py --source ../test_images --out runs/court_runtime --mode class_axis
```

完整调试可视化：

```bash
uv run python backend.py --source ../test_images --out runs/court_debug --mode class_axis_box_seg
```

视频文件：

```bash
uv run python backend.py --source input.mp4 --out runs/video_runtime --save-video --mode class_axis
```

普通摄像头：

```bash
uv run python backend.py --source 0 --show --mode class_axis
```

输出目录包含：

- 可视化图片或视频。
- `summary.json`，其中主要字段为：
  - `handles`：检测到的柄数量。
  - `matched`：成功匹配矛头类别的柄数量。
  - `records[].bbox_xyxy`：柄检测框。
  - `records[].axis.axis_xyxy`：中轴线端点。
  - `records[].axis.center_xy`：中轴线中心像素点。
  - `records[].matched_head.class_id`：匹配到的矛头类别。
  - `head_boxes[]`：所有矛头检测框。

## middleend 用法

`middleend.py` 用于 RealSense D435i。它打开 RGB 和 depth，将 depth 对齐到 RGB，调用同一套 backend pipeline，然后输出带标签的相机坐标。

列出 RealSense 设备：

```bash
uv run python middleend.py --list-realsense
```

无窗口短测：

```bash
uv run python middleend.py \
  --width 640 --height 480 --fps 30 \
  --depth-width 640 --depth-height 480 --depth-fps 30 \
  --device cuda \
  --frames 20 \
  --no-preview \
  --save-every 1 \
  --out runs/middleend_smoke
```

Windows PowerShell：

```powershell
uv run python middleend.py `
  --width 640 --height 480 --fps 30 `
  --depth-width 640 --depth-height 480 --depth-fps 30 `
  --device cuda `
  --frames 20 `
  --no-preview `
  --save-every 1 `
  --out runs/middleend_smoke
```

`middleend` 输出 JSONL：

- `records`：backend 原始像素结果。
- `labeled_positions[]`：带标签的相机坐标。
- `labeled_positions[].axis_center_xy`：中轴线中心像素。
- `labeled_positions[].depth_mm`：中心附近有效深度中位数。
- `labeled_positions[].camera_position.x_mm/y_mm/z_mm`：相机坐标系毫米坐标。
- `intrinsics`：当前对齐 depth 的相机内参。

相机坐标系：

- `X`：相机光心右侧为正。
- `Y`：相机光心下方为正。
- `Z`：相机前方为正。

## ROS 对接建议

ROS 节点里可直接复用：

```python
from scripts.handle_axis_pipeline import HandleAxisPipeline, load_config
from middleend import CameraIntrinsics, MiddleendConfig, solve_labeled_positions

cfg = load_config("setting.json")
backend = HandleAxisPipeline(cfg)

records, masks, head_boxes = backend.process_frame(color_bgr, return_masks=False)
intrinsics = CameraIntrinsics(width, height, ppx, ppy, fx, fy)
positions = solve_labeled_positions(records, depth_mm, intrinsics, MiddleendConfig())
```

生产运行建议：

- `return_masks=False`
- `output_mode=class_axis`
- ROS topic 只发结构化字段，不发调试图。
- 调试时再切换到 `class_axis_box_seg` 或 `debug`。

## 性能备注

当前默认逻辑已从 `fused + 320 crop + 完整 overlay` 切换为 `fast_rect + 224 crop + runtime 可视化`。在本机赛场测试图上，之前 benchmark 显示可从约 5-6Hz 提升到约 10Hz。实际 ROS 频率还会受到相机取帧、depth align、消息发布和车载机性能影响。
