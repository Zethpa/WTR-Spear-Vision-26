from __future__ import annotations

import argparse
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

from backend import PROJECT_ROOT, merged_config, resolve_source
from scripts.handle_axis_pipeline import HandleAxisPipeline


HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>vision_handle debug</title>
  <style>
    body { margin: 0; background: #111; color: #eee; font-family: Arial, sans-serif; }
    header { padding: 10px 14px; background: #202020; display: flex; gap: 16px; align-items: center; }
    code { color: #9cdcfe; }
    main { display: grid; place-items: center; min-height: calc(100vh - 48px); }
    img { max-width: 100vw; max-height: calc(100vh - 56px); object-fit: contain; }
  </style>
</head>
<body>
  <header>
    <strong>vision_handle</strong>
    <span>MJPEG debug stream</span>
    <span>mode: <code id="mode"></code></span>
  </header>
  <main><img id="stream" src="/stream"></main>
  <script>
    const params = new URLSearchParams(location.search);
    const mode = params.get("mode") || "setting";
    document.getElementById("mode").textContent = mode;
    document.getElementById("stream").src = "/stream" + location.search;
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Small MJPEG debug frontend for video/camera input.")
    parser.add_argument("--setting", default="setting.json")
    parser.add_argument("--source", default=None, help="Video path or camera index. Overrides setting.json.")
    parser.add_argument("--mode", default=None, choices=["class_axis", "axis_box_seg", "class_axis_box_seg", "debug"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


class StreamHandler(BaseHTTPRequestHandler):
    pipeline: HandleAxisPipeline
    source: Path | int
    default_mode: str

    def log_message(self, fmt: str, *args: object) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML.encode("utf-8"))
            return
        if parsed.path != "/stream":
            self.send_error(404)
            return

        query = parse_qs(parsed.query)
        mode = query.get("mode", [self.default_mode])[0]
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.send_error(500, f"Cannot open source: {self.source}")
            return

        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                start = time.perf_counter()
                records, masks, head_boxes = self.pipeline.process_frame(frame)
                rendered = self.pipeline.render(frame, records, masks, head_boxes, mode=mode)
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                cv2.putText(
                    rendered,
                    f"{elapsed_ms:.1f} ms handles={len(records)}",
                    (8, rendered.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                ok, encoded = cv2.imencode(".jpg", rendered, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if not ok:
                    continue
                payload = encoded.tobytes()
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii"))
                self.wfile.write(payload)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            cap.release()


def main() -> int:
    args = parse_args()
    cfg_args = argparse.Namespace(setting=args.setting, source=args.source, out=None, mode=args.mode, device=args.device)
    cfg = merged_config(cfg_args)
    source = resolve_source(cfg.source)
    StreamHandler.pipeline = HandleAxisPipeline(cfg, root=PROJECT_ROOT)
    StreamHandler.source = source
    StreamHandler.default_mode = cfg.output_mode
    server = ThreadingHTTPServer((args.host, args.port), StreamHandler)
    print(f"open http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
