"""Command-line entry point for real camera acquisition and inference."""
import argparse
import json
import logging
import math
from pathlib import Path
import time
from datetime import datetime, timezone
from contextlib import nullcontext


def parser():
    p = argparse.ArgumentParser(description="AgriVision RGB-D crop inspection")
    p.add_argument("--model", type=Path, required=True, help="Local trusted YOLO .pt weights")
    p.add_argument("--device", default="auto", help="auto, cpu, or CUDA device index")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--output", type=Path, help="Append real frame records as JSONL")
    p.add_argument("--interval", type=float, default=1.0, help="Record interval in seconds")
    p.add_argument("--headless", action="store_true", help="Disable OpenCV windows")
    p.add_argument("--max-frames", type=int, default=0, help="Stop after N valid frames; 0 means unlimited")
    return p


def run(args):
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from .camera import open_camera, read_frame, depth_preview
    from .measurement import measure_box
    model = YOLO(str(args.model))
    if model.task not in ("detect", "segment"):
        raise ValueError(f"Unsupported model task: {model.task}")
    device = (0 if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    count, last_write = 0, float("-inf")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    output = args.output.open("a", encoding="utf-8") if args.output else nullcontext(None)
    with output as stream:
        with open_camera() as (pipeline, align, intr):
            last_frame = time.monotonic()
            while True:
                sample = read_frame(pipeline, align, intr)
                if sample is None:
                    if time.monotonic() - last_frame > 5:
                        raise RuntimeError("No valid RGB-D frames for five seconds")
                    continue
                image, depth, fx, fy = sample
                captured_at = datetime.now(timezone.utc).isoformat()
                last_frame = time.monotonic()
                try:
                    result = model.predict(image, conf=args.conf, device=device, verbose=False, retina_masks=True)[0]
                except Exception:
                    if args.device != "auto" or device == "cpu":
                        raise
                    logging.warning("GPU inference failed; switching to CPU", exc_info=True)
                    model.to("cpu")
                    device = "cpu"
                    result = model.predict(image, conf=args.conf, device=device, verbose=False, retina_masks=True)[0]
                detections = []
                canvas = result.plot() if not args.headless else None
                for i, box in enumerate(result.boxes if result.boxes is not None else []):
                    coords = box.xyxy[0].tolist()
                    if not all(math.isfinite(v) for v in coords):
                        continue
                    bbox = [int(v) for v in coords]
                    cls = int(box.cls[0].item())
                    score = float(box.conf[0].item())
                    if not math.isfinite(score):
                        continue
                    mask = None
                    if result.masks is not None and i < len(result.masks.data):
                        candidate = result.masks.data[i].cpu().numpy() > 0.5
                        if candidate.shape == depth.shape:
                            mask = candidate
                    m = measure_box(depth, bbox, fx, fy, mask)
                    detections.append({"class_id":cls,"label":str(result.names[cls]),
                                       "confidence":score,"bbox_xyxy":bbox,**m.to_dict()})
                    if canvas is not None and m.distance_mm is not None:
                        msg = f"Z {m.distance_mm:.0f} mm"
                        if m.width_mm is not None and m.height_mm is not None:
                            msg += f" | {m.width_mm:.0f} x {m.height_mm:.0f} mm"
                        cv2.putText(canvas,msg,(max(0,bbox[0]),max(18,bbox[1]-10)),
                                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,0),1)
                now = time.monotonic()
                if now-last_write >= args.interval:
                    record = {"timestamp_utc":captured_at,"frame_index":count,
                              "depth_unit":"mm","size_method":"projected_bbox",
                              "detections":detections}
                    line = json.dumps(record,ensure_ascii=False,allow_nan=False)
                    if stream:
                        stream.write(line+"\n")
                        stream.flush()
                    if args.headless:
                        print(line,flush=True)
                    last_write = now
                count += 1
                if canvas is not None:
                    cv2.imshow("AgriVision RGB-D",canvas)
                    cv2.imshow("Depth (0-5000 mm)",depth_preview(depth))
                    if cv2.waitKey(1)&0xff in (27,ord("q")):
                        break
                if args.max_frames and count >= args.max_frames:
                    break


def main():
    p = parser()
    args = p.parse_args()
    if not args.model.is_file() or args.model.suffix.lower() != ".pt":
        p.error("--model must point to an existing trusted .pt file")
    if not 0 <= args.conf <= 1 or not math.isfinite(args.interval) or args.interval < 0 or args.max_frames < 0:
        p.error("Invalid confidence, interval or frame limit")
    if args.output and args.output.suffix.lower() != ".jsonl":
        p.error("--output must be a .jsonl file")
    try:
        run(args)
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        logging.error("%s",exc)
        return 1
    finally:
        if not args.headless:
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
