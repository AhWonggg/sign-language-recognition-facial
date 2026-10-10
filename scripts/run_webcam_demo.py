"""Milestone 7: live webcam demonstration for the production sign
recognition pipeline (src/inference.py, Hand-only Transformer).

Controls (shown on-screen):
  r - start recording a sign
  s - stop recording and run prediction
  c - clear the on-screen result
  q - quit

Not continuous streaming recognition - the model expects one complete clip
per prediction (like every WLASL300 training clip), so this is a
record-then-predict demo, not frame-by-frame live captioning. See
docs/system_integration_report.md for why (Limitations).

Usage:
    python scripts/run_webcam_demo.py
    python scripts/run_webcam_demo.py --camera-index 1 --max-record-seconds 6
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2

from src import config
from src.inference import PredictorLoadError, SignPredictor

HISTORY_LOG_PATH = config.OUTPUTS_DIR / "webcam_prediction_history.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--max-record-seconds", type=float, default=8.0)
    return parser.parse_args()


def draw_text_block(frame, lines: list[str], origin=(10, 24), color=(255, 255, 255)) -> None:
    x, y = origin
    for line in lines:
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        y += 22


def load_history() -> list[dict]:
    if HISTORY_LOG_PATH.exists():
        try:
            return json.loads(HISTORY_LOG_PATH.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_history(history: list[dict]) -> None:
    HISTORY_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_LOG_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()

    try:
        predictor = SignPredictor()
    except PredictorLoadError as exc:
        print(f"ERROR: could not load the model - {exc}")
        raise SystemExit(1)

    capture = cv2.VideoCapture(args.camera_index)
    if not capture.isOpened():
        print(f"ERROR: could not open webcam at camera index {args.camera_index}.")
        raise SystemExit(1)

    history = load_history()
    print(f"Loaded {len(history)} prior prediction(s) from {HISTORY_LOG_PATH}")

    recording = False
    frame_buffer: list = []
    record_start_time: float | None = None
    last_result_lines: list[str] = []
    last_result_color = (255, 255, 255)
    fps_tick = time.perf_counter()
    fps_counter = 0
    live_fps = 0.0

    print("Controls: [r] start recording  [s] stop + predict  [c] clear result  [q] quit")

    try:
        while True:
            success, frame = capture.read()
            if not success:
                print("WARNING: failed to read a frame from the webcam; stopping.")
                break

            fps_counter += 1
            now = time.perf_counter()
            if now - fps_tick >= 1.0:
                live_fps = fps_counter / (now - fps_tick)
                fps_counter = 0
                fps_tick = now

            if recording:
                frame_buffer.append(frame.copy())
                elapsed = time.perf_counter() - record_start_time
                draw_text_block(
                    frame,
                    [f"RECORDING  {elapsed:4.1f}s  ({len(frame_buffer)} frames)  press 's' to stop"],
                    color=(0, 0, 255),
                )
                if elapsed >= args.max_record_seconds:
                    print(f"Reached max recording length ({args.max_record_seconds}s); auto-stopping.")
                    recording = False
                    frame_buffer, last_result_lines, last_result_color = _run_prediction(
                        predictor, frame_buffer, history
                    )
            else:
                draw_text_block(
                    frame,
                    ["[r] record  [s] stop+predict  [c] clear  [q] quit", f"camera fps: {live_fps:.1f}"],
                )
                if last_result_lines:
                    draw_text_block(frame, last_result_lines, origin=(10, 90), color=last_result_color)

            cv2.imshow("Sign Recognition Demo (Hand-only Transformer)", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("r") and not recording:
                recording = True
                frame_buffer = []
                record_start_time = time.perf_counter()
                last_result_lines = []
                print("Recording started...")
            elif key == ord("s") and recording:
                recording = False
                print(f"Recording stopped ({len(frame_buffer)} frames). Predicting...")
                frame_buffer, last_result_lines, last_result_color = _run_prediction(
                    predictor, frame_buffer, history
                )
            elif key == ord("c"):
                last_result_lines = []
    finally:
        capture.release()
        cv2.destroyAllWindows()
        save_history(history)
        print(f"Saved {len(history)} prediction(s) to {HISTORY_LOG_PATH}")


def _run_prediction(predictor: SignPredictor, frame_buffer: list, history: list[dict]):
    try:
        result = predictor.predict_frames(frame_buffer)
    except Exception as exc:
        print(f"ERROR during prediction: {exc}")
        return [], [f"ERROR: {exc}"], (0, 0, 255)

    lines = [f"#{i+1} {p.display}  {p.confidence*100:4.1f}%" for i, p in enumerate(result.predictions)]
    face_text = "not run" if result.face_detection_rate is None else f"{result.face_detection_rate*100:.0f}%"
    lines.append(f"fps={result.processing_fps:.1f}  hand_detect={result.hand_detection_rate*100:.0f}%  face_detect={face_text}")
    color = (0, 0, 255) if result.warning else (0, 200, 0)
    if result.warning:
        lines.append(result.warning)

    print("Top-5 predictions:")
    for line in lines:
        print(" ", line)

    history.insert(
        0,
        {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "top1_gloss": result.top1.gloss,
            "top1_confidence": result.top1.confidence,
            "predictions": [(p.gloss, p.confidence) for p in result.predictions],
            "num_frames": result.num_frames,
            "hand_detection_rate": result.hand_detection_rate,
            "processing_fps": result.processing_fps,
            "warning": result.warning,
        },
    )
    del history[50:]
    save_history(history)

    return [], lines, color


if __name__ == "__main__":
    main()
