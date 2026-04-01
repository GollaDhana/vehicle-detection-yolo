"""
Vehicle Detection and In/Out Counting using YOLO
=================================================
Requirements:
    pip install ultralytics supervision opencv-python

Usage:
    python vehicle_detection_yolo.py --source traffic.mp4
    python vehicle_detection_yolo.py --source 0           # webcam
    python vehicle_detection_yolo.py --source rtsp://...  # RTSP stream

Author: Generated pipeline — adapt line coordinates to your scene.
"""

import argparse
import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VEHICLE_CLASSES = [2, 3, 5, 7]   # COCO IDs: car, motorbike, bus, truck
CONFIDENCE_THRESHOLD = 0.35
IOU_THRESHOLD = 0.45
MODEL_PATH = "yolov8n.pt"         # swap for yolov8s/m/l/x for higher accuracy

# Virtual counting line endpoints (x1,y1) → (x2,y2)
# Adjust these to match your camera angle / road orientation.
LINE_START = sv.Point(0, 360)
LINE_END   = sv.Point(1280, 360)

COLORS = sv.ColorPalette.DEFAULT


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_annotators(line_thickness: int = 2, text_scale: float = 0.6):
    """Create supervision annotator objects."""
    box_annotator  = sv.BoxAnnotator(thickness=line_thickness, color=COLORS)
    label_ann      = sv.LabelAnnotator(text_scale=text_scale, color=COLORS)
    trace_ann      = sv.TraceAnnotator(thickness=1, trace_length=30, color=COLORS)
    line_annotator = sv.LineZoneAnnotator(
        thickness=line_thickness,
        text_thickness=line_thickness,
        text_scale=text_scale,
    )
    return box_annotator, label_ann, trace_ann, line_annotator


def draw_stats_overlay(frame: np.ndarray, in_count: int, out_count: int) -> np.ndarray:
    """Burn IN / OUT / OCCUPANCY counters into the top-left corner."""
    occupancy = in_count - out_count
    stats = [
        (f"IN  : {in_count}",   (0, 200, 80)),
        (f"OUT : {out_count}",  (0, 80, 220)),
        (f"OCC : {occupancy}",  (220, 160, 0)),
    ]
    x, y0 = 18, 36
    for i, (text, color) in enumerate(stats):
        y = y0 + i * 34
        cv2.rectangle(frame, (x - 6, y - 22), (x + 220, y + 8), (15, 15, 15), -1)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, color, 2, cv2.LINE_AA)
    return frame


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(source: str, output: str | None, show: bool) -> None:
    # ---- Model & tracker --------------------------------------------------
    model   = YOLO(MODEL_PATH)
    tracker = sv.ByteTrack()

    # ---- Counting line ----------------------------------------------------
    line_zone = sv.LineZone(start=LINE_START, end=LINE_END)

    # ---- Annotators -------------------------------------------------------
    box_ann, label_ann, trace_ann, line_ann = build_annotators()

    # ---- Video I/O --------------------------------------------------------
    cap = cv2.VideoCapture(source if source != "0" else 0)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source!r}")

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0

    writer = None
    if output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output, fourcc, fps, (width, height))

    frame_idx = 0
    print(f"[INFO] Processing source: {source}")
    print(f"[INFO] Resolution: {width}x{height} @ {fps:.1f} fps")
    print("[INFO] Press 'q' to quit.\n")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # ---- YOLO inference -----------------------------------------------
        results = model(
            frame,
            classes=VEHICLE_CLASSES,
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            verbose=False,
        )[0]

        # ---- Convert to supervision Detections ----------------------------
        detections = sv.Detections.from_ultralytics(results)
        if len(detections) == 0:
            annotated = frame.copy()
            line_ann.annotate(annotated, line_counter=line_zone)
            draw_stats_overlay(annotated, line_zone.in_count, line_zone.out_count)
            if writer:
                writer.write(annotated)
            if show:
                cv2.imshow("Vehicle Counter", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            continue

        # ---- Tracking ---------------------------------------------------------
        detections = tracker.update_with_detections(detections)

        # ---- Line-crossing logic ----------------------------------------------
        line_zone.trigger(detections)

        # ---- Build labels -----------------------------------------------------
        class_names = model.model.names
        labels = [
            f"#{tracker_id} {class_names[class_id]} {conf:.2f}"
            for tracker_id, class_id, conf in zip(
                detections.tracker_id,
                detections.class_id,
                detections.confidence,
            )
        ]

        # ---- Annotate frame ---------------------------------------------------
        annotated = frame.copy()
        annotated = trace_ann.annotate(annotated, detections=detections)
        annotated = box_ann.annotate(annotated, detections=detections)
        annotated = label_ann.annotate(annotated, detections=detections, labels=labels)
        line_ann.annotate(annotated, line_counter=line_zone)
        draw_stats_overlay(annotated, line_zone.in_count, line_zone.out_count)

        # ---- Output -----------------------------------------------------------
        if writer:
            writer.write(annotated)
        if show:
            cv2.imshow("Vehicle Counter", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        # ---- Progress ---------------------------------------------------------
        if frame_idx % 50 == 0:
            print(
                f"  Frame {frame_idx:>6} | "
                f"Detections: {len(detections):>2} | "
                f"IN: {line_zone.in_count:>4} | "
                f"OUT: {line_zone.out_count:>4} | "
                f"OCC: {line_zone.in_count - line_zone.out_count:>4}"
            )

    # ---- Cleanup --------------------------------------------------------------
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print("\n=== Final Results ===")
    print(f"  Total IN       : {line_zone.in_count}")
    print(f"  Total OUT      : {line_zone.out_count}")
    print(f"  Net Occupancy  : {line_zone.in_count - line_zone.out_count}")
    print(f"  Frames processed: {frame_idx}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Vehicle detection and in/out counting with YOLOv8 + ByteTrack"
    )
    parser.add_argument(
        "--source", default="0",
        help="Video source: file path, 0 for webcam, or RTSP URL (default: 0)"
    )
    parser.add_argument(
        "--output", default=None,
        help="Optional path to save annotated output video (e.g. out.mp4)"
    )
    parser.add_argument(
        "--no-show", action="store_true",
        help="Disable live preview window (useful for headless servers)"
    )
    args = parser.parse_args()

    run(
        source=args.source,
        output=args.output,
        show=not args.no_show,
    )
