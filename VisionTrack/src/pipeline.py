"""End-to-end video processing, measurements, and exported artifacts."""

import csv
import json
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
from PIL import Image
from .evaluation import evaluate_algorithms
from .gradients import edge_maps, orientation_rgb
from .pyramids import gaussian_pyramid
from .tracking import FeatureTracker, TrackingConfig, preprocess
from .video import ROOT, SAMPLE, open_writer, resize_frame, save_gray, show_images


def run_pipeline(video_path=SAMPLE, output_dir=None, max_frames=None, width=640, config=None):
    """Run once; export MP4, a browser-safe GIF, images, CSV metrics and JSON.

    processing_ms includes custom smoothing, Sobel, optical flow, and drawing.
    It excludes decoding, resizing, encoding and disk writes. wall_fps includes
    the processing loop and its I/O, but excludes the final report/plot exports.
    """
    if max_frames is not None and (not isinstance(max_frames, int) or max_frames < 1):
        raise ValueError("max_frames must be a positive integer or None")
    config = config or TrackingConfig()
    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir) if output_dir is not None else ROOT / "outputs"
    output_dir = output_dir.resolve()
    video_output = output_dir / "tracked_video.mp4"
    if video_path == video_output:
        raise ValueError("Input video cannot be the output video")
    if width is not None and (not isinstance(width, int) or width < 2):
        raise ValueError("width must be an integer >= 2 or None")
    capture = cv2.VideoCapture(str(video_path))
    writer = None
    rows, previews = [], []
    first = None
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.
    tracker = FeatureTracker(config)
    start = perf_counter()
    try:
        if not capture.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")
        while max_frames is None or len(rows) < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            frame = resize_frame(frame, width)
            h, w = frame.shape[:2]
            frame = frame[:h - h % 2, :w - w % 2]
            if writer is None:
                writer = open_writer(video_output, fps, (frame.shape[1], frame.shape[0]))
            before = perf_counter()
            smooth = preprocess(frame, config)
            maps = edge_maps(smooth)
            metrics = tracker.update(smooth)
            annotated = tracker.draw(frame, metrics)
            metrics["processing_ms"] = (perf_counter() - before) * 1000
            rows.append(metrics)
            writer.write(annotated)
            if first is None:
                first = (frame.copy(), smooth.copy(), maps, annotated.copy())
            if metrics["frame"] % 3 == 0 and len(previews) < 60:
                thumb = resize_frame(annotated, 480)
                previews.append(Image.fromarray(cv2.cvtColor(thumb, cv2.COLOR_BGR2RGB)))
            last_annotated = annotated
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    wall_seconds = perf_counter() - start
    if not rows:
        raise ValueError(f"Video has no decodable frames: {video_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    previews[0].save(output_dir / "tracking_preview.gif", save_all=True,
                     append_images=previews[1:], loop=0, duration=max(10, round(3000 / fps)))
    with (output_dir / "tracking_metrics.csv").open("w", newline="") as stream:
        writer_csv = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer_csv.writeheader()
        writer_csv.writerows(rows)
    numerical = evaluate_algorithms(cv2.cvtColor(first[0], cv2.COLOR_BGR2GRAY))
    processing_ms = np.array([r["processing_ms"] for r in rows])
    attempted = sum(r["attempted"] for r in rows)
    tracked = sum(r["tracked"] for r in rows)
    summary = {
        "input_video": str(video_path), "frames_processed": len(rows), "source_fps": fps,
        "frame_size": [first[0].shape[1], first[0].shape[0]],
        "mean_processing_ms": float(processing_ms.mean()),
        "p95_processing_ms": float(np.percentile(processing_ms, 95)),
        "processing_fps": float(1000 / processing_ms.mean()),
        "loop_wall_seconds": wall_seconds, "wall_fps": len(rows) / wall_seconds,
        "mean_active_features": float(np.mean([r["active"] for r in rows])),
        "total_feature_ids": tracker.next_id,
        "attempted_track_transitions": attempted, "accepted_track_transitions": tracked,
        "weighted_retention": tracked / attempted if attempted else None,
        "config": config.as_dict(), "numerical_comparisons": numerical,
        "versions": {"opencv": cv2.__version__, "numpy": np.__version__},
        "timing_definition": "Processing includes smoothing, Sobel, tracking, drawing; excludes video I/O and final exports.",
        "retention_definition": "Accepted transitions / attempted transitions, with forward-backward checking; not ground-truth accuracy.",
        "artifacts": {"video": "tracked_video.mp4", "preview": "tracking_preview.gif",
                      "metrics": "tracking_metrics.csv", "overview": "comparisons/pipeline_overview.png"}}
    (output_dir / "evaluation.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    export_figures(first, last_annotated, rows, output_dir)
    return summary


def export_figures(first, last, rows, output_dir):
    import matplotlib.pyplot as plt
    output_dir = Path(output_dir)
    comparisons = output_dir / "comparisons"
    comparisons.mkdir(parents=True, exist_ok=True)
    original, smooth, maps, corners = first
    rgb = lambda bgr: cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    save_gray(output_dir / "edge_maps" / "sobel_magnitude.png", maps["magnitude"])
    figure = show_images(
        [rgb(original), cv2.cvtColor(original, cv2.COLOR_BGR2GRAY), smooth,
         maps["magnitude"], orientation_rgb(maps["magnitude"], maps["direction"]), rgb(last)],
        ["Input traffic footage", "Grayscale", "Custom Gaussian smoothing",
         "Custom Sobel magnitude", "Gradient orientation · hue = angle", "Tracked feature trajectories"],
        columns=3)
    figure.savefig(comparisons / "pipeline_overview.png", dpi=150)
    plt.close(figure)
    pyramid = gaussian_pyramid(smooth, 4)
    fig = show_images(pyramid, [f"Pyramid level {i}" for i in range(len(pyramid))], columns=4)
    fig.savefig(comparisons / "gaussian_pyramid.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, constrained_layout=True)
    frames = [r["frame"] for r in rows]
    axes[0].plot(frames, [r["active"] for r in rows], label="Active", color="#246e80")
    axes[0].plot(frames, [r["tracked"] for r in rows], label="Tracked from previous", color="#b06a38")
    axes[0].set_ylabel("Feature count")
    axes[0].legend()
    axes[1].plot(frames, [r["processing_ms"] for r in rows], color="#246e80")
    axes[1].set(xlabel="Frame", ylabel="Processing time (ms)")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(comparisons / "tracking_metrics.png", dpi=150)
    plt.close(fig)
    for name, frame in [("first_frame.png", original), ("detected_corners.png", corners),
                        ("last_tracked_frame.png", last)]:
        if not cv2.imwrite(str(comparisons / name), frame):
            raise OSError(f"Cannot write {name}")
