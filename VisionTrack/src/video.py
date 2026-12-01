"""Video I/O, reproducible sample preparation, and notebook display helpers."""

from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample_video.mp4"


def resize_frame(frame, width=None):
    if width is None or frame.shape[1] <= width:
        return frame
    if not isinstance(width, int) or width < 2:
        raise ValueError("width must be an integer >= 2")
    height = max(2, round(frame.shape[0] * width / frame.shape[1]))
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def read_frame(path=SAMPLE, index=0, width=640):
    if not isinstance(index, int) or index < 0:
        raise ValueError("index must be a nonnegative integer")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path}")
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Cannot decode frame {index}: {path}")
        return resize_frame(frame, width)
    finally:
        capture.release()


def open_writer(path, fps, size):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        writer.release()
        raise RuntimeError("MP4 writer unavailable. Install an OpenCV build with FFmpeg support.")
    return writer


def prepare_sample(source, destination=SAMPLE, frames=150, width=640):
    """Extract a short, resized real clip; records provenance alongside it."""
    import json
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Source and destination must differ")
    if frames < 1:
        raise ValueError("frames must be positive")
    capture = cv2.VideoCapture(str(source))
    writer = None
    count = 0
    try:
        if not capture.isOpened():
            raise FileNotFoundError(f"Cannot open video: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.
        while count < frames:
            ok, frame = capture.read()
            if not ok:
                break
            frame = resize_frame(frame, width)
            # mp4v silently truncates odd dimensions; make the saved size explicit.
            h, w = frame.shape[:2]
            frame = frame[:h - h % 2, :w - w % 2]
            if writer is None:
                writer = open_writer(destination, fps, (frame.shape[1], frame.shape[0]))
            writer.write(frame)
            count += 1
        if not count:
            raise ValueError("Source video contains no decodable frames")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    metadata = {"source": source.name, "source_kind": "existing local video",
                "frames": count, "fps": fps, "width": frame.shape[1],
                "height": frame.shape[0], "start_frame": 0,
                "note": "Excerpt for local coursework. Original creator/license not established; verify before redistribution."}
    destination.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def save_gray(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(values, dtype=float)
    peak = float(values.max(initial=0))
    image = np.uint8(np.clip(values / peak * 255 if peak else values, 0, 255))
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write image: {path}")


def show_images(images, titles, columns=3, cmap="gray", figsize=None):
    import matplotlib.pyplot as plt
    if len(images) != len(titles) or not images or columns < 1:
        raise ValueError("Provide matching nonempty images/titles and positive columns")
    rows = (len(images) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=figsize or (5 * columns, 3.4 * rows),
                             squeeze=False, constrained_layout=True)
    for ax in axes.flat:
        ax.axis("off")
    for ax, image, title in zip(axes.flat, images, titles):
        ax.imshow(image, cmap=cmap)
        ax.set_title(title, loc="left", fontsize=11)
    return fig
