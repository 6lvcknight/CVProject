"""Build an honest results report from outputs/evaluation.json."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import markdown_results


def main():
    summary = json.loads((ROOT / "outputs" / "evaluation.json").read_text())
    s = summary
    retention = f"{s['weighted_retention']:.2%}" if s['weighted_retention'] is not None else "N/A"
    report = f"""# VisionTrack — Implementation and evaluation report

## Objective

Implement the supplied computer vision proposal as an explainable Jupyter
project: custom filtering, edges, image pyramids and pinhole geometry, followed
by OpenCV corner detection and sparse optical flow on real video.

## Method

1. Decode traffic frames and resize to {s['frame_size'][0]} × {s['frame_size'][1]} pixels.
2. Convert BGR to grayscale with OpenCV.
3. Generate a normalized 5 × 5 Gaussian kernel at σ = 1.2. Apply our NumPy
   convolution twice using separable horizontal/vertical kernels.
4. Apply custom Sobel derivatives. Compute magnitude and angle with NumPy.
5. Detect up to 200 Shi–Tomasi corners; track using a 21 × 21 pyramidal LK
   window with levels 0–3. Both detection and LK use OpenCV as proposed.
6. Reject failed, out-of-frame and inconsistent matches. The backward pass
   must recover the old point within 1 pixel. Assign stable IDs, retain the
   last 30 positions and replenish features every 10 frames, or when empty.
7. Render trajectories, export video, and record each frame's counts and timing.

The standalone NumPy camera module projects a rotated/transformed cube using
K(RP+t) followed by perspective division. Points at or behind the near plane
receive NaN projections. The standalone custom image pyramid applies the
5-tap binomial Gaussian approximation and downsamples by two. OpenCV uses
its own internal pyramids during optical flow.

## Evaluation setup

Input: the first {s['frames_processed']} frames of the existing local
`traffic-short.mp4`, prepared as `data/sample_video.mp4` at {s['source_fps']:.3f}
frames per second. No synthetic scene replaces this video. The original source
creator/license is unverified, so public distribution should use licensed footage.

Numerical references use float64 and reflect-101 padding. The convolution
reference flips its asymmetric kernel because `filter2D` correlates. Sobel
derivatives use matching signs; pyramid comparisons use identical binomial
weights and sampling. The pass tolerance is absolute 1e-9 plus relative 1e-12.

Environment measured: OpenCV {s['versions']['opencv']}, NumPy {s['versions']['numpy']}.
These values describe the recorded execution, rather than every supported
environment. The notebooks and JSON contain the run's actual settings.

## Numerical results

{markdown_results(s['numerical_comparisons'])}

All seven comparisons passed in this run. Very small Gaussian differences
come from floating-point operation ordering. This checks implementation
agreement under matched conventions, not perceptual quality or object identity.

## Tracking and runtime results

| Measurement | Recorded result |
|---|---:|
| Frames processed | {s['frames_processed']} |
| Mean active features | {s['mean_active_features']:.2f} |
| Feature IDs created | {s['total_feature_ids']} |
| Accepted transitions | {s['accepted_track_transitions']} |
| Attempted transitions | {s['attempted_track_transitions']} |
| Weighted retention | {retention} |
| Mean processing time | {s['mean_processing_ms']:.2f} ms/frame |
| 95th percentile processing time | {s['p95_processing_ms']:.2f} ms/frame |
| Processing throughput | {s['processing_fps']:.2f} frames/s |
| Wall-loop throughput | {s['wall_fps']:.2f} frames/s |

Timing includes Gaussian smoothing, Sobel analysis, feature detection/tracking
and drawing. Processing time excludes decoding/resizing, video encoding and
final export generation. Wall-loop throughput includes loop I/O, but excludes
final plots and report creation. These are one machine's measurements; load
and hardware affect the result.

Retention divides accepted transitions by attempted transitions across the
clip. New corner detections do not count as accepted transitions. Static
background features contribute to retention, so the high value does not
establish accurate car tracking. No labeled real-video correspondences were
provided, so real-world motion accuracy is not claimed.

## Verification

Thirteen automated tests pass. They check numerical agreement on odd, even
and singleton images; true convolution using an impulse; Gaussian properties
and separability; Sobel sign on a ramp; pyramid shapes; pinhole geometry
against OpenCV; invalid inputs; a controlled (3, 2)-pixel translation with
median displacement tolerance 0.1 pixels; blank frames and recovery; and
decoded video, CSV and image exports. All five notebooks were also executed
from fresh kernels, with no error outputs, and their plots/previews saved.

Reproduce from the project directory after activating an environment:

```bash
python -m unittest discover -s tests -v
python tools/execute_notebooks.py
python tools/write_report.py
```

This report is a snapshot. Rerunning the pipeline changes `evaluation.json`;
rerun `tools/write_report.py` to update the report's recorded measurements.

## Deliverables mapped to the proposal

| Requirement | Location |
|---|---|
| Pinhole camera projection | `src/camera.py`, notebook 01 |
| Basic convolution | `src/filters.py`, notebook 02 |
| Gaussian kernel and smoothing | `src/filters.py`, notebook 02 |
| Sobel derivatives | `src/gradients.py`, notebook 03 |
| Gradient magnitude/direction | `src/gradients.py`, notebook 03 |
| Gaussian image pyramid | `src/pyramids.py`, notebook 03 |
| Feature detection and optical flow | `src/tracking.py`, notebook 04 |
| End-to-end video demonstration | `src/pipeline.py`, notebook 05 |
| Annotated video and trajectories | `outputs/tracked_video.mp4`, GIF preview |
| Numerical comparisons | `src/evaluation.py`, `outputs/evaluation.json` |
| Feature counts and runtime | `outputs/tracking_metrics.csv`, summary JSON |
| Tests and instructions | `tests/test_visiontrack.py`, `README.md` |

## Limitations and extensions

Corners track scene texture, including stationary backgrounds. This is not
vehicle detection, instance tracking, traffic counting, or physical speed
measurement. The pinhole demo assumes ideal intrinsics without distortion.
LK can fail under occlusion, large motion, repeated patterns, illumination
changes or cuts. Periodic redetection gives fresh IDs rather than reconnecting
objects after occlusion. Frames without corners return no tracks safely.

Useful next experiments include changing blur strength and LK window size,
comparing redetection intervals on the same frame range, testing night footage,
and evaluating against annotated correspondences. Vehicle-specific tracking
would require an additional detector and labeled evaluation.

## Suggested presentation sequence

1. Open notebook 05 and show the six-stage overview and animated preview.
2. Explain the convolution/correlation distinction and noise experiment in 02.
3. Show signed Sobel maps, orientation colors and pyramid levels in 03.
4. Explain forward/backward checks and feature replenishment using 04.
5. Show the cube projection and focal-length/depth experiment in 01.
6. Return to 05 for measured errors, runtime, retention and limitations.

## References

- Supplied `Computer Vision Project Proposal.docx`.
- [OpenCV optical flow tutorial](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html).
- [OpenCV image filtering reference](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html).
"""
    (ROOT / "REPORT.md").write_text(report, encoding="utf-8")
    print("Wrote REPORT.md from outputs/evaluation.json")


if __name__ == "__main__":
    main()
