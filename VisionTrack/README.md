# VisionTrack

**Computer Vision Feature Detection and Motion Tracking**

A complete implementation of the supplied project proposal: five Jupyter
notebooks, six algorithms implemented with NumPy, OpenCV corner detection and
sparse optical flow, an annotated traffic video, and reproducible evaluation.
Start with [the final demo](notebooks/05_final_demo.ipynb) to see the complete
pipeline. Saved notebook outputs can be viewed without running the code.

![Pipeline overview](outputs/comparisons/pipeline_overview.png)

## Run using your existing course environment

From the **Computer Vision** course folder:

```bash
cd Project/VisionTrack
../../cv-venv/bin/python -m notebook notebooks/05_final_demo.ipynb
```

In Jupyter, select **Kernel → Restart Kernel and Run All Cells** to reproduce
the demo. The code needs Python 3.10 or newer and the packages below. It does
not need a GPU, an API key, training data, or model downloads.

Run without Jupyter from the same project folder:

```bash
../../cv-venv/bin/python run_demo.py
../../cv-venv/bin/python -m unittest discover -s tests -v
```

## Set up on another machine

From the `VisionTrack` folder on macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m notebook notebooks/05_final_demo.ipynb
```

On Windows, activate with `.venv\Scripts\activate` instead. Choose the kernel
belonging to the environment where the requirements were installed. On a
machine without a display, the CLI can use `MPLBACKEND=Agg`.

## Notebook guide

| Notebook | Demonstration |
|---|---|
| [01_camera_geometry](notebooks/01_camera_geometry.ipynb) | Pinhole projection, wireframe cube, rotation/translation, focal length and depth |
| [02_image_filtering](notebooks/02_image_filtering.ipynb) | True convolution, Gaussian weights, noise reduction, separable filtering |
| [03_edges_and_pyramids](notebooks/03_edges_and_pyramids.ipynb) | Signed Sobel derivatives, magnitude, orientation, four pyramid levels |
| [04_feature_tracking](notebooks/04_feature_tracking.ipynb) | Corner detection, stable track IDs, trajectories, survival and blank frames |
| [05_final_demo](notebooks/05_final_demo.ipynb) | Complete video pipeline, exports, numerical results and measured runtime |

Each notebook runs independently. `src/` holds the implementations so they can
be reused and tested. Notebooks explain the equations, conventions, parameters,
results and limitations; their processing calls use those source modules.

## Pipeline and implementation ownership

```text
Video frame ─→ grayscale ─→ custom Gaussian smoothing ─┬─→ custom Sobel maps
                                                     └─→ corners + LK flow
                                                               ↓
                                                    trajectories + video
```

| Component | Implementation |
|---|---|
| Convolution | NumPy: flip mask, reflect-pad, sum weighted image slices |
| Gaussian kernel and smoothing | NumPy: normalized sampled weights, two custom 1D convolution passes |
| Sobel X/Y | Custom convolution with signed derivative masks |
| Magnitude and direction | NumPy `hypot` and `arctan2` |
| Gaussian pyramid | Custom convolution with the 5-tap binomial mask, then stride-2 sampling |
| Pinhole camera | NumPy world-to-camera transform and perspective divide |
| Grayscale conversion, video decode/encode | OpenCV |
| Shi–Tomasi corner detection | OpenCV `goodFeaturesToTrack` |
| Pyramidal Lucas–Kanade | OpenCV `calcOpticalFlowPyrLK` |
| Match validation, replenishment, stable IDs, bounded trails | Custom tracker around OpenCV |

The standalone custom pyramid demonstrates multiscale processing. OpenCV
builds its own internal pyramids for LK. The camera demo is separate and does
not claim calibration or 3D reconstruction of the traffic footage.

## Inputs and configuration

`data/sample_video.mp4` contains the first 150 frames of the existing course
video `data/traffic-short.mp4`, resized from 1920 × 1080 to 640 × 360. Provenance
is recorded in `data/sample_video.json`. This is real traffic footage, not a
generated scene. The original creator/license was not established; use your
own or appropriately licensed footage for public distribution.

After activating an environment, use your own video:

```bash
python run_demo.py --video /path/to/video.mp4 --max-frames 300 --width 640 --output outputs/my_video
```

Omit `--max-frames` to process all decodable frames. Aspect ratio is preserved;
the encoder requires even dimensions, so an odd final row/column is cropped.
Output video keeps the input FPS and omits audio. Each run replaces files in
the selected output directory. Use a different `--output` for each experiment.

Recreate the included sample from the original course video:

```bash
python run_demo.py --prepare-sample ../../data/traffic-short.mp4
```

Tune tracking in `TrackingConfig` in a notebook or Python script:

```python
from src.pipeline import run_pipeline
from src.tracking import TrackingConfig

config = TrackingConfig(max_corners=200, gaussian_sigma=1.2,
                        window_size=21, pyramid_levels=3,
                        forward_backward_threshold=1.0,
                        redetect_interval=10, trail_length=30)
summary = run_pipeline(config=config)
```

Defaults use 5 × 5 smoothing, a 21 × 21 LK window, OpenCV levels 0–3, a 1-pixel
round-trip threshold, redetection every 10 frames, and 30-position trails.

## Generated results

| File under `outputs/` | Contents |
|---|---|
| `tracked_video.mp4` | Full annotated video using MPEG-4 Part 2 (`mp4v`) |
| `tracking_preview.gif` | Browser-compatible preview, every third frame, at most 60 GIF frames |
| `tracking_metrics.csv` | Per-frame attempted, accepted, lost, new and active features, displacement, round-trip error, runtime |
| `evaluation.json` | Numerical errors, runtime summary, configuration, library versions |
| `edge_maps/sobel_magnitude.png` | Normalized edge visualization |
| `comparisons/pipeline_overview.png` | Six processing-stage panels |
| `comparisons/gaussian_pyramid.png` | Multiscale representation |
| `comparisons/camera_projection.png` | Camera demo, generated by notebook 01 |
| `comparisons/tracking_metrics.png` | Feature counts and per-frame runtime |
| `comparisons/first_frame.png`, `detected_corners.png`, `last_tracked_frame.png` | Individual inspection frames |

Some browsers cannot decode `mp4v`; the notebooks embed a GIF preview. Open
the MP4 with a desktop video player to view every processed frame.

## Evaluation and correctness

The numerical evaluation compares our output with `cv2.filter2D`,
`cv2.GaussianBlur`, `cv2.Sobel`, and `cv2.pyrDown`. All comparisons use float64,
matching kernels, and reflect-101 boundaries. MAE and maximum absolute error
are reported. The agreement tolerance is `atol=1e-9`, `rtol=1e-12`.

Convolution is deliberately tested with an asymmetric kernel, because a
symmetric Gaussian cannot expose an accidental correlation implementation.
The OpenCV reference mask is flipped. The pyramid uses OpenCV's exact binomial
weights rather than comparing against a different sampled Gaussian.

For tracking, accepted/attempted **transitions** measure consistency, not
ground-truth accuracy. First-frame detection and replenishment do not count as
successful transitions. Frames with no attempts have undefined retention
(`None` in Python, `null` in JSON, empty CSV field). Runtime includes smoothing,
Sobel, tracking and drawing, with video I/O excluded from `processing_ms`.
Wall-loop throughput includes loop I/O. Final plot/report generation is excluded
from both timing definitions. Hardware and system load affect timings.

The tests cover OpenCV agreement, odd/even/singleton shapes, an impulse
convolution, separable filtering, derivative sign, perspective geometry,
invalid inputs, known (3, 2)-pixel translation, featureless/recovered frames,
and decoded end-to-end exports. Run them with:

```bash
python -m unittest discover -s tests -v
```

To execute all notebooks and save their outputs using the active interpreter:

```bash
python tools/execute_notebooks.py
```

This starts local Jupyter kernels; it needs permission to use localhost ports.
`python tools/build_notebooks.py` regenerates notebook source and **clears saved
outputs**; use it only when intentionally rebuilding the teaching notebooks.

## Limitations

This is sparse visual-feature tracking. Points can belong to stationary roads,
shadows or buildings as well as vehicles. It does not count cars, assign vehicle
identities, measure physical speed, or infer camera calibration. Occlusion,
rapid motion, repetitive textures, illumination changes and camera cuts can
break optical flow. High retention on static background does not establish
accurate vehicle motion. A labeled tracking benchmark is needed to quantify
real-world accuracy; the synthetic translation test provides a controlled check.

## References

- The supplied **Computer Vision Project Proposal.docx** defines project scope.
- [OpenCV optical flow tutorial](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html)
  for Shi–Tomasi and pyramidal Lucas–Kanade usage.
- [OpenCV image filtering API](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html)
  for correlation, Sobel, Gaussian and pyramid reference conventions.

See [REPORT.md](REPORT.md) for the measured results and a presentation guide.
