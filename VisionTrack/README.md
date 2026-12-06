# VisionTrack

VisionTrack detects and tracks visual features across frames of a traffic video. The project combines image filtering, edge detection, Gaussian pyramids, and sparse optical flow. The [project notebook](notebooks/project.ipynb) contains all five demonstrations and their saved results. The [course report](report.pdf) describes the methods and evaluation.

## Run the notebook

Use Python 3.10 or newer. From the `VisionTrack/` directory, run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m notebook notebooks/project.ipynb
```

On Windows PowerShell, create the environment with `py -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`. Then run the same install and launch commands.

In Jupyter, select the Python kernel from `.venv` and choose **Kernel → Restart Kernel and Run All Cells**. The bundled video is available at [data/sample_video.mp4](data/sample_video.mp4). The final section runs on 150 frames at 640 × 360 and refreshes the generated files under `outputs/`.

To try another video, change `VIDEO_PATH` in Section 5. Set `MAX_FRAMES = None` to process the full input and give `OUTPUT_DIR` a different path to keep the bundled results.

## Notebook guide

| Section | What it demonstrates |
| --- | --- |
| 1. Camera geometry | Pinhole projection of a wireframe cube and the effects of depth and focal length |
| 2. Convolution and Gaussian filtering | Kernel flipping, noise reduction, and separable filtering |
| 3. Edges and image pyramids | Signed Sobel gradients, gradient magnitude and direction, and multiscale downsampling |
| 4. Feature detection and motion tracking | Corner detection, track validation, track replenishment, and recovery after a blank frame |
| 5. Complete project demonstration | Annotated video, numerical comparisons, retention, and runtime measurements |

## Implementation

The NumPy implementations in `src/` cover pinhole projection, convolution, Gaussian filtering, Sobel gradients, Gaussian pyramids, and pyramidal Lucas–Kanade optical flow. OpenCV provides Shi–Tomasi corner detection, grayscale conversion, video decoding and encoding, and numerical reference functions.

The video pipeline smooths each grayscale frame. It uses the smoothed frame to generate Sobel visualizations and supplies the same frame to the tracker. The Lucas–Kanade implementation builds Gaussian pyramids for consecutive frames and uses gradients at each level to estimate feature motion. A forward–backward check rejects inconsistent matches. Accepted features keep their IDs and trails, and new detections replenish lost features. The cube projection is a standalone camera-geometry demonstration.

## Saved results

| File | Contents |
| --- | --- |
| [tracking_preview.gif](outputs/tracking_preview.gif) | Animated preview of the feature tracks |
| [tracked_video.mp4](outputs/tracked_video.mp4) | Full annotated video |
| [pipeline_overview.png](outputs/comparisons/pipeline_overview.png) | Input, processing stages, and tracked features |
| [tracking_metrics.csv](outputs/tracking_metrics.csv) | Per-frame feature counts, tracking statistics, and timing |
| [evaluation.json](outputs/evaluation.json) | Run settings, numerical comparisons, and summary metrics |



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

## Limitations

This is sparse visual-feature tracking. Points can belong to stationary roads,
shadows or buildings as well as vehicles. It does not count cars, assign vehicle
identities, measure physical speed, or infer camera calibration. Occlusion,
rapid motion, repetitive textures, illumination changes and camera cuts can
break optical flow. High retention on static background does not establish
accurate vehicle motion. A labeled tracking benchmark is needed to quantify
real-world accuracy; the synthetic translation test provides a controlled check.

## References
- [OpenCV optical flow tutorial](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html)
  for Shi–Tomasi and pyramidal Lucas–Kanade usage.
- [OpenCV image filtering API](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html)
  for correlation, Sobel, Gaussian and pyramid reference conventions.

See [REPORT.md](REPORT.md) for the measured results and a presentation guide.
