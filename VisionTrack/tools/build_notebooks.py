"""Regenerate the five teaching notebooks. Clears saved execution outputs."""

from pathlib import Path
import textwrap
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

BOOTSTRAP = '''
from pathlib import Path
import os
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image, FileLink

# Supports launching Jupyter from VisionTrack, notebooks/, or the course folder.
candidates = [candidate for parent in (Path.cwd(), *Path.cwd().parents)
              for candidate in (parent, parent / "VisionTrack", parent / "Project" / "VisionTrack")]
ROOT = next((p for p in candidates if (p / "src" / "tracking.py").exists()), None)
if ROOT is None:
    raise RuntimeError("Launch Jupyter from the VisionTrack folder or its parent.")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.video import SAMPLE, read_frame, show_images
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10,
                     "axes.titleweight": "semibold", "image.cmap": "gray"})
print(f"VisionTrack | OpenCV {cv2.__version__} | NumPy {np.__version__}")
'''


def markdown(source):
    return nbf.v4.new_markdown_cell(textwrap.dedent(source).strip())


def code(source):
    return nbf.v4.new_code_cell(textwrap.dedent(source).strip())


def write(name, cells):
    notebook = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}})
    path = ROOT / "notebooks" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    nbf.validate(notebook)
    nbf.write(notebook, path)
    print(path.name)


def main():
    write("01_camera_geometry.ipynb", [
        markdown(r'''
        # VisionTrack · 01 / Camera geometry
        **Question:** How does a 3D point become a pixel?

        This notebook implements the pinhole model in NumPy, projects a wireframe
        cube, and separates the effects of depth, focal length, and camera pose.
        It is a geometric demonstration; the traffic camera is not calibrated here.

        For a world point, first compute camera coordinates $P_c = RP_w+t$.
        Then $u=f_xX_c/Z_c+c_x$ and $v=f_yY_c/Z_c+c_y$.
        Focal lengths are in **pixels**, $t$ uses the same distance units as the
        points, and the principal point is $(c_x,c_y)$. Image y increases downward.
        ''') , code(BOOTSTRAP),
        code('''
        from src.camera import camera_matrix, project_points, rotation_y, wireframe_cube
        points, edges = wireframe_cube()
        K = camera_matrix(fx=500, fy=500, cx=320, cy=240)
        rotation = rotation_y(25)
        translation = np.array([0., 0., 6.])
        pixels, visible = project_points(points, K, rotation, translation)
        print("Camera matrix:\\n", K)
        print("Visible vertices:", visible.sum(), "/", len(points))
        print("First projected pixel:", pixels[0].round(2))
        '''),
        markdown('''
        ## Project the cube
        The left panel shows points after the world-to-camera transform; the
        right panel shows pixels on a 640 × 480 image. Edges are drawn only
        when both endpoints are in front of the camera.
        '''),
        code('''
        camera_points = points @ rotation.T + translation
        fig = plt.figure(figsize=(12, 5), constrained_layout=True)
        ax3d = fig.add_subplot(121, projection="3d")
        ax2d = fig.add_subplot(122)
        for a, b in edges:
            ax3d.plot(*camera_points[[a, b]].T, color="#267b85")
            if visible[a] and visible[b]:
                ax2d.plot(*pixels[[a, b]].T, color="#267b85", marker="o", markersize=4)
        for i, xy in enumerate(pixels):
            if visible[i]:
                ax2d.annotate(str(i), xy, xytext=(5, 4), textcoords="offset points")
        ax3d.set(xlabel="Camera X", ylabel="Camera Y", zlabel="Depth Z", title="Cube in camera coordinates")
        ax3d.set_box_aspect((1, 1, 1))
        ax2d.set(xlim=(0, 640), ylim=(480, 0), xlabel="u (pixels)", ylabel="v (pixels)", title="Pinhole projection")
        ax2d.set_aspect("equal")
        ax2d.scatter([320], [240], marker="+", color="#b96c3f", label="Principal point")
        ax2d.legend()
        (ROOT / "outputs" / "comparisons").mkdir(parents=True, exist_ok=True)
        fig.savefig(ROOT / "outputs" / "comparisons" / "camera_projection.png", dpi=150)
        plt.show()
        '''),
        markdown('''
        ## Controlled experiment: depth and focal length
        Doubling depth halves the displacement from the principal point.
        Increasing focal length magnifies the projection at fixed depth.
        Change `depths` or `focal_lengths` and run this cell again.
        '''),
        code('''
        depths = [4., 6., 10.]
        focal_lengths = [250., 500., 750.]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        for ax, settings, vary in [(axes[0], depths, "depth"), (axes[1], focal_lengths, "focal")]:
            for value in settings:
                focal, depth = (500., value) if vary == "depth" else (value, 6.)
                uv, valid = project_points(points, camera_matrix(focal), rotation_y(25), np.array([0., 0., depth]))
                for j, (a, b) in enumerate(edges):
                    if valid[a] and valid[b]:
                        ax.plot(*uv[[a, b]].T, label=f"{vary} = {value:g}" if j == 0 else None,
                                color=plt.cm.viridis(settings.index(value) / max(1, len(settings)-1)))
            ax.set(xlim=(0, 640), ylim=(480, 0), xlabel="u (pixels)", ylabel="v (pixels)")
            ax.set_aspect("equal")
            ax.legend()
        axes[0].set_title("Change depth · fixed focal length")
        axes[1].set_title("Change focal length · fixed depth")
        plt.show()
        '''),
        code('''
        invalid_points = np.array([[1., 1., 0.], [1., 1., -2.], [1., 1., 2.]])
        uv, valid = project_points(invalid_points, K)
        print("Positive-depth mask:", valid)
        print("Invalid projections use NaN:\\n", uv)
        assert np.isnan(uv[:2]).all()
        assert np.allclose(uv[2], [570, 490])
        '''),
        markdown('''
        **Interpretation.** Perspective size depends on the ratio of focal length
        to depth. Rotation also changes individual vertex depths. Positive depth
        does not guarantee that a point lies inside the image, and this model
        does not account for distortion, occlusion, or a real camera calibration.
        Implementation: `src/camera.py`. Continue with **02_image_filtering.ipynb**.
        ''')])

    write("02_image_filtering.ipynb", [
        markdown(r'''
        # VisionTrack · 02 / Convolution and Gaussian filtering
        **Question:** How does smoothing remove noise before feature tracking?

        We implement $I_{out}(x,y)=\sum_i\sum_j K(i,j)I(x-i,y-j)$
        with NumPy. This is true **convolution**: the kernel flips in both axes.
        OpenCV's `filter2D` performs correlation, so its reference mask is flipped.
        All numerical comparisons use float64 and `BORDER_REFLECT_101` padding.
        ''') , code(BOOTSTRAP),
        code('''
        from src.filters import convolve2d, gaussian_kernel, gaussian_blur
        from src.evaluation import evaluate_algorithms, markdown_results
        frame = read_frame(SAMPLE)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float64)
        kernel = gaussian_kernel(size=5, sigma=1.2)
        print("5 × 5 Gaussian kernel:\\n", np.round(kernel, 4))
        print("Kernel sum:", kernel.sum())
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(kernel, cmap="viridis")
        fig.colorbar(im, ax=ax, label="Normalized weight")
        ax.set_title("Gaussian weights · σ = 1.2")
        plt.show()
        '''),
        markdown(r'''
        ## Noise experiment
        A seeded random generator adds Gaussian noise (standard deviation 12
        intensity levels). The discrete kernel samples
        $\exp(-(x^2+y^2)/(2\sigma^2))$ and normalizes to unit sum.
        More smoothing reduces high-frequency noise, but also weakens fine corners.
        ''') ,
        code('''
        noisy = np.clip(gray + np.random.default_rng(42).normal(0, 12, gray.shape), 0, 255)
        sigmas = [0.6, 1.2, 2.4]
        filtered = [gaussian_blur(noisy, size=9, sigma=s) for s in sigmas]
        fig = show_images([gray, noisy, *filtered],
                          ["Original grayscale", "Added noise · std = 12", *[f"Custom Gaussian · σ = {s}" for s in sigmas]], columns=3)
        plt.show()
        '''),
        markdown('''
        ## Full 2D versus separable convolution
        A 2D Gaussian is an outer product of two 1D Gaussian kernels.
        Two passes reduce work from roughly k² to 2k weighted image additions
        per pixel. Both routes call our own convolution implementation.
        '''),
        code('''
        full = gaussian_blur(gray, 5, 1.2, separable=False)
        separable = gaussian_blur(gray, 5, 1.2, separable=True)
        print(f"Maximum separable difference: {np.max(np.abs(full - separable)):.3e}")
        assert np.allclose(full, separable, atol=1e-10)
        asymmetric = np.array([[1., 2., 0.], [-2., 0., 3.], [4., -1., 1.]]) / 8
        actual = convolve2d(gray, asymmetric)
        reference = cv2.filter2D(gray, cv2.CV_64F, asymmetric[::-1, ::-1], borderType=cv2.BORDER_REFLECT_101)
        wrong = cv2.filter2D(gray, cv2.CV_64F, asymmetric, borderType=cv2.BORDER_REFLECT_101)
        print(f"Matched convolution MAE: {np.abs(actual-reference).mean():.3e}")
        print(f"Unflipped correlation MAE: {np.abs(actual-wrong).mean():.3f}")
        display(Markdown(markdown_results(evaluate_algorithms(gray)[:2])))
        '''),
        markdown('''
        **Interpretation.** Normalization preserves constant brightness away from
        numeric roundoff. Reflection avoids the dark margins caused by zero padding.
        A symmetric Gaussian hides a convolution/correlation mistake, so the
        evaluation deliberately uses an asymmetric mask as well.
        Implementation: `src/filters.py`. Continue with **03_edges_and_pyramids.ipynb**.
        ''')])

    write("03_edges_and_pyramids.ipynb", [
        markdown(r'''
        # VisionTrack · 03 / Edges and image pyramids
        **Question:** Where does intensity change, and how does scale change a scene?

        Sobel derivatives estimate horizontal and vertical changes.
        $M=\sqrt{G_x^2+G_y^2}$ measures edge strength, and
        $\theta=\operatorname{atan2}(G_y,G_x)$ gives direction in $[-\pi,\pi]$.
        Image y increases downward. Our convolution masks are flipped relative
        to correlation masks so derivative signs match `cv2.Sobel`.
        ''') , code(BOOTSTRAP),
        code('''
        from src.filters import gaussian_blur
        from src.gradients import edge_maps, orientation_rgb, SOBEL_X, SOBEL_Y
        from src.pyramids import gaussian_pyramid
        from src.evaluation import evaluate_algorithms, markdown_results
        gray = cv2.cvtColor(read_frame(SAMPLE), cv2.COLOR_BGR2GRAY).astype(np.float64)
        smooth = gaussian_blur(gray)
        maps = edge_maps(smooth)
        print("Sobel X convolution mask:\\n", SOBEL_X)
        print("Sobel Y convolution mask:\\n", SOBEL_Y)
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
        images = [gray, smooth, maps["gx"], maps["gy"], maps["magnitude"],
                  orientation_rgb(maps["magnitude"], maps["direction"])]
        titles = ["Grayscale", "Gaussian smoothing", "Signed horizontal derivative", "Signed vertical derivative", "Gradient magnitude", "Orientation · hue = angle, value = strength"]
        bound = max(np.abs(maps["gx"]).max(), np.abs(maps["gy"]).max())
        for i, (ax, image, title) in enumerate(zip(axes.flat, images, titles)):
            kwargs = dict(cmap="coolwarm", vmin=-bound, vmax=bound) if i in (2, 3) else dict(cmap="gray")
            view = ax.imshow(image, **kwargs)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
            if i in (2, 3):
                fig.colorbar(view, ax=ax, shrink=.6)
        plt.show()
        '''),
        markdown('''
        ## Orientation key
        Hue encodes the gradient angle; brightness encodes magnitude. A black
        pixel has no meaningful orientation. Derivatives indicate intensity
        changes across edges; they do not directly encode an object's velocity.
        '''),
        code('''
        angles = np.linspace(-np.pi, np.pi, 360)
        key = orientation_rgb(np.ones((20, 360)), np.tile(angles, (20, 1)))
        fig, ax = plt.subplots(figsize=(10, 1.8), constrained_layout=True)
        ax.imshow(key, extent=(-180, 180, 0, 1), aspect="auto")
        ax.set(xlabel="Gradient direction (degrees)", yticks=[], xticks=[-180, -90, 0, 90, 180])
        plt.show()
        '''),
        markdown(r'''
        ## Gaussian pyramid
        Blur before downsampling to reduce aliasing. Each new level uses the
        separable binomial mask $[1,4,6,4,1]/16$ in both directions, then takes
        every second pixel. These are `pyrDown`'s fixed weights: a Gaussian
        approximation, distinct from the adjustable σ kernel in notebook 02.
        Odd dimensions round up. The custom pyramid is a teaching output;
        OpenCV constructs its own internal pyramids for Lucas–Kanade.
        ''') ,
        code('''
        pyramid = gaussian_pyramid(gray, levels=4)
        for i, level in enumerate(pyramid):
            print(f"Level {i}: {level.shape[1]} × {level.shape[0]}")
        show_images(pyramid, [f"Level {i} · {p.shape[1]} × {p.shape[0]}" for i, p in enumerate(pyramid)], columns=4)
        plt.show()
        display(Markdown(markdown_results(evaluate_algorithms(gray)[2:])))
        '''),
        markdown('''
        **Interpretation.** Fine markings disappear at coarser scales; large
        structures survive. Edges highlight intensity boundaries, including
        shadows and lane markings, so they are not vehicle detections. Matching
        float precision and border conventions yields small numerical errors.
        Implementations: `src/gradients.py`, `src/pyramids.py`.
        Continue with **04_feature_tracking.ipynb**.
        ''')])

    write("04_feature_tracking.ipynb", [
        markdown(r'''
        # VisionTrack · 04 / Feature detection and motion tracking
        **Question:** Which points can we reliably follow between frames?

        OpenCV's Shi–Tomasi detector finds corners with strong intensity changes
        in two directions. Pyramidal Lucas–Kanade estimates sparse motion under
        local brightness constancy and approximately coherent motion in a window.
        Linearizing brightness constancy gives $I_xu + I_yv + I_t \approx 0$.
        The local least-squares solution uses neighboring pixels; pyramid levels
        help handle larger displacements.

        `FeatureTracker` checks each forward match by tracking it back to the
        previous frame. A round-trip error above 1 pixel rejects the track.
        Lost points disappear; replacement points receive fresh IDs.
        ''') , code(BOOTSTRAP),
        code('''
        from src.tracking import FeatureTracker, TrackingConfig, preprocess
        config = TrackingConfig(max_corners=200, redetect_interval=10,
                                forward_backward_threshold=1.0, trail_length=30)
        tracker = FeatureTracker(config)
        capture = cv2.VideoCapture(str(SAMPLE))
        metrics, snapshots = [], []
        try:
            if not capture.isOpened():
                raise FileNotFoundError(SAMPLE)
            for frame_index in range(60):
                ok, frame = capture.read()
                if not ok:
                    break
                gray = preprocess(frame, config)
                row = tracker.update(gray)
                metrics.append(row)
                annotated = tracker.draw(frame, row)
                if frame_index in (0, 15, 30, 59):
                    snapshots.append((frame_index, cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)))
        finally:
            capture.release()
        if not metrics:
            raise ValueError("No frames could be decoded")
        show_images([image for _, image in snapshots],
                    [f"Frame {i} · corners and trajectories" for i, _ in snapshots], columns=2)
        plt.show()
        '''),
        markdown('''
        ## Track survival
        `attempted` counts points available in the previous frame; `tracked`
        counts accepted matches. `new_features` counts corners added afterward.
        `active = tracked + new_features` on each frame. Frame 0 only detects
        corners and has no motion estimates. Retention is undefined when there
        are no attempted matches, so it is stored as `None` rather than zero.
        '''),
        code('''
        frames = [r["frame"] for r in metrics]
        fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
        for key in ("active", "tracked", "new_features"):
            axes[0].plot(frames, [r[key] for r in metrics], label=key)
        axes[0].set_ylabel("Feature count")
        axes[0].legend()
        axes[1].plot(frames, [np.nan if r["retention"] is None else r["retention"] for r in metrics], color="#267b85")
        axes[1].set(xlabel="Frame", ylabel="Accepted / attempted", ylim=(0, 1.05))
        for ax in axes:
            ax.grid(alpha=.2)
        plt.show()
        attempts = sum(r["attempted"] for r in metrics)
        accepted = sum(r["tracked"] for r in metrics)
        print(f"Accepted transitions: {accepted} / {attempts}")
        print(f"Weighted retention: {accepted / attempts:.2%}" if attempts else "No trackable features")
        assert all(r["active"] == r["tracked"] + r["new_features"] for r in metrics)
        '''),
        markdown('''
        ## Low-texture behavior
        The tracker must handle frames without corners and recover when texture
        returns. This is separate from motion accuracy; retention measures
        consistency, not whether each correspondence matches ground truth.
        '''),
        code('''
        empty_tracker = FeatureTracker(config)
        blank = np.zeros((120, 160), dtype=np.uint8)
        first = empty_tracker.update(blank)
        second = empty_tracker.update(blank)
        print("Blank-frame active features:", second["active"])
        assert second["active"] == 0 and second["retention"] is None
        textured = np.random.default_rng(8).integers(0, 256, blank.shape, dtype=np.uint8)
        recovered = empty_tracker.update(textured)
        print("Features after texture returns:", recovered["new_features"])
        assert recovered["new_features"] > 0
        '''),
        markdown('''
        **Limitations.** Corners may lie on roads, cars, buildings, or shadows.
        This system tracks visual features; it does not identify vehicles or
        estimate physical speed. Occlusion, scene cuts, repetitive patterns,
        large motion, and lighting changes can break correspondence. Stable
        background features can produce high retention, even if cars track poorly.

        [OpenCV optical flow tutorial](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html)
        explains the detector and tracking APIs. Implementation: `src/tracking.py`.
        Continue with **05_final_demo.ipynb**.
        ''')])

    write("05_final_demo.ipynb", [
        markdown('''
        # VisionTrack · 05 / Complete project demonstration
        **Video → grayscale → custom Gaussian smoothing → custom Sobel edges →
        Shi–Tomasi corners → pyramidal Lucas–Kanade → annotated trajectories.**

        This notebook runs the complete pipeline, exports the results, and shows
        actual evaluation measurements. The included 150-frame sample is an
        excerpt of the existing local `traffic-short.mp4`, resized to 640 × 360.
        The camera projection and image pyramid demonstrations are in notebooks
        01 and 03. No model weights, training, API key, or download are required.
        ''') , code(BOOTSTRAP),
        markdown('''
        ## Choose the input and run
        Change `VIDEO_PATH` to use another video. Set `MAX_FRAMES = None` to
        process the whole file. Each run replaces generated outputs in `OUTPUT_DIR`.
        Runtime measurements depend on hardware and competing processes.
        '''),
        code('''
        from src.pipeline import run_pipeline
        from src.tracking import TrackingConfig
        from src.evaluation import markdown_results
        VIDEO_PATH = SAMPLE
        MAX_FRAMES = 150
        OUTPUT_DIR = ROOT / "outputs"
        config = TrackingConfig()
        summary = run_pipeline(VIDEO_PATH, OUTPUT_DIR, max_frames=MAX_FRAMES, width=640, config=config)
        print(f"Processed {summary['frames_processed']} frames at {summary['frame_size']}")
        print(f"Results saved in {OUTPUT_DIR}")
        '''),
        markdown('''
        ## Processing stages
        Gradient hue describes edge direction. Colored paths follow individual
        feature IDs. Trails retain the latest 30 accepted positions for active
        tracks. The last frame shows accumulated trajectories.
        '''),
        code('''
        display(Image(filename=str(OUTPUT_DIR / "comparisons" / "pipeline_overview.png")))
        '''),
        markdown('''
        ## Motion preview and exported video
        The GIF is a browser-compatible preview: every third frame, at a smaller
        size, for up to 180 source frames. The MP4 contains every processed frame
        at the original frame rate, without audio. Its MPEG-4 Part 2 (`mp4v`)
        codec may require a desktop player such as VLC or QuickTime.
        '''),
        code('''
        display(Image(filename=str(OUTPUT_DIR / "tracking_preview.gif")))
        display(FileLink(os.path.relpath(OUTPUT_DIR / "tracked_video.mp4"), result_html_prefix="Full annotated video: "))
        '''),
        markdown('''
        ## Numerical evaluation
        References use float64, matching kernels, and reflected boundaries.
        `filter2D` receives the flipped asymmetric mask because it correlates.
        Sobel signs match the right/down image axes. `pyrDown` uses its fixed
        binomial mask. Errors below the stated tolerance are numerical agreement
        with OpenCV; they do not establish that tracking is semantically correct.
        '''),
        code('''
        display(Markdown(markdown_results(summary["numerical_comparisons"])))
        assert all(row["passed"] for row in summary["numerical_comparisons"])
        '''),
        markdown('''
        ## Motion and runtime evaluation
        Processing time includes custom Gaussian smoothing, Sobel maps, feature
        detection/tracking, and drawing. It excludes video decoding/resizing,
        encoding and final artifact exports. Wall-loop FPS includes loop I/O.
        Weighted retention counts accepted transitions across all attempted
        transitions; newly detected points do not inflate its numerator.
        '''),
        code('''
        retention = summary["weighted_retention"]
        retention_text = f"{retention:.2%}" if retention is not None else "N/A"
        report = f"""| Measurement | Result |
        |---|---:|
        | Frames processed | {summary['frames_processed']} |
        | Mean processing time | {summary['mean_processing_ms']:.2f} ms/frame |
        | 95th percentile processing time | {summary['p95_processing_ms']:.2f} ms/frame |
        | Processing throughput | {summary['processing_fps']:.2f} frames/s |
        | Wall-loop throughput | {summary['wall_fps']:.2f} frames/s |
        | Mean active features | {summary['mean_active_features']:.1f} |
        | Total feature IDs created | {summary['total_feature_ids']} |
        | Accepted / attempted transitions | {summary['accepted_track_transitions']} / {summary['attempted_track_transitions']} |
        | Weighted retention | {retention_text} |
        """
        display(Markdown(report))
        display(Image(filename=str(OUTPUT_DIR / "comparisons" / "tracking_metrics.png")))
        '''),
        markdown('''
        ## Results and discussion
        The custom stages are validated against OpenCV under matched conventions.
        Feature counts change as corners are lost or replenished. A high
        retention fraction indicates temporal consistency, but may mostly reflect
        static background corners. Without labeled correspondences we cannot
        report ground-truth tracking accuracy. Runtime is measured on this
        machine, rather than claimed as a general real-time guarantee.

        **Next experiments:** increase smoothing and inspect corner counts;
        vary the LK window and pyramid depth on fast motion; compare the same
        frame range with redetection intervals of 5 and 20; test low light and
        occlusion. For vehicle-specific evaluation, add labeled objects and
        instance tracking as a separate extension.

        `outputs/evaluation.json` records settings, library versions, numerical
        errors, and timing. `outputs/tracking_metrics.csv` contains one row per
        processed frame. All six algorithm demonstrations and the proposed MVP
        are implemented. See the README and report for setup and evaluation details.
        '''),
        code('''
        import json
        print("Configuration used:")
        print(json.dumps(summary["config"], indent=2))
        for artifact in ["evaluation.json", "tracking_metrics.csv"]:
            display(FileLink(os.path.relpath(OUTPUT_DIR / artifact)))
        ''')])


if __name__ == "__main__":
    main()
