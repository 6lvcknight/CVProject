"""Numerical, geometric, tracking, and end-to-end regression checks."""

import json
from pathlib import Path
import tempfile
import unittest
import cv2
import numpy as np
from src.camera import camera_matrix, project_points, rotation_y
from src.evaluation import evaluate_algorithms
from src.filters import convolve2d, gaussian_blur, gaussian_kernel
from src.gradients import magnitude_direction, orientation_rgb, sobel_gradients
from src.pipeline import run_pipeline
from src.pyramids import gaussian_pyramid
from src.tracking import FeatureTracker, TrackingConfig
from src.video import open_writer, prepare_sample, read_frame


class AlgorithmTests(unittest.TestCase):
    def test_opencv_comparisons_on_odd_even_and_singleton_images(self):
        rng = np.random.default_rng(7)
        for shape in [(33, 47), (32, 48), (1, 7), (7, 1), (1, 1)]:
            with self.subTest(shape=shape):
                self.assertTrue(all(r["passed"] for r in evaluate_algorithms(rng.uniform(0, 255, shape))))

    def test_convolution_flips_asymmetric_kernel(self):
        image = np.zeros((5, 5))
        image[2, 2] = 1
        kernel = np.arange(9).reshape(3, 3)
        result = convolve2d(image, kernel, border="constant")
        np.testing.assert_array_equal(result[1:4, 1:4], kernel)

    def test_gaussian_properties_and_separable_agreement(self):
        k = gaussian_kernel(7, 1.4)
        self.assertAlmostEqual(k.sum(), 1)
        np.testing.assert_allclose(k, k[::-1, ::-1])
        image = np.random.default_rng(2).normal(size=(27, 31))
        np.testing.assert_allclose(gaussian_blur(image, 7, 1.4),
                                   gaussian_blur(image, 7, 1.4, separable=False), atol=1e-12)
        np.testing.assert_allclose(gaussian_blur(np.full((9, 9), 73.)), 73.)

    def test_sobel_sign_on_horizontal_ramp(self):
        ramp = np.tile(np.arange(11), (9, 1))
        gx, gy = sobel_gradients(ramp)
        np.testing.assert_array_equal(gx[:, 1:-1], 8)
        np.testing.assert_array_equal(gy, 0)
        magnitude, direction = magnitude_direction(gx, gy)
        np.testing.assert_array_equal(direction[:, 1:-1], 0)
        self.assertTrue(np.isfinite(orientation_rgb(magnitude * 0, direction)).all())

    def test_pyramid_shapes_and_termination(self):
        levels = gaussian_pyramid(np.ones((9, 13)), 20)
        self.assertEqual([p.shape for p in levels], [(9, 13), (5, 7), (3, 4), (2, 2), (1, 1)])
        for image in levels:
            np.testing.assert_allclose(image, 1)

    def test_input_validation(self):
        for invalid in [np.array([]), np.zeros((2, 2, 3)), np.array([[np.nan]])]:
            with self.assertRaises(ValueError):
                convolve2d(invalid, np.ones((3, 3)))
        for size, sigma in [(4, 1), (0, 1), (3, 0), (3, np.nan)]:
            with self.assertRaises(ValueError):
                gaussian_kernel(size, sigma)
        with self.assertRaises(ValueError):
            convolve2d(np.zeros((3, 3)), np.ones((2, 2)))


class CameraTests(unittest.TestCase):
    def test_projection_against_opencv_with_extrinsics(self):
        points = np.random.default_rng(3).normal(size=(20, 3))
        k, r, t = camera_matrix(480, 520, 320, 180), rotation_y(23), np.array([.2, -.3, 8])
        actual, visible = project_points(points, k, r, t)
        rotation_vector, _ = cv2.Rodrigues(r)
        expected, _ = cv2.projectPoints(points, rotation_vector, t, k, None)
        self.assertTrue(visible.all())
        np.testing.assert_allclose(actual, expected.reshape(-1, 2), atol=1e-10)

    def test_depth_and_focal_length(self):
        points = np.array([[1., 0., 2.], [1., 0., 4.], [0., 0., 0.], [0., 0., -1.]])
        pixels, visible = project_points(points, camera_matrix(100, cx=0, cy=0))
        np.testing.assert_array_equal(visible, [True, True, False, False])
        np.testing.assert_allclose(pixels[:2, 0], [50, 25])
        self.assertTrue(np.isnan(pixels[2:]).all())
        with self.assertRaises(ValueError):
            project_points(points, camera_matrix(), rotation=np.ones((3, 3)))


class TrackingTests(unittest.TestCase):
    def test_known_translation_and_stable_ids(self):
        texture = np.random.default_rng(42).integers(0, 256, (180, 240), dtype=np.uint8)
        first = cv2.GaussianBlur(texture, (5, 5), 1)
        transform = np.float32([[1, 0, 3], [0, 1, 2]])
        second = cv2.warpAffine(first, transform, (240, 180), borderMode=cv2.BORDER_REFLECT_101)
        tracker = FeatureTracker(TrackingConfig(redetect_interval=100))
        tracker.update(first)
        previous = {i: t[-1].copy() for i, t in tracker.tracks.items()}
        metrics = tracker.update(second)
        deltas = [t[-1] - previous[i] for i, t in tracker.tracks.items()
                  if 20 < previous[i][0] < 220 and 20 < previous[i][1] < 160]
        self.assertGreater(metrics["tracked"], 30)
        np.testing.assert_allclose(np.median(deltas, axis=0), [3, 2], atol=.1)
        self.assertEqual(metrics["new_features"], 0)
        self.assertEqual(metrics["lost"] + metrics["tracked"], metrics["attempted"])

    def test_blank_frames_and_redetection(self):
        tracker = FeatureTracker()
        blank = np.zeros((80, 120), np.uint8)
        for _ in range(3):
            metrics = tracker.update(blank)
            self.assertEqual(metrics["active"], 0)
            self.assertIsNone(metrics["retention"])
        texture = np.random.default_rng(6).integers(0, 256, blank.shape, dtype=np.uint8)
        self.assertGreater(tracker.update(texture)["new_features"], 0)
        self.assertEqual(tracker.draw(cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)).shape, (80, 120, 3))

    def test_reject_invalid_parameters_and_changed_frame_size(self):
        for kwargs in [{"trail_length": 0}, {"window_size": 4}, {"quality_level": 0},
                       {"forward_backward_threshold": float('nan')}]:
            with self.assertRaises(ValueError):
                TrackingConfig(**kwargs)
        tracker = FeatureTracker()
        tracker.update(np.zeros((80, 100), np.uint8))
        with self.assertRaises(ValueError):
            tracker.update(np.zeros((40, 50), np.uint8))


class PipelineTests(unittest.TestCase):
    def test_exported_video_metrics_and_blank_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "blank.mp4"
            writer = open_writer(source, 12, (96, 64))
            for _ in range(5):
                writer.write(np.full((64, 96, 3), 90, np.uint8))
            writer.release()
            output = directory / "out"
            summary = run_pipeline(source, output, max_frames=4)
            self.assertEqual(summary["frames_processed"], 4)
            self.assertIsNone(summary["weighted_retention"])
            self.assertEqual(summary["total_feature_ids"], 0)
            self.assertTrue(all(r["passed"] for r in summary["numerical_comparisons"]))
            self.assertEqual(json.loads((output / "evaluation.json").read_text())["frames_processed"], 4)
            capture = cv2.VideoCapture(str(output / "tracked_video.mp4"))
            decoded = 0
            while capture.read()[0]:
                decoded += 1
            capture.release()
            self.assertEqual(decoded, 4)
            self.assertEqual(len((output / "tracking_metrics.csv").read_text().splitlines()), 5)
            for name in ["tracking_preview.gif", "comparisons/pipeline_overview.png", "edge_maps/sobel_magnitude.png"]:
                self.assertTrue((output / name).stat().st_size > 0)
            self.assertEqual(read_frame(source).shape, (64, 96, 3))
            sample = directory / "sample.mp4"
            self.assertEqual(prepare_sample(source, sample, frames=3)["frames"], 3)

    def test_missing_video_and_invalid_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                run_pipeline(Path(directory) / "missing.mp4", Path(directory) / "out")
            with self.assertRaises(ValueError):
                run_pipeline(max_frames=0)


if __name__ == "__main__":
    unittest.main()
