"""Shi–Tomasi corners and pyramidal Lucas–Kanade sparse feature tracking."""

from collections import deque
from dataclasses import asdict, dataclass
import cv2
import numpy as np
from .filters import gaussian_blur
from .pyramids import gaussian_pyramid
from .gradients import sobel_gradients


@dataclass(frozen=True)
class TrackingConfig:
    max_corners: int = 200
    quality_level: float = 0.01
    min_distance: int = 10
    block_size: int = 7
    gaussian_size: int = 5
    gaussian_sigma: float = 1.2
    window_size: int = 21
    pyramid_levels: int = 3  # OpenCV maxLevel: levels 0 through 3
    forward_backward_threshold: float = 1.0
    redetect_interval: int = 10
    trail_length: int = 30

    def __post_init__(self):
        for name in ("max_corners", "min_distance", "redetect_interval", "trail_length"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("block_size", "gaussian_size", "window_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 3 or value % 2 == 0:
                raise ValueError(f"{name} must be an odd integer >= 3")
        if not isinstance(self.pyramid_levels, int) or self.pyramid_levels < 0:
            raise ValueError("pyramid_levels must be a nonnegative integer")
        if not 0 < self.quality_level <= 1:
            raise ValueError("quality_level must be in (0, 1]")
        for name in ("gaussian_sigma", "forward_backward_threshold"):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")

    def as_dict(self):
        return asdict(self)


def preprocess(frame, config=None):
    config = config or TrackingConfig()
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a uint8 BGR frame")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Preserve float64 in the teaching stages; LK requires 8-bit input.
    smooth = gaussian_blur(gray, config.gaussian_size, config.gaussian_sigma)
    return np.clip(np.rint(smooth), 0, 255).astype(np.uint8)


def _sample_window(image, center, offsets_x, offsets_y):
    x = center[0] + offsets_x
    y = center[1] + offsets_y
    height, width = image.shape
    if (np.any(x < 0) or np.any(x > width - 1)
            or np.any(y < 0) or np.any(y > height - 1)):
        return None

    x0 = np.floor(x).astype(np.intp)
    y0 = np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, width - 1)
    y1 = np.minimum(y0 + 1, height - 1)
    wx = x - x0
    wy = y - y0
    return ((1 - wx) * (1 - wy) * image[y0, x0]
            + wx * (1 - wy) * image[y0, x1]
            + (1 - wx) * wy * image[y1, x0]
            + wx * wy * image[y1, x1])


def track_features_lk(previous_gray, current_gray, previous_points,
                      window_size=21, pyramid_levels=3,
                      max_iterations=30, epsilon=0.01):
    # Normalize the Shi-Tomasi points to an (N, 2) array.
    previous_points = np.asarray(previous_points, dtype=np.float32).reshape(-1, 2)
    if previous_points.shape[0] == 0:
        return np.empty((0, 1, 2), dtype=np.float32), np.empty((0,), dtype=np.uint8)
    
    # Build matching image pyramids.
    previous_pyramid = gaussian_pyramid(previous_gray, levels=pyramid_levels+1)
    current_pyramid = gaussian_pyramid(current_gray, levels=pyramid_levels+1)
    
    # Precompute template gradients for the normal equations.
    previous_gradients = [
        sobel_gradients(level_image)
        for level_image in previous_pyramid
    ]

    # Validate the iterative-refinement controls.
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")

    # Prepare the window offsets and output arrays.
    radius = window_size // 2
    axis = np.arange(-radius, radius + 1, dtype=np.float64)
    offsets_x, offsets_y = np.meshgrid(axis, axis)

    current_points = previous_points.reshape(-1, 1, 2).copy()
    statuses = np.zeros(len(previous_points), dtype=np.uint8)
    coarsest_level = len(previous_pyramid) - 1

    # Track each feature from the coarsest available level to level 0.
    for i, point in enumerate(previous_points):
        flow = np.zeros(2, dtype=np.float64)
        valid = True
        finest_level_succeeded = False

        # Scale the flow as each estimate moves to a finer level.
        for level in range(coarsest_level, -1, -1):
            if level < coarsest_level:
                flow *= 2.0

            point_at_level = point / (2.0 ** level)
            x, y = np.rint(point_at_level).astype(int)
            y0, y1 = y - radius, y + radius + 1
            x0, x1 = x - radius, x + radius + 1
            height, width = previous_pyramid[level].shape

            if (x0 < 0 or y0 < 0 or x1 > width or y1 > height):
                if level == 0:
                    valid = False
                    break
                continue

            # Form the local structure tensor from the template gradients.
            previous_window = previous_pyramid[level][y0:y1, x0:x1]
            ix, iy = previous_gradients[level]
            ix_window = ix[y0:y1, x0:x1]
            iy_window = iy[y0:y1, x0:x1]
            matrix = np.array([
                [np.sum(ix_window * ix_window), np.sum(ix_window * iy_window)],
                [np.sum(ix_window * iy_window), np.sum(iy_window * iy_window)],
            ])
            eigenvalues = np.linalg.eigvalsh(matrix)
            if eigenvalues[0] <= max(1e-6, eigenvalues[1] * 1e-6):
                if level == 0:
                    valid = False
                    break
                continue

            # Update flow until convergence, failure, or the iteration limit.
            level_valid = True
            for _ in range(max_iterations):
                current_window = _sample_window(
                    current_pyramid[level], np.array([x, y]) + flow,
                    offsets_x, offsets_y)
                if current_window is None:
                    valid = False
                    level_valid = False
                    break

                temporal_difference = current_window - previous_window
                vector = np.array([
                    np.sum(ix_window * temporal_difference),
                    np.sum(iy_window * temporal_difference),
                ])
                delta = -np.linalg.solve(matrix, vector)
                if not np.isfinite(delta).all():
                    valid = False
                    level_valid = False
                    break
                flow += delta
                if np.linalg.norm(delta) <= epsilon:
                    break

            if not valid:
                break
            if level == 0:
                finest_level_succeeded = level_valid

        # Keep the estimate only if level 0 produced a valid in-frame point.
        final_point = point + flow
        if (valid and finest_level_succeeded
                and 0 <= final_point[0] < previous_gray.shape[1]
                and 0 <= final_point[1] < previous_gray.shape[0]):
            current_points[i, 0] = final_point
            statuses[i] = 1

    return current_points, statuses

class FeatureTracker:
    """Tracks keep stable IDs until rejected; new corners get fresh IDs.

    A forward/backward LK consistency test rejects unreliable matches. New
    corners are periodically detected away from active points. Trails only
    display active tracks and are bounded in memory.
    """

    def __init__(self, config=None):
        self.config = config or TrackingConfig()
        self.previous = None
        self.tracks = {}
        self.next_id = 0
        self.frame_index = 0

    def _detect(self, gray):
        c = self.config
        available = c.max_corners - len(self.tracks)
        if available <= 0:
            return 0
        mask = np.full(gray.shape, 255, dtype=np.uint8)
        for trail in self.tracks.values():
            cv2.circle(mask, tuple(np.rint(trail[-1]).astype(int)), c.min_distance, 0, -1)
        points = cv2.goodFeaturesToTrack(gray, mask=mask, maxCorners=available,
                                        qualityLevel=c.quality_level,
                                        minDistance=c.min_distance, blockSize=c.block_size)
        if points is None:
            return 0
        for point in points.reshape(-1, 2):
            self.tracks[self.next_id] = deque([point.copy()], maxlen=c.trail_length)
            self.next_id += 1
        return len(points)

    def update(self, gray):
        if gray.ndim != 2 or gray.dtype != np.uint8 or 0 in gray.shape:
            raise ValueError("Tracker requires a nonempty uint8 grayscale image")
        if self.previous is not None and gray.shape != self.previous.shape:
            raise ValueError("Consecutive frames must have the same dimensions")
        c = self.config
        attempted = len(self.tracks)
        surviving = 0
        displacements = []
        fb_errors = []
        if self.previous is not None and self.tracks:
            ids = list(self.tracks)
            old = np.float32([self.tracks[i][-1] for i in ids]).reshape(-1, 1, 2)
            new, forward_status = track_features_lk(self.previous, gray, old, window_size=c.window_size, pyramid_levels=c.pyramid_levels)
            keep = np.zeros(len(ids), dtype=bool)
            fb = np.full(len(ids), np.inf)
            if new is not None and forward_status is not None:
                # Only feed valid forward results back into LK;
                valid = ((forward_status.ravel() == 1)
                         & np.isfinite(new.reshape(-1, 2)).all(axis=1))
                indices = np.flatnonzero(valid)
                if len(indices):
                    back, backward_status = track_features_lk(
                        gray, self.previous, new[indices], window_size=c.window_size, pyramid_levels=c.pyramid_levels)
                    if back is not None and backward_status is not None:
                        fb[indices] = np.linalg.norm((back - old[indices]).reshape(-1, 2), axis=1)
                        xy = new[indices].reshape(-1, 2)
                        inside = ((xy[:, 0] >= 0) & (xy[:, 0] < gray.shape[1])
                                  & (xy[:, 1] >= 0) & (xy[:, 1] < gray.shape[0]))
                        keep[indices] = ((backward_status.ravel() == 1) & inside
                                         & (fb[indices] <= c.forward_backward_threshold))
                for j, track_id in enumerate(ids):
                    if keep[j]:
                        xy = new[j, 0].copy()
                        displacements.append(float(np.linalg.norm(xy - old[j, 0])))
                        fb_errors.append(float(fb[j]))
                        self.tracks[track_id].append(xy)
                        surviving += 1
                    else:
                        del self.tracks[track_id]
            else:
                self.tracks.clear()
        new_count = 0
        if self.frame_index % c.redetect_interval == 0 or not self.tracks:
            new_count = self._detect(gray)
        self.previous = gray.copy()
        metrics = {"frame": self.frame_index, "attempted": attempted,
                   "tracked": surviving, "lost": attempted - surviving,
                   "new_features": new_count, "active": len(self.tracks),
                   "retention": surviving / attempted if attempted else None,
                   "mean_displacement_px": float(np.mean(displacements)) if displacements else None,
                   "mean_fb_error_px": float(np.mean(fb_errors)) if fb_errors else None}
        self.frame_index += 1
        return metrics

    def draw(self, frame, metrics=None):
        result = frame.copy()
        for track_id, trail in self.tracks.items():
            # Bright deterministic BGR colors; no dependence on a global RNG.
            color = tuple(80 + ((track_id + 1) * m) % 176 for m in (67, 113, 151))
            pts = np.rint(np.array(trail)).astype(np.int32)
            if len(pts) > 1:
                cv2.polylines(result, [pts.reshape(-1, 1, 2)], False, color, 1, cv2.LINE_AA)
            cv2.circle(result, tuple(pts[-1]), 3, color, -1, cv2.LINE_AA)
        if metrics is not None:
            overlay = result.copy()
            cv2.rectangle(overlay, (0, 0), (result.shape[1], 48), (24, 22, 16), -1)
            cv2.addWeighted(overlay, .85, result, .15, 0, result)
            cv2.putText(result, f"VISIONTRACK  |  Frame {metrics['frame']:04d}",
                        (12, 20), cv2.FONT_HERSHEY_SIMPLEX, .48, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.putText(result, f"Active {metrics['active']}   Tracked {metrics['tracked']}   New {metrics['new_features']}",
                        (12, 39), cv2.FONT_HERSHEY_SIMPLEX, .42, (150, 230, 180), 1, cv2.LINE_AA)
        return result
