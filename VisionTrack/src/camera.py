"""Pinhole camera projection in pixel coordinates, implemented with NumPy."""

import numpy as np


def camera_matrix(fx=500., fy=None, cx=320., cy=240.):
    fy = fx if fy is None else fy
    if not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0 or fy <= 0:
        raise ValueError("Focal lengths must be positive; intrinsics must be finite")
    return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])


def rotation_y(angle_degrees):
    if not np.isfinite(angle_degrees):
        raise ValueError("Angle must be finite")
    a = np.deg2rad(angle_degrees)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def project_points(points, intrinsics, rotation=None, translation=None, near=1e-6):
    """World -> camera = R @ point + t; pixels = K @ camera / depth.

    Returns (pixels Nx2, visible N). Points at/behind the near plane receive
    NaNs, not mirrored projections. Visibility here means positive depth,
    not occlusion testing or clipping to image bounds. Lens distortion omitted.
    """
    points = np.asarray(points, dtype=float)
    k = np.asarray(intrinsics, dtype=float)
    r = np.eye(3) if rotation is None else np.asarray(rotation, dtype=float)
    t = np.zeros(3) if translation is None else np.asarray(translation, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError("points must be finite Nx3 coordinates")
    if k.shape != (3, 3) or r.shape != (3, 3) or t.shape != (3,):
        raise ValueError("K and R must be 3x3 and translation must have shape (3,)")
    if not all(np.isfinite(a).all() for a in (k, r, t)) or not np.isfinite(near) or near <= 0:
        raise ValueError("Camera values must be finite and near must be positive")
    if (k[0, 0] <= 0 or k[1, 1] <= 0
            or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError("K must have positive focal lengths and bottom row [0,0,1]")
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-7) or not np.isclose(np.linalg.det(r), 1):
        raise ValueError("R must be a proper rotation matrix")
    camera = points @ r.T + t
    visible = camera[:, 2] > near
    homogeneous = camera @ k.T
    pixels = np.full((len(points), 2), np.nan)
    pixels[visible] = homogeneous[visible, :2] / homogeneous[visible, 2, None]
    return pixels, visible


def wireframe_cube():
    vertices = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                         [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=float)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6),
             (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    return vertices, edges
