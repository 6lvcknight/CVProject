"""Sobel derivatives, magnitude, and orientation computed from scratch."""

import numpy as np
from .filters import convolve2d

# These are CONVOLUTION kernels: flipped relative to OpenCV correlation masks.
SOBEL_X = np.array([[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]])
SOBEL_Y = SOBEL_X.T


def sobel_gradients(image):
    """Return gx, gy; x is rightward and y is downward in image coordinates."""
    return convolve2d(image, SOBEL_X), convolve2d(image, SOBEL_Y)


def magnitude_direction(gx, gy):
    gx, gy = np.asarray(gx, dtype=float), np.asarray(gy, dtype=float)
    if gx.shape != gy.shape:
        raise ValueError("Gradient arrays must have matching shapes")
    return np.hypot(gx, gy), np.arctan2(gy, gx)


def edge_maps(image):
    gx, gy = sobel_gradients(image)
    magnitude, direction = magnitude_direction(gx, gy)
    return {"gx": gx, "gy": gy, "magnitude": magnitude, "direction": direction}


def orientation_rgb(magnitude, direction):
    """Hue = signed angle; brightness = edge strength. Flat pixels are black."""
    from matplotlib.colors import hsv_to_rgb
    magnitude = np.asarray(magnitude, dtype=float)
    direction = np.asarray(direction, dtype=float)
    if magnitude.shape != direction.shape:
        raise ValueError("Magnitude and direction must have matching shapes")
    peak = float(magnitude.max(initial=0))
    value = magnitude / peak if peak > 0 else np.zeros_like(magnitude)
    hsv = np.stack(((direction + np.pi) / (2 * np.pi),
                    np.ones_like(value), value), axis=-1)
    return hsv_to_rgb(hsv)
