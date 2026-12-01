"""Filtering implemented with NumPy; no OpenCV filtering in this module."""

import numpy as np


def image_array(image):
    """Validate a nonempty finite grayscale image and use float64 arithmetic."""
    image = np.asarray(image, dtype=np.float64)
    if image.ndim != 2 or 0 in image.shape or not np.isfinite(image).all():
        raise ValueError("Expected a nonempty, finite 2D grayscale image")
    return image


def convolve2d(image, kernel, border="reflect"):
    """Same-sized TRUE convolution with an odd rectangular kernel.

    Flips the kernel in both axes. NumPy 'reflect' matches OpenCV's
    BORDER_REFLECT_101. 'constant' supplies zeros; 'edge' repeats edge pixels.
    The loops run over kernel entries; each addition handles the whole image.
    """
    image = image_array(image)
    kernel = np.asarray(kernel, dtype=np.float64)
    if (kernel.ndim != 2 or any(n < 1 or n % 2 == 0 for n in kernel.shape)
            or not np.isfinite(kernel).all()):
        raise ValueError("Kernel must be finite, 2D, and odd-sized in both axes")
    if border not in ("reflect", "constant", "edge"):
        raise ValueError("border must be 'reflect', 'constant', or 'edge'")
    kh, kw = kernel.shape
    padded = np.pad(image, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode=border)
    flipped = kernel[::-1, ::-1]
    result = np.zeros_like(image)
    h, w = image.shape
    for y in range(kh):
        for x in range(kw):
            if flipped[y, x] != 0:
                result += flipped[y, x] * padded[y:y + h, x:x + w]
    return result


def gaussian_kernel(size=5, sigma=1.2):
    """Sample exp(-(x²+y²)/(2σ²)) and normalize discrete weights to sum to 1."""
    if not isinstance(size, (int, np.integer)) or size < 1 or size % 2 == 0:
        raise ValueError("size must be a positive odd integer")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive and finite")
    coords = np.arange(size, dtype=np.float64) - size // 2
    weights = np.exp(-0.5 * (coords / sigma) ** 2)
    # Scaling first avoids underflow for extremely small positive sigma.
    weights /= weights.sum()
    return np.outer(weights, weights)


def gaussian_blur(image, size=5, sigma=1.2, separable=True):
    """Custom Gaussian smoothing; two 1D convolutions or one full 2D pass."""
    kernel = gaussian_kernel(size, sigma)
    if not separable:
        return convolve2d(image, kernel)
    row = kernel.sum(axis=0, keepdims=True)
    return convolve2d(convolve2d(image, row), row.T)
