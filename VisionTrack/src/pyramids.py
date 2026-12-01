"""A basic Gaussian pyramid with the same binomial mask as cv2.pyrDown."""

import numpy as np
from .filters import convolve2d, image_array

BINOMIAL = np.array([[1., 4., 6., 4., 1.]]) / 16.0


def gaussian_pyramid(image, levels=4):
    """Include the original as level 0; blur then sample [::2, ::2].

    The 5-tap binomial kernel approximates a Gaussian, and matches pyrDown's
    fixed weights. Odd dimensions round up. Stops at a single pixel.
    """
    if not isinstance(levels, (int, np.integer)) or levels < 1:
        raise ValueError("levels must be a positive integer")
    pyramid = [image_array(image).copy()]
    for _ in range(1, levels):
        if pyramid[-1].shape == (1, 1):
            break
        smooth = convolve2d(convolve2d(pyramid[-1], BINOMIAL), BINOMIAL.T)
        pyramid.append(smooth[::2, ::2])
    return pyramid
