"""Numerical comparisons with explicitly matching OpenCV conventions."""

import cv2
import numpy as np
from .filters import convolve2d, gaussian_blur, image_array
from .gradients import sobel_gradients
from .pyramids import gaussian_pyramid


def evaluate_algorithms(image):
    image = image_array(image)
    border = cv2.BORDER_REFLECT_101
    results = []

    def record(component, actual, reference):
        delta = np.abs(actual - reference)
        results.append({"component": component, "mae": float(delta.mean()),
                        "max_error": float(delta.max()),
                        "passed": bool(np.allclose(actual, reference, atol=1e-9, rtol=1e-12))})

    # Asymmetric mask catches accidental correlation. filter2D correlates,
    # so flip its kernel to compare with our true convolution.
    kernel = np.array([[1., 2., 0.], [-2., 0., 3.], [4., -1., 1.]]) / 8.
    record("Convolution", convolve2d(image, kernel),
           cv2.filter2D(image, cv2.CV_64F, kernel[::-1, ::-1], borderType=border))
    record("Gaussian blur", gaussian_blur(image, 5, 1.2),
           cv2.GaussianBlur(image, (5, 5), sigmaX=1.2, sigmaY=1.2, borderType=border))
    gx, gy = sobel_gradients(image)
    record("Sobel X", gx, cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3, borderType=border))
    record("Sobel Y", gy, cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3, borderType=border))
    pyramid = gaussian_pyramid(image, 4)
    reference = image
    for level, actual in enumerate(pyramid[1:], 1):
        reference = cv2.pyrDown(reference, borderType=border)
        record(f"Pyramid level {level}", actual, reference)
    return results


def markdown_results(results):
    rows = ["| Component | MAE | Max error | Passed |", "|---|---:|---:|:---:|"]
    rows += [f"| {r['component']} | {r['mae']:.3e} | {r['max_error']:.3e} | {'Yes' if r['passed'] else 'No'} |"
             for r in results]
    return "\n".join(rows)
