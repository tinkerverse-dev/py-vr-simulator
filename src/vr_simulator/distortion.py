"""
Brown-Conrady Polynomial Barrel Distortion Model.
Compensates for pincushion optical distortion introduced by VR Fresnel lenses.
"""

from typing import Tuple
import numpy as np
import cv2


class BrownConradyDistortion:
    """
    Polynomial radial optical distortion engine.
    Models lens warping equation: r_distorted = r * (1 + k1 * r^2 + k2 * r^4).
    """

    def __init__(self, k1: float = 0.22, k2: float = 0.24, scale: float = 0.85):
        self.k1 = k1
        self.k2 = k2
        self.scale = scale

    def distort_point(self, x_norm: float, y_norm: float) -> Tuple[float, float]:
        """
        Maps normalized coordinates [-1, 1] through the barrel distortion polynomial.
        """
        r2 = x_norm * x_norm + y_norm * y_norm
        factor = 1.0 + self.k1 * r2 + self.k2 * (r2 * r2)
        return float(x_norm * factor), float(y_norm * factor)

    def create_remap_tables(
        self,
        width: int,
        height: int,
        center_x: float = 0.5,
        center_y: float = 0.5
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates dense 2D lookup tables (map_x, map_y) for cv2.remap warping.
        """
        grid_y, grid_x = np.indices((height, width), dtype=np.float32)

        # Normalize coordinates to [-1, 1] relative to lens optical center
        norm_x = (grid_x / float(width) - center_x) * 2.0 / self.scale
        norm_y = (grid_y / float(height) - center_y) * 2.0 / self.scale

        r2 = norm_x * norm_x + norm_y * norm_y
        distortion_factor = 1.0 + self.k1 * r2 + self.k2 * (r2 * r2)

        distorted_x = norm_x * distortion_factor
        distorted_y = norm_y * distortion_factor

        # Denormalize back to pixel coordinates
        map_x = ((distorted_x * self.scale / 2.0) + center_x) * float(width)
        map_y = ((distorted_y * self.scale / 2.0) + center_y) * float(height)

        return map_x.astype(np.float32), map_y.astype(np.float32)

    def warp_image(
        self,
        image: np.ndarray,
        center_x: float = 0.5,
        center_y: float = 0.5
    ) -> np.ndarray:
        """
        Warps input image with radial barrel distortion.
        """
        h, w = image.shape[:2]
        map_x, map_y = self.create_remap_tables(w, h, center_x, center_y)
        warped = cv2.remap(
            image,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )
        return warped

    @staticmethod
    def apply_lens_vignette(
        image: np.ndarray,
        center_x: float = 0.5,
        center_y: float = 0.5,
        radius_ratio: float = 0.95,
        softness: float = 0.15
    ) -> np.ndarray:
        """
        Applies circular lens aperture vignette to simulate VR Fresnel lens boundary.
        Pixels outside radius_ratio are darkened with a smooth falloff.
        """
        h, w = image.shape[:2]
        grid_y, grid_x = np.indices((h, w), dtype=np.float32)

        norm_x = (grid_x / float(w) - center_x) * 2.0
        norm_y = (grid_y / float(h) - center_y) * 2.0
        r = np.sqrt(norm_x * norm_x + norm_y * norm_y)

        r_inner = radius_ratio - softness
        r_outer = radius_ratio

        mask = np.clip((r_outer - r) / max(1e-5, (r_outer - r_inner)), 0.0, 1.0)

        if len(image.shape) == 3:
            mask = mask[:, :, np.newaxis]

        return (image.astype(np.float32) * mask).astype(np.uint8)

