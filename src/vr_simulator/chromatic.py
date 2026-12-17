"""
Chromatic Aberration Pre-Correction Engine.
Applies wavelength-dependent radial scaling to Red, Green, and Blue channels
to cancel out optical lens dispersion and eliminate peripheral color fringing.
"""

from typing import Tuple
import numpy as np
import cv2

from .distortion import BrownConradyDistortion


class ChromaticAberrationCorrection:
    """
    Multi-channel radial distortion model:
    Red, Green, and Blue color planes are warped independently with differing
    polynomial coefficients.
    """

    def __init__(
        self,
        k_red: Tuple[float, float] = (0.20, 0.21),
        k_green: Tuple[float, float] = (0.22, 0.24),
        k_blue: Tuple[float, float] = (0.25, 0.27),
        scale: float = 0.85
    ):
        self.dist_red = BrownConradyDistortion(k1=k_red[0], k2=k_red[1], scale=scale)
        self.dist_green = BrownConradyDistortion(k1=k_green[0], k2=k_green[1], scale=scale)
        self.dist_blue = BrownConradyDistortion(k1=k_blue[0], k2=k_blue[1], scale=scale)

    def warp_image(
        self,
        image: np.ndarray,
        center_x: float = 0.5,
        center_y: float = 0.5
    ) -> np.ndarray:
        """
        Splits image into B, G, R planes, applies separate distortion to each,
        and reconstructs the composite image.
        """
        if len(image.shape) == 2:
            # Grayscale fallback
            return self.dist_green.warp_image(image, center_x, center_y)

        b_chan, g_chan, r_chan = cv2.split(image)

        b_warped = self.dist_blue.warp_image(b_chan, center_x, center_y)
        g_warped = self.dist_green.warp_image(g_chan, center_x, center_y)
        r_warped = self.dist_red.warp_image(r_chan, center_x, center_y)

        return cv2.merge([b_warped, g_warped, r_warped])

