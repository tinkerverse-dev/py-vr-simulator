"""
Virtual Reality Stereoscopic Side-by-Side (SBS) Compositor.
Merges binocular eye frames, applies lens distortion correction, and renders output.
"""

import os
from typing import Optional, Tuple
import numpy as np
import cv2

from .stereoscopic import StereoRig
from .chromatic import ChromaticAberrationCorrection
from .distortion import BrownConradyDistortion


class VrCompositor:
    """
    Manages final VR display frame assembly for dual-viewport HMD screens.
    """

    def __init__(
        self,
        rig: Optional[StereoRig] = None,
        enable_chromatic_correction: bool = True
    ):
        self.rig = rig or StereoRig()
        self.enable_chromatic_correction = enable_chromatic_correction
        if enable_chromatic_correction:
            self.warper = ChromaticAberrationCorrection()
        else:
            self.warper = BrownConradyDistortion()

    def compose_sbs(
        self,
        left_eye_frame: np.ndarray,
        right_eye_frame: np.ndarray,
        apply_lens_distortion: bool = True,
        divider_thickness: int = 2
    ) -> np.ndarray:
        """
        Assembles left and right eye viewports into a single Side-by-Side (SBS) image.
        Output shape: (height, 2 * width, 3).
        """
        if left_eye_frame.shape != right_eye_frame.shape:
            raise ValueError(f"Frame dimension mismatch: left {left_eye_frame.shape} vs right {right_eye_frame.shape}")

        h, w = left_eye_frame.shape[:2]

        if apply_lens_distortion:
            # Shift optical center slightly inward toward the nose
            left_warped = self.warper.warp_image(left_eye_frame, center_x=0.52, center_y=0.5)
            right_warped = self.warper.warp_image(right_eye_frame, center_x=0.48, center_y=0.5)
        else:
            left_warped = left_eye_frame
            right_warped = right_eye_frame

        # Concatenate horizontally: [Left Eye | Right Eye]
        sbs = np.hstack([left_warped, right_warped])

        # Draw vertical separator divider between eyes
        if divider_thickness > 0:
            divider_x = w
            cv2.line(sbs, (divider_x, 0), (divider_x, h), (40, 40, 40), divider_thickness)

        return sbs

    def compose_anaglyph(
        self,
        left_eye_frame: np.ndarray,
        right_eye_frame: np.ndarray
    ) -> np.ndarray:
        """
        Creates Red-Cyan 3D Anaglyph stereo frame suitable for desktop display.
        Left eye provides the Red channel; Right eye provides Green and Blue channels.
        """
        if left_eye_frame.shape != right_eye_frame.shape:
            raise ValueError(f"Frame dimension mismatch: left {left_eye_frame.shape} vs right {right_eye_frame.shape}")

        if len(left_eye_frame.shape) == 2:
            left_bgr = cv2.cvtColor(left_eye_frame, cv2.COLOR_GRAY2BGR)
        else:
            left_bgr = left_eye_frame

        if len(right_eye_frame.shape) == 2:
            right_bgr = cv2.cvtColor(right_eye_frame, cv2.COLOR_GRAY2BGR)
        else:
            right_bgr = right_eye_frame

        # In OpenCV BGR format: index 0 is Blue, 1 is Green, 2 is Red
        r_chan = left_bgr[:, :, 2]
        g_chan = right_bgr[:, :, 1]
        b_chan = right_bgr[:, :, 0]

        return cv2.merge([b_chan, g_chan, r_chan])

    def save_frame(self, sbs_image: np.ndarray, output_path: str) -> None:
        """
        Writes composite VR frame to disk.
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        cv2.imwrite(output_path, sbs_image)

