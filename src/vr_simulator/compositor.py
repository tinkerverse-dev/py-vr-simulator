"""
Virtual Reality Stereoscopic Side-by-Side (SBS) Compositor.
Merges binocular eye frames, applies lens distortion correction, and renders output.
"""

from __future__ import annotations

import os
from typing import Optional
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
        enable_chromatic_correction: bool = True,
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
        divider_thickness: int = 2,
    ) -> np.ndarray:
        """
        Assembles left and right eye viewports into a single Side-by-Side (SBS) image.
        Output shape: (height, 2 * width, C).
        """
        if left_eye_frame.size == 0 or right_eye_frame.size == 0:
            raise ValueError("Eye frames must not be empty")
        if left_eye_frame.shape != right_eye_frame.shape:
            raise ValueError(f"Frame dimension mismatch: left {left_eye_frame.shape} vs right {right_eye_frame.shape}")
        if divider_thickness < 0:
            raise ValueError("divider_thickness must be non-negative")

        h, w = left_eye_frame.shape[:2]

        if apply_lens_distortion:
            left_warped = self.warper.warp_image(left_eye_frame, center_x=0.52, center_y=0.5)
            right_warped = self.warper.warp_image(right_eye_frame, center_x=0.48, center_y=0.5)
        else:
            left_warped = left_eye_frame
            right_warped = right_eye_frame

        sbs = np.hstack([left_warped, right_warped])

        if divider_thickness > 0:
            divider_x = w
            if sbs.ndim == 2 or (sbs.ndim == 3 and sbs.shape[2] == 1):
                color = 40
            elif sbs.ndim == 3 and sbs.shape[2] == 4:
                color = (40, 40, 40, 255)
            else:
                color = (40, 40, 40)
            cv2.line(sbs, (divider_x, 0), (divider_x, h), color, divider_thickness)

        return sbs

    def compose_anaglyph(
        self,
        left_eye_frame: np.ndarray,
        right_eye_frame: np.ndarray,
    ) -> np.ndarray:
        """
        Creates Red-Cyan 3D Anaglyph stereo frame suitable for desktop display.
        Left eye provides the Red channel; Right eye provides Green and Blue channels.
        """
        if left_eye_frame.size == 0 or right_eye_frame.size == 0:
            raise ValueError("Eye frames must not be empty")
        if left_eye_frame.shape != right_eye_frame.shape:
            raise ValueError(f"Frame dimension mismatch: left {left_eye_frame.shape} vs right {right_eye_frame.shape}")

        def _to_bgr(frame: np.ndarray) -> np.ndarray:
            arr = np.asarray(frame)
            if arr.ndim == 2:
                return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            if arr.ndim == 3 and arr.shape[2] == 1:
                return cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
            if arr.ndim == 3 and arr.shape[2] == 3:
                return arr
            if arr.ndim == 3 and arr.shape[2] == 4:
                return cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
            raise ValueError(f"Unsupported frame shape for anaglyph compositing: {arr.shape}")

        left_bgr = _to_bgr(left_eye_frame)
        right_bgr = _to_bgr(right_eye_frame)

        r_chan = left_bgr[:, :, 2]
        g_chan = right_bgr[:, :, 1]
        b_chan = right_bgr[:, :, 0]

        return cv2.merge([b_chan, g_chan, r_chan])

    def save_frame(self, sbs_image: np.ndarray, output_path: str) -> None:
        """
        Writes composite VR frame to disk and raises OSError if encoding fails.
        """
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        try:
            ok = cv2.imwrite(output_path, sbs_image)
        except cv2.error as exc:
            raise OSError(f"Failed to write frame to {output_path}: {exc}") from exc
        if not ok:
            raise OSError(f"cv2.imwrite returned False for {output_path}")
