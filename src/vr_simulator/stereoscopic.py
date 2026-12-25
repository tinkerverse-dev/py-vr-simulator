"""
Stereoscopic Dual-Camera Rig and Asymmetric Projection Frustums.
Models human Interpupillary Distance (IPD) and binocular disparity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from .sensor_fusion import Quaternion


@dataclass
class StereoRig:
    """
    Virtual Reality Head-Mounted Display (HMD) stereoscopic camera rig.
    """
    ipd_meters: float = 0.064
    fov_degrees: float = 90.0
    eye_relief_meters: float = 0.035
    aspect_ratio: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.ipd_meters) or self.ipd_meters < 0.0:
            raise ValueError("ipd_meters must be finite and non-negative")
        if not math.isfinite(self.fov_degrees) or not (0.0 < self.fov_degrees < 180.0):
            raise ValueError("fov_degrees must be strictly between 0 and 180")
        if not math.isfinite(self.aspect_ratio) or self.aspect_ratio <= 0.0:
            raise ValueError("aspect_ratio must be finite and positive")

    def get_eye_offset(self, eye: str = "left") -> np.ndarray:
        """
        Returns 3D translation vector for specified eye in head-local coordinates.
        """
        half_ipd = self.ipd_meters / 2.0
        eye_lower = eye.lower()
        if eye_lower == "left":
            return np.array([-half_ipd, 0.0, 0.0], dtype=np.float64)
        elif eye_lower == "right":
            return np.array([half_ipd, 0.0, 0.0], dtype=np.float64)
        else:
            raise ValueError(f"Invalid eye '{eye}': expected 'left' or 'right'")

    def get_asymmetric_frustum(
        self,
        eye: str = "left",
        z_near: float = 0.05,
        z_far: float = 100.0,
    ) -> Tuple[float, float, float, float]:
        """
        Calculates asymmetric view frustum (left, right, bottom, top) at near plane.
        Accounts for nasal/temporal visual field asymmetry.
        """
        if not (math.isfinite(z_near) and math.isfinite(z_far)) or z_near <= 0.0 or z_far <= z_near:
            raise ValueError("Expected finite clipping planes with 0 < z_near < z_far")

        eye_lower = eye.lower()
        if eye_lower not in ("left", "right"):
            raise ValueError(f"Invalid eye '{eye}': expected 'left' or 'right'")

        half_fov_rad = np.deg2rad(self.fov_degrees / 2.0)
        top = z_near * np.tan(half_fov_rad)
        bottom = -top

        nasal_ratio = 0.45
        temporal_ratio = 0.55
        full_width = 2.0 * top * self.aspect_ratio

        if eye_lower == "left":
            left = -full_width * temporal_ratio
            right = full_width * nasal_ratio
        else:
            left = -full_width * nasal_ratio
            right = full_width * temporal_ratio

        return float(left), float(right), float(bottom), float(top)

    def get_projection_matrix(
        self,
        eye: str = "left",
        z_near: float = 0.05,
        z_far: float = 100.0,
    ) -> np.ndarray:
        """
        Builds standard 4x4 OpenGL-style perspective projection matrix for given eye.
        """
        left, right, bottom, top = self.get_asymmetric_frustum(eye, z_near, z_far)

        M = np.zeros((4, 4), dtype=np.float64)
        M[0, 0] = (2.0 * z_near) / (right - left)
        M[0, 2] = (right + left) / (right - left)
        M[1, 1] = (2.0 * z_near) / (top - bottom)
        M[1, 2] = (top + bottom) / (top - bottom)
        M[2, 2] = -(z_far + z_near) / (z_far - z_near)
        M[2, 3] = -(2.0 * z_far * z_near) / (z_far - z_near)
        M[3, 2] = -1.0

        return M

    def get_view_matrix(
        self,
        eye: str,
        head_orientation: Quaternion,
        head_position: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Computes 4x4 View matrix combining head 6-DOF pose with stereoscopic eye offset.
        """
        if head_position is None:
            head_position = np.zeros(3, dtype=np.float64)

        R = head_orientation.to_rotation_matrix()
        eye_offset_local = self.get_eye_offset(eye)
        eye_pos_world = head_position + R @ eye_offset_local

        V = np.eye(4, dtype=np.float64)
        V[:3, :3] = R.T
        V[:3, 3] = -R.T @ eye_pos_world

        return V
