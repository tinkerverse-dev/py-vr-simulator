"""
Asynchronous Timewarp (ATW) and Rotational Late-Latching Reprojection.
Warps already-rendered eye viewports right before display scanout using real-time
IMU orientation delta (H = K * R_delta * K^-1) to minimize motion-to-photon latency.
"""

from __future__ import annotations

import math
import numpy as np
import cv2

from .sensor_fusion import Quaternion


class AsynchronousTimewarp:
    """
    Simulates VR runtime late-latching orientation reprojection.
    """

    def __init__(self, fov_degrees: float = 90.0):
        if not math.isfinite(fov_degrees) or not (0.0 < fov_degrees < 180.0):
            raise ValueError("fov_degrees must be strictly between 0 and 180")
        self.fov_degrees = fov_degrees

    def compute_intrinsic_matrix(self, width: int, height: int) -> np.ndarray:
        """
        Builds standard pinhole calibration matrix for eye viewport.
        """
        if width <= 0 or height <= 0:
            raise ValueError("Viewport width and height must be positive")
        fov_rad = np.deg2rad(self.fov_degrees)
        fx = (width / 2.0) / np.tan(fov_rad / 2.0)
        fy = fx
        cx = width / 2.0
        cy = height / 2.0
        return np.array(
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def compute_reprojection_homography(
        self,
        predicted_orientation: Quaternion,
        measured_orientation: Quaternion,
        width: int,
        height: int,
    ) -> np.ndarray:
        """
        Calculates 3x3 homography matrix H = K * R_delta * K^-1
        where q_delta = measured * inverse(predicted).
        """
        q_delta = measured_orientation.multiply(predicted_orientation.inverse())
        R_delta = q_delta.to_rotation_matrix()

        K = self.compute_intrinsic_matrix(width, height)
        K_inv = np.linalg.inv(K)

        return K @ R_delta @ K_inv

    def reproject_frame(
        self,
        frame: np.ndarray,
        predicted_orientation: Quaternion,
        measured_orientation: Quaternion,
    ) -> np.ndarray:
        """
        Warps the frame using the rotational homography induced by head motion delta.
        """
        arr = np.asarray(frame)
        if arr.size == 0 or arr.ndim < 2:
            raise ValueError("Input frame must be a non-empty 2D or 3D array")
        h, w = arr.shape[:2]
        H = self.compute_reprojection_homography(predicted_orientation, measured_orientation, w, h)

        return cv2.warpPerspective(
            arr,
            H,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
