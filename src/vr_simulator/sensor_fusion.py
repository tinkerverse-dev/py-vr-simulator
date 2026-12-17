"""
6-DOF Inertial Measurement Unit (IMU) Simulator and Madgwick Orientation Filter.
Produces drift-free unit Quaternions from 3-axis accelerometer and 3-axis gyroscope data.
"""

import math
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class Quaternion:
    """
    Unit Quaternion representation of 3D spatial rotation: q = w + xi + yj + zk.
    """
    w: float = 1.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def norm(self) -> float:
        return math.sqrt(self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z)

    def normalized(self) -> "Quaternion":
        n = self.norm()
        if n < 1e-9:
            return Quaternion(1.0, 0.0, 0.0, 0.0)
        return Quaternion(self.w / n, self.x / n, self.y / n, self.z / n)

    def conjugate(self) -> "Quaternion":
        return Quaternion(self.w, -self.x, -self.y, -self.z)

    def dot(self, other: "Quaternion") -> float:
        """Inner dot product between two 4D quaternions."""
        return float(self.w * other.w + self.x * other.x + self.y * other.y + self.z * other.z)

    def inverse(self) -> "Quaternion":
        """Multiplicative inverse: conjugate(q) / ||q||^2."""
        n2 = self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z
        if n2 < 1e-12:
            return Quaternion(1.0, 0.0, 0.0, 0.0)
        return Quaternion(self.w / n2, -self.x / n2, -self.y / n2, -self.z / n2)

    @classmethod
    def slerp(cls, q1: "Quaternion", q2: "Quaternion", t: float) -> "Quaternion":
        """
        Spherical Linear Interpolation (Slerp) along the shortest geodesic arc.
        t in [0.0, 1.0].
        """
        t = float(np.clip(t, 0.0, 1.0))
        qa = q1.normalized()
        qb = q2.normalized()

        cos_half_theta = qa.dot(qb)

        # If dot product is negative, flip qb to take shortest path on 4D sphere
        if cos_half_theta < 0.0:
            qb = Quaternion(-qb.w, -qb.x, -qb.y, -qb.z)
            cos_half_theta = -cos_half_theta

        # If angles are very close, use linear interpolation to avoid division by zero
        if cos_half_theta > 0.9995:
            w = qa.w + t * (qb.w - qa.w)
            x = qa.x + t * (qb.x - qa.x)
            y = qa.y + t * (qb.y - qa.y)
            z = qa.z + t * (qb.z - qa.z)
            return cls(w, x, y, z).normalized()

        half_theta = math.acos(cos_half_theta)
        sin_half_theta = math.sqrt(1.0 - cos_half_theta * cos_half_theta)

        ratio_a = math.sin((1.0 - t) * half_theta) / sin_half_theta
        ratio_b = math.sin(t * half_theta) / sin_half_theta

        w = ratio_a * qa.w + ratio_b * qb.w
        x = ratio_a * qa.x + ratio_b * qb.x
        y = ratio_a * qa.y + ratio_b * qb.y
        z = ratio_a * qa.z + ratio_b * qb.z
        return cls(w, x, y, z).normalized()

    def multiply(self, other: "Quaternion") -> "Quaternion":
        w1, x1, y1, z1 = self.w, self.x, self.y, self.z
        w2, x2, y2, z2 = other.w, other.x, other.y, other.z
        return Quaternion(
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        ).normalized()

    def to_rotation_matrix(self) -> np.ndarray:
        """
        Converts Quaternion to 3x3 orthonormal rotation matrix.
        """
        q = self.normalized()
        w, x, y, z = q.w, q.x, q.y, q.z
        return np.array([
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)]
        ], dtype=np.float64)

    def to_euler_degrees(self) -> Tuple[float, float, float]:
        """
        Returns (Pitch, Yaw, Roll) angles in degrees.
        """
        q = self.normalized()
        w, x, y, z = q.w, q.x, q.y, q.z

        # Pitch (X-axis)
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        # Yaw (Y-axis)
        sinp = 2.0 * (w * y - z * x)
        if abs(sinp) >= 1.0:
            pitch = math.copysign(math.pi / 2.0, sinp)
        else:
            pitch = math.asin(sinp)

        # Roll (Z-axis)
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        return math.degrees(pitch), math.degrees(yaw), math.degrees(roll)

    @classmethod
    def from_euler(cls, pitch_deg: float, yaw_deg: float, roll_deg: float) -> "Quaternion":
        """
        Creates Quaternion from Euler angles (in degrees).
        """
        p = math.radians(pitch_deg) * 0.5
        y = math.radians(yaw_deg) * 0.5
        r = math.radians(roll_deg) * 0.5

        sin_p, cos_p = math.sin(p), math.cos(p)
        sin_y, cos_y = math.sin(y), math.cos(y)
        sin_r, cos_r = math.sin(r), math.cos(r)

        return cls(
            cos_r * cos_p * cos_y + sin_r * sin_p * sin_y,
            sin_r * cos_p * cos_y - cos_r * sin_p * sin_y,
            cos_r * sin_p * cos_y + sin_r * cos_p * sin_y,
            cos_r * cos_p * sin_y - sin_r * sin_p * cos_y
        ).normalized()


class ImuSensorSimulator:
    """
    Simulates physical 6-DOF IMU (Accelerometer + Gyroscope) with Gaussian noise.
    """

    def __init__(self, accel_noise_std: float = 0.02, gyro_noise_std: float = 0.005, gyro_drift: Tuple[float, float, float] = (0.001, -0.001, 0.002)):
        self.accel_noise_std = accel_noise_std
        self.gyro_noise_std = gyro_noise_std
        self.gyro_drift = np.array(gyro_drift, dtype=np.float64)

    def sample(
        self,
        current_orientation: Quaternion,
        true_angular_velocity: Tuple[float, float, float]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns (accel_meas, gyro_meas) in sensor body frame.
        Gravity vector [0, 0, 1] rotated by conjugate of orientation.
        """
        R = current_orientation.to_rotation_matrix()
        # Gravity in body frame is R.T @ [0, 0, 1]
        gravity_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        gravity_body = R.T @ gravity_world

        accel_noise = np.random.normal(0.0, self.accel_noise_std, size=3)
        accel_meas = gravity_body + accel_noise

        gyro_noise = np.random.normal(0.0, self.gyro_noise_std, size=3)
        gyro_meas = np.array(true_angular_velocity, dtype=np.float64) + self.gyro_drift + gyro_noise

        return accel_meas, gyro_meas


class MadgwickFilter:
    """
    Madgwick IMU Orientation Filter algorithm.
    Fuses 3-axis accelerometer gravity reference with 3-axis gyroscope rate integration.
    """

    def __init__(self, beta: float = 0.1, sample_period: float = 0.01):
        self.beta = beta
        self.sample_period = sample_period
        self.q = Quaternion(1.0, 0.0, 0.0, 0.0)

    def update(self, accel: np.ndarray, gyro: np.ndarray) -> Quaternion:
        """
        Performs one time-step update of sensor fusion.
        accel: [ax, ay, az] in m/s^2 or g
        gyro: [gx, gy, gz] in rad/s
        """
        q = self.q
        q1, q2, q3, q4 = q.w, q.x, q.y, q.z
        gx, gy, gz = gyro[0], gyro[1], gyro[2]
        ax, ay, az = accel[0], accel[1], accel[2]

        # Rate of change of quaternion from gyroscope
        q_dot_omega = 0.5 * np.array([
            -q2 * gx - q3 * gy - q4 * gz,
             q1 * gx + q3 * gz - q4 * gy,
             q1 * gy - q2 * gz + q4 * gx,
             q1 * gz + q2 * gy - q3 * gx
        ], dtype=np.float64)

        # Normalize accelerometer measurement
        a_norm = math.sqrt(ax * ax + ay * ay + az * az)
        if a_norm > 1e-6:
            ax /= a_norm
            ay /= a_norm
            az /= a_norm

            # Gradient descent objective function & Jacobian for gravity vector
            f = np.array([
                2.0 * (q2 * q4 - q1 * q3) - ax,
                2.0 * (q1 * q2 + q3 * q4) - ay,
                2.0 * (0.5 - q2 * q2 - q3 * q3) - az
            ], dtype=np.float64)

            J = np.array([
                [-2.0 * q3,  2.0 * q4, -2.0 * q1, 2.0 * q2],
                [ 2.0 * q2,  2.0 * q1,  2.0 * q4, 2.0 * q3],
                [ 0.0,      -4.0 * q2, -4.0 * q3, 0.0     ]
            ], dtype=np.float64)

            # Gradient step: J.T @ f
            gradient = J.T @ f
            grad_norm = np.linalg.norm(gradient)
            if grad_norm > 1e-9:
                gradient /= grad_norm

            # Combine gyro rate and gradient correction
            q_dot = q_dot_omega - self.beta * gradient
        else:
            q_dot = q_dot_omega

        # Integrate rate of change
        new_w = q1 + q_dot[0] * self.sample_period
        new_x = q2 + q_dot[1] * self.sample_period
        new_y = q3 + q_dot[2] * self.sample_period
        new_z = q4 + q_dot[3] * self.sample_period

        self.q = Quaternion(new_w, new_x, new_y, new_z).normalized()
        return self.q

