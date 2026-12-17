"""
Comprehensive Unit Test Suite for Virtual Reality Optical Engine and Sensor Simulator.
Covers Quaternions, Madgwick Filter, Stereo Rig, Brown-Conrady Distortion, Asynchronous Timewarp, and Compositor.
"""

import math
import os
import sys
import tempfile
import unittest
import numpy as np
import cv2

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from vr_simulator.sensor_fusion import (
    Quaternion,
    ImuSensorSimulator,
    MadgwickFilter,
)
from vr_simulator.stereoscopic import StereoRig
from vr_simulator.distortion import BrownConradyDistortion
from vr_simulator.chromatic import ChromaticAberrationCorrection
from vr_simulator.compositor import VrCompositor
from vr_simulator.timewarp import AsynchronousTimewarp


class TestVrEngine(unittest.TestCase):

    # 1. Quaternion Kinematics Tests
    def test_quaternion_normalization_and_norm(self):
        q = Quaternion(2.0, 2.0, 2.0, 2.0)
        self.assertAlmostEqual(q.norm(), 4.0)
        qn = q.normalized()
        self.assertAlmostEqual(qn.norm(), 1.0)
        self.assertAlmostEqual(qn.w, 0.5)

    def test_quaternion_conjugate_and_inverse(self):
        q = Quaternion(0.7071, 0.0, 0.7071, 0.0).normalized()
        q_conj = q.conjugate()
        prod = q.multiply(q_conj)
        self.assertAlmostEqual(prod.w, 1.0, places=4)
        self.assertAlmostEqual(prod.x, 0.0, places=4)
        self.assertAlmostEqual(prod.y, 0.0, places=4)
        self.assertAlmostEqual(prod.z, 0.0, places=4)

    def test_quaternion_dot_and_inverse(self):
        q1 = Quaternion(1.0, 0.0, 0.0, 0.0)
        q2 = Quaternion(0.0, 1.0, 0.0, 0.0)
        self.assertAlmostEqual(q1.dot(q2), 0.0)
        self.assertAlmostEqual(q1.dot(q1), 1.0)

        # Non-unit quaternion inversion
        q_non_unit = Quaternion(2.0, 0.0, 0.0, 0.0)
        q_inv = q_non_unit.inverse()
        self.assertAlmostEqual(q_inv.w, 0.5)

    def test_quaternion_slerp_interpolation(self):
        # 0 degrees to 90 degrees yaw rotation
        q0 = Quaternion(1.0, 0.0, 0.0, 0.0)
        q90 = Quaternion.from_euler(0.0, 90.0, 0.0)

        # At t=0 -> q0
        self.assertAlmostEqual(Quaternion.slerp(q0, q90, 0.0).dot(q0), 1.0)
        # At t=1 -> q90
        self.assertAlmostEqual(Quaternion.slerp(q0, q90, 1.0).dot(q90), 1.0)

        # At t=0.5 -> should be exactly 45 degrees yaw
        q_mid = Quaternion.slerp(q0, q90, 0.5)
        _, yaw_mid, _ = q_mid.to_euler_degrees()
        self.assertAlmostEqual(yaw_mid, 45.0, places=1)

    def test_quaternion_slerp_identical_quaternions(self):
        q = Quaternion.from_euler(12.0, 34.0, 56.0)
        q_same = Quaternion.slerp(q, q, 0.5)
        self.assertAlmostEqual(q.dot(q_same), 1.0)

    def test_quaternion_slerp_antipodal_shortest_arc(self):
        # q and -q represent identical spatial rotations
        q_pos = Quaternion.from_euler(10.0, 20.0, 30.0)
        q_neg = Quaternion(-q_pos.w, -q_pos.x, -q_pos.y, -q_pos.z)

        # Slerp between antipodal representations must not rotate around 360 degrees
        q_interp = Quaternion.slerp(q_pos, q_neg, 0.5)
        self.assertAlmostEqual(abs(q_interp.dot(q_pos)), 1.0, places=3)

    def test_quaternion_multiplication_associativity(self):
        q1 = Quaternion.from_euler(10.0, 20.0, 0.0)
        q2 = Quaternion.from_euler(0.0, 15.0, 30.0)
        q3 = Quaternion.from_euler(5.0, 0.0, 10.0)

        left = (q1.multiply(q2)).multiply(q3)
        right = q1.multiply(q2.multiply(q3))

        self.assertAlmostEqual(left.w, right.w, places=5)
        self.assertAlmostEqual(left.x, right.x, places=5)
        self.assertAlmostEqual(left.y, right.y, places=5)
        self.assertAlmostEqual(left.z, right.z, places=5)

    def test_quaternion_rotation_matrix_orthonormality(self):
        q = Quaternion.from_euler(30.0, -45.0, 60.0)
        R = q.to_rotation_matrix()
        self.assertEqual(R.shape, (3, 3))
        # Orthonormal condition: R @ R.T == I
        self.assertTrue(np.allclose(R @ R.T, np.eye(3), atol=1e-7))
        # Determinant must be +1 (proper rotation SO(3))
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=6)

    def test_quaternion_from_euler_and_to_euler_round_trip(self):
        pitch, yaw, roll = 25.0, -40.0, 15.0
        q = Quaternion.from_euler(pitch, yaw, roll)
        p_out, y_out, r_out = q.to_euler_degrees()
        self.assertAlmostEqual(pitch, p_out, places=3)
        self.assertAlmostEqual(yaw, y_out, places=3)
        self.assertAlmostEqual(roll, r_out, places=3)

    # 2. IMU Sensor Simulator & Madgwick Filter Tests
    def test_imu_stationary_gravity_measurement(self):
        imu = ImuSensorSimulator(accel_noise_std=0.0, gyro_noise_std=0.0, gyro_drift=(0.0, 0.0, 0.0))
        q_upright = Quaternion(1.0, 0.0, 0.0, 0.0)
        accel, gyro = imu.sample(q_upright, true_angular_velocity=(0.0, 0.0, 0.0))

        # Gravity along +Z in world coordinates
        self.assertTrue(np.allclose(accel, [0.0, 0.0, 1.0], atol=1e-5))
        self.assertTrue(np.allclose(gyro, [0.0, 0.0, 0.0], atol=1e-5))

    def test_madgwick_filter_convergence(self):
        # Accelerometer pointing straight up [0, 0, 1], stationary gyro [0, 0, 0]
        filt = MadgwickFilter(beta=0.2, sample_period=0.01)
        # Start from tilted initial quaternion
        filt.q = Quaternion.from_euler(30.0, 0.0, 0.0)

        accel = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        gyro = np.array([0.0, 0.0, 0.0], dtype=np.float64)

        # Iterate filter for 300 steps (3.0 seconds simulated time)
        for _ in range(300):
            filt.update(accel, gyro)

        p_deg, y_deg, r_deg = filt.q.to_euler_degrees()
        # Should converge close to zero tilt
        self.assertLess(abs(p_deg), 2.0)

    # 3. Stereoscopic Camera Rig Tests
    def test_stereo_rig_eye_offsets(self):
        rig = StereoRig(ipd_meters=0.064)
        left_offset = rig.get_eye_offset("left")
        right_offset = rig.get_eye_offset("right")

        self.assertEqual(left_offset[0], -0.032)
        self.assertEqual(right_offset[0], 0.032)
        self.assertEqual(left_offset[1], 0.0)
        self.assertEqual(left_offset[2], 0.0)

    def test_stereo_rig_invalid_eye(self):
        rig = StereoRig()
        with self.assertRaises(ValueError):
            rig.get_eye_offset("center")

    def test_stereo_rig_asymmetric_frustums(self):
        rig = StereoRig(ipd_meters=0.064, fov_degrees=90.0)
        l_left, l_right, l_bottom, l_top = rig.get_asymmetric_frustum("left", z_near=0.1)
        r_left, r_right, r_bottom, r_top = rig.get_asymmetric_frustum("right", z_near=0.1)

        # Top and bottom should be identical
        self.assertAlmostEqual(l_top, r_top)
        self.assertAlmostEqual(l_bottom, r_bottom)
        # Left eye temporal vs right eye temporal
        self.assertAlmostEqual(abs(l_left), abs(r_right))

    def test_stereo_rig_projection_and_view_matrices(self):
        rig = StereoRig()
        P = rig.get_projection_matrix("left")
        self.assertEqual(P.shape, (4, 4))
        self.assertEqual(P[3, 2], -1.0)  # Standard perspective division factor

        V = rig.get_view_matrix("left", head_orientation=Quaternion(1.0, 0.0, 0.0, 0.0))
        self.assertEqual(V.shape, (4, 4))
        # Left eye translation is inverted in view matrix: -(-0.032) = +0.032
        self.assertAlmostEqual(V[0, 3], 0.032)

    # 4. Optical Distortion Tests
    def test_brown_conrady_distortion_expansion(self):
        dist = BrownConradyDistortion(k1=0.2, k2=0.2, scale=1.0)
        # Center point at (0, 0) should remain unchanged
        dx0, dy0 = dist.distort_point(0.0, 0.0)
        self.assertEqual(dx0, 0.0)
        self.assertEqual(dy0, 0.0)

        # Radial point at (0.5, 0.0) has factor > 1.0 (barrel expansion)
        dx1, dy1 = dist.distort_point(0.5, 0.0)
        self.assertGreater(dx1, 0.5)
        self.assertEqual(dy1, 0.0)

    def test_brown_conrady_warp_image_dimensions(self):
        dist = BrownConradyDistortion()
        img = np.ones((120, 120, 3), dtype=np.uint8) * 128
        warped = dist.warp_image(img)
        self.assertEqual(warped.shape, (120, 120, 3))

    def test_lens_vignette_aperture_mask(self):
        img = np.ones((100, 100, 3), dtype=np.uint8) * 200
        vignetted = BrownConradyDistortion.apply_lens_vignette(img, radius_ratio=0.8, softness=0.2)
        self.assertEqual(vignetted.shape, (100, 100, 3))
        # Center pixel (50, 50) should remain bright
        self.assertGreaterEqual(vignetted[50, 50, 0], 195)
        # Corner pixel (0, 0) is outside radius and should be dark (0)
        self.assertEqual(vignetted[0, 0, 0], 0)

    def test_chromatic_aberration_multi_channel(self):
        chrom = ChromaticAberrationCorrection(
            k_red=(0.18, 0.20),
            k_green=(0.22, 0.24),
            k_blue=(0.28, 0.30)
        )
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[10:30, 10:30] = [255, 255, 255]

        warped = chrom.warp_image(img)
        self.assertEqual(warped.shape, (100, 100, 3))
        self.assertFalse(np.array_equal(warped[:, :, 0], warped[:, :, 2]))

    # 5. Asynchronous Timewarp (ATW) Tests
    def test_asynchronous_timewarp_identity_and_rotation(self):
        atw = AsynchronousTimewarp(fov_degrees=90.0)
        q_pred = Quaternion.from_euler(0.0, 10.0, 0.0)
        q_meas = Quaternion.from_euler(0.0, 15.0, 0.0)

        # Same orientation produces identity homography
        H_ident = atw.compute_reprojection_homography(q_pred, q_pred, 200, 200)
        self.assertTrue(np.allclose(H_ident, np.eye(3), atol=1e-5))

        # 5-degree delta produces non-identity homography
        H_delta = atw.compute_reprojection_homography(q_pred, q_meas, 200, 200)
        self.assertFalse(np.allclose(H_delta, np.eye(3)))

    def test_asynchronous_timewarp_reproject_frame(self):
        atw = AsynchronousTimewarp()
        frame = np.zeros((120, 120, 3), dtype=np.uint8)
        frame[40:80, 40:80] = [255, 255, 255]

        q1 = Quaternion(1.0, 0.0, 0.0, 0.0)
        q2 = Quaternion.from_euler(0.0, 5.0, 0.0)
        reprojected = atw.reproject_frame(frame, q1, q2)

        self.assertEqual(reprojected.shape, (120, 120, 3))
        self.assertTrue(np.any(reprojected != frame))

    # 6. Compositor Tests
    def test_vr_compositor_sbs_dimensions(self):
        compositor = VrCompositor()
        left = np.ones((200, 200, 3), dtype=np.uint8) * 100
        right = np.ones((200, 200, 3), dtype=np.uint8) * 200

        sbs = compositor.compose_sbs(left, right, apply_lens_distortion=True)
        self.assertEqual(sbs.shape, (200, 400, 3))

    def test_vr_compositor_dimension_mismatch(self):
        compositor = VrCompositor()
        left = np.zeros((100, 100, 3), dtype=np.uint8)
        right = np.zeros((100, 150, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            compositor.compose_sbs(left, right)
        with self.assertRaises(ValueError):
            compositor.compose_anaglyph(left, right)

    def test_compose_anaglyph_red_cyan(self):
        compositor = VrCompositor()
        left = np.zeros((100, 100, 3), dtype=np.uint8)
        left[:, :] = [0, 0, 255]  # Pure Red

        right = np.zeros((100, 100, 3), dtype=np.uint8)
        right[:, :] = [255, 255, 0]  # Pure Cyan (Blue + Green)

        anaglyph = compositor.compose_anaglyph(left, right)
        self.assertEqual(anaglyph.shape, (100, 100, 3))
        # Left red goes to R, right cyan goes to B and G -> full white (255, 255, 255)
        self.assertEqual(list(anaglyph[50, 50]), [255, 255, 255])

    def test_vr_compositor_save_frame(self):
        compositor = VrCompositor()
        left = np.zeros((100, 100, 3), dtype=np.uint8)
        right = np.zeros((100, 100, 3), dtype=np.uint8)
        sbs = compositor.compose_sbs(left, right, apply_lens_distortion=False)

        with tempfile.TemporaryDirectory() as td:
            out_file = os.path.join(td, "vr_sbs_test.png")
            compositor.save_frame(sbs, out_file)
            self.assertTrue(os.path.exists(out_file))
            loaded = cv2.imread(out_file)
            self.assertEqual(loaded.shape, (100, 200, 3))


if __name__ == "__main__":
    unittest.main()
