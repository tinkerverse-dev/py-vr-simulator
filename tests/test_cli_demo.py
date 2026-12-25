"""CLI smoke and adversarial regression tests for vr_simulator."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vr_simulator.chromatic import ChromaticAberrationCorrection
from vr_simulator.compositor import VrCompositor
from vr_simulator.distortion import BrownConradyDistortion
from vr_simulator.stereoscopic import StereoRig
from vr_simulator.timewarp import AsynchronousTimewarp


class TestVrCliAndHardening(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(root / "src")
        return subprocess.run(
            [sys.executable, "-m", "vr_simulator.cli", *args],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
        )

    def test_cli_exports_sbs_and_anaglyph_and_rejects_bad_ext(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sbs = Path(tmp) / "sbs.png"
            ana = Path(tmp) / "ana.png"
            proc = self._run_cli("--sbs-out", str(sbs), "--anaglyph-out", str(ana))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(sbs.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(ana.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

            bad = Path(tmp) / "out.unknownext"
            bad_proc = self._run_cli("--sbs-out", str(bad), "--anaglyph-out", str(ana))
            self.assertEqual(bad_proc.returncode, 1)

    def test_chromatic_supports_bgra_and_single_channel(self) -> None:
        ca = ChromaticAberrationCorrection()
        bgra = np.full((32, 32, 4), 180, dtype=np.uint8)
        warped_bgra = ca.warp_image(bgra)
        self.assertEqual(warped_bgra.shape, (32, 32, 4))

        gray_3d = np.full((32, 32, 1), 120, dtype=np.uint8)
        warped_1ch = ca.warp_image(gray_3d)
        self.assertEqual(warped_1ch.shape, (32, 32, 1))

        with self.assertRaises(ValueError):
            ca.warp_image(np.zeros((16, 16, 5), dtype=np.uint8))

    def test_optical_and_rig_parameter_guards(self) -> None:
        with self.assertRaises(ValueError):
            BrownConradyDistortion(scale=0.0)
        with self.assertRaises(ValueError):
            BrownConradyDistortion().create_remap_tables(0, 100)
        with self.assertRaises(ValueError):
            AsynchronousTimewarp(fov_degrees=180.0)
        with self.assertRaises(ValueError):
            StereoRig(fov_degrees=0.0)
        rig = StereoRig()
        with self.assertRaises(ValueError):
            rig.get_asymmetric_frustum(eye="center")
        with self.assertRaises(ValueError):
            rig.get_projection_matrix(eye="left", z_near=10.0, z_far=5.0)

        comp = VrCompositor()
        bgra = np.full((32, 32, 4), 100, dtype=np.uint8)
        ana = comp.compose_anaglyph(bgra, bgra)
        self.assertEqual(ana.shape, (32, 32, 3))
        with self.assertRaises(ValueError):
            comp.compose_sbs(bgra, bgra, divider_thickness=-1)

    def test_compositor_single_channel_anaglyph_and_bgra_divider_alpha(self) -> None:
        comp = VrCompositor()
        gray_3d = np.full((32, 32, 1), 120, dtype=np.uint8)
        ana_1ch = comp.compose_anaglyph(gray_3d, gray_3d)
        self.assertEqual(ana_1ch.shape, (32, 32, 3))

        with self.assertRaises(ValueError):
            comp.compose_anaglyph(np.zeros((16, 16, 5), dtype=np.uint8), np.zeros((16, 16, 5), dtype=np.uint8))

        bgra = np.full((32, 32, 4), 255, dtype=np.uint8)
        sbs = comp.compose_sbs(bgra, bgra, apply_lens_distortion=False, divider_thickness=2)
        self.assertEqual(int(sbs[16, 32, 3]), 255)
