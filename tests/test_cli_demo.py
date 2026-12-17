"""CLI smoke check verifying SBS and Anaglyph PNG generation."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestVrCliDemo(unittest.TestCase):
    def test_cli_exports_sbs_and_anaglyph(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            sbs = Path(tmp) / "sbs.png"
            ana = Path(tmp) / "ana.png"
            proc = subprocess.run(
                [sys.executable, "-m", "vr_simulator.cli", "--sbs-out", str(sbs), "--anaglyph-out", str(ana)],
                cwd=root,
                env={"PYTHONPATH": str(root / "src")},
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(sbs.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(ana.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
