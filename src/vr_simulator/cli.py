"""CLI demo rendering Side-by-Side (SBS) and Red-Cyan anaglyph VR frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .compositor import VrCompositor


def main() -> int:
    parser = argparse.ArgumentParser(description="Render SBS and anaglyph VR sample frames")
    parser.add_argument("--sbs-out", default="vr_sbs.png")
    parser.add_argument("--anaglyph-out", default="vr_anaglyph.png")
    args = parser.parse_args()

    comp = VrCompositor()
    grid = np.zeros((240, 320, 3), dtype=np.uint8)
    grid[::24, :] = (70, 140, 220)
    grid[:, ::24] = (70, 140, 220)
    cv2.circle(grid, (160, 120), 48, (80, 220, 160), 3)

    sbs = comp.compose_sbs(grid, grid)
    anaglyph = comp.compose_anaglyph(grid, grid)

    for path_str, img in ((args.sbs_out, sbs), (args.anaglyph_out, anaglyph)):
        p = Path(path_str)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), img)
    print(f"Wrote SBS ({sbs.shape[1]}x{sbs.shape[0]}) and Anaglyph ({anaglyph.shape[1]}x{anaglyph.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
