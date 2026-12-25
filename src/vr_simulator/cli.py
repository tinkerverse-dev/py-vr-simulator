"""CLI demo rendering Side-by-Side (SBS) and Red-Cyan anaglyph VR frames."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .compositor import VrCompositor


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Render SBS and anaglyph VR sample frames")
    parser.add_argument("--sbs-out", default="vr_sbs.png")
    parser.add_argument("--anaglyph-out", default="vr_anaglyph.png")
    args = parser.parse_args(argv)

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
        try:
            ok = cv2.imwrite(str(p), img)
        except cv2.error as exc:
            print(f"Error: failed to write image {p}: {exc}", file=sys.stderr)
            return 1
        if not ok:
            print(f"Error: cv2.imwrite failed for {p}", file=sys.stderr)
            return 1
    print(f"Wrote SBS ({sbs.shape[1]}x{sbs.shape[0]}) and Anaglyph ({anaglyph.shape[1]}x{anaglyph.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
