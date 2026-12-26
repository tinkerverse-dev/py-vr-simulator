# py-vr-simulator

[![CI](https://github.com/tinkerverse-dev/py-vr-simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/tinkerverse-dev/py-vr-simulator/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An optical and sensor-fusion simulator for head-mounted VR displays built with Python, NumPy, and OpenCV.

The package models the full display and tracking math of a head-mounted display: 6-DOF synthetic IMU streams, Madgwick gradient-descent quaternion fusion, geodesic quaternion SLERP, asymmetric dual-eye stereoscopic frustums (64 mm IPD), late-latching Asynchronous Timewarp (ATW) rotational homography reprojection, Brown-Conrady radial barrel pre-distortion, per-channel RGB chromatic aberration compensation, optical lens vignette falloff, and Side-by-Side / Red-Cyan anaglyph compositing.

## Architecture

```text
6-DOF IMU Stream (accel + gyro)
   |
   v
sensor_fusion.py  --> Quaternion + SLERP + Madgwick AHRS gradient-descent filter
   |
   +--> stereoscopic.py  (64 mm IPD offsets, asymmetric nasal/temporal frustums, View/Proj 4x4)
   |
   +--> timewarp.py      (late-latching rotational homography H = K * R_delta * K^-1)
   |
   `--> distortion.py -> chromatic.py (per-channel B/G/R/A LUT warp) -> compositor.py (SBS / Anaglyph)
```

```text
src/vr_simulator/
|-- sensor_fusion.py  # Quaternions, antipodal-safe SLERP, 6-DOF IMU simulator, Madgwick filter
|-- stereoscopic.py   # Left/right eye view and asymmetric projection matrices (64 mm IPD)
|-- distortion.py     # Brown-Conrady polynomial radial remap LUTs and circular lens vignette
|-- chromatic.py      # Wavelength-dependent RGB (+ optional alpha) distortion compensation
|-- timewarp.py       # Asynchronous Timewarp (ATW) homography reprojection
|-- compositor.py     # Dual-viewport Side-by-Side (SBS) and Red-Cyan anaglyph compositor
`-- cli.py            # Offline PNG renderer for SBS and anaglyph sample frames
```

## Quick Start

Install the curated dependencies and run the test suite:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -p "test_*.py" -v
```

Generate sample Side-by-Side and Red-Cyan anaglyph output frames:

```bash
PYTHONPATH=src python -m vr_simulator.cli --sbs-out /tmp/vr_sbs.png --anaglyph-out /tmp/vr_ana.png
```

Sample output:

```text
Wrote SBS (640x240) and Anaglyph (320x240)
```

## Design Trade-Offs and Scope

- **CPU remap tables via OpenCV**: Lens pre-distortion and chromatic correction compute dense float32 lookup tables (`cv2.remap`) instead of GPU fragment shaders, making every coordinate transform inspectable and testable in headless CI.
- **Rotational-only ATW**: Asynchronous Timewarp computes pure 3-DOF rotational reprojection (`H = K * R_delta * K^-1`); positional spacewarp (ASW) and depth-based disocclusion synthesis are outside scope.
- **Independent software model**: Orientation fusion equations follow S. O. H. Madgwick (2010), *An efficient orientation filter for inertial and inertial/magnetic sensor arrays*. No USB/HID headset drivers or GPL-licensed VR driver codebases are used.

## License

MIT License. See [LICENSE](LICENSE).
