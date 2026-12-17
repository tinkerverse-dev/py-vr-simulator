# py-vr-simulator

An optical and sensor-fusion simulator for head-mounted VR displays built with Python 3.11, NumPy, and OpenCV.

The codebase implements an independent software model covering 6-DOF IMU simulation, Madgwick gradient-descent quaternion fusion, spherical linear interpolation (SLERP), asymmetric dual-eye stereoscopic frustums (64 mm IPD), late-latching Asynchronous Timewarp (ATW) reprojection, Brown-Conrady radial/tangential lens pre-distortion, per-channel chromatic aberration correction, optical vignette falloff, and Side-by-Side / Red-Cyan anaglyph compositing.

## Architecture

```text
src/vr_simulator/
|-- sensor_fusion.py  # Quaternions, 6-DOF synthetic IMU stream, and Madgwick AHRS filter
|-- stereoscopic.py   # Left/right eye projection matrices with asymmetric IPD offset
|-- distortion.py     # Brown-Conrady polynomial radial and tangential lens warp LUTs
|-- chromatic.py      # Per-channel RGB wavelength magnification compensation
|-- timewarp.py       # Rotational Asynchronous Timewarp homography reprojection
|-- compositor.py     # Vignette shading, Side-by-Side (SBS), and Red-Cyan anaglyph output
`-- cli.py            # Offline PNG generator for SBS and anaglyph preview frames
```

## Quick Start

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Generate sample VR output images:

```bash
PYTHONPATH=src python -m vr_simulator.cli --sbs-out /tmp/vr_sbs.png --anaglyph-out /tmp/vr_ana.png
```

## References and Scope

- Orientation fusion equations follow S. O. H. Madgwick (2010), *An efficient orientation filter for inertial and inertial/magnetic sensor arrays*.
- This repository is an independent Python/OpenCV simulation and does not use USB/HID headset drivers or GPL-licensed VR driver codebases such as Relativ.

## License

MIT License. See [LICENSE](LICENSE).
