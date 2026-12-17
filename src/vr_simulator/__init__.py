"""
Virtual Reality Optical Engine and IMU Tracking Simulator from Scratch.
Implements 6-DOF sensor fusion, stereoscopic dual-camera rig, Brown-Conrady barrel distortion,
and Asynchronous Timewarp (ATW) rotational late-latching reprojection.
"""

from .sensor_fusion import Quaternion, ImuSensorSimulator, MadgwickFilter
from .stereoscopic import StereoRig
from .distortion import BrownConradyDistortion
from .chromatic import ChromaticAberrationCorrection
from .compositor import VrCompositor
from .timewarp import AsynchronousTimewarp

__all__ = [
    "AsynchronousTimewarp",
    "BrownConradyDistortion",
    "ChromaticAberrationCorrection",
    "ImuSensorSimulator",
    "MadgwickFilter",
    "Quaternion",
    "StereoRig",
    "VrCompositor",
]
