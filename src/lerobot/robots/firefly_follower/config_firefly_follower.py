#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig, Cv2Rotation
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots import RobotConfig

import os
URDF_PATH = os.path.join(os.path.dirname(__file__), "firefly.urdf")

@RobotConfig.register_subclass("firefly_follower")
@dataclass
class FireflyFollowerConfig(RobotConfig):
    # arm
    ip: str = "192.168.1.100"
    port: int = 8439
    ctrl_rate: int = 500
    mit: dict[str, float|list] = field(default_factory={
        "mit_kp": [400.0, 400.0, 500.0, 200.0, 100.0, 100.0, 20.0],
        "mit_kd": [5.0, 5.0, 5.0, 5.0, 2.0, 2.0, 1.0],
    })
    max_relative_target: float | dict[str, float] | None = None
    # cam
    cameras: dict[str, CameraConfig] = field(
        default_factory={
            "cam_0":
            OpenCVCameraConfig(
                index_or_path="/dev/video0",
                fps=30,
                width=640,
                height=480,
                rotation=Cv2Rotation.NO_ROTATION,
            ),
        })
