#!/usr/bin/env python

# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

import logging
import time
import threading

from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from lerobot.teleoperators.teleoperator import Teleoperator
from .config_firefly_leader import FireflyLeaderConfig, URDF_PATH

import hex_device
import numpy as np
from hex_robo_utils import HexDynUtil as DynUtil

logger = logging.getLogger(__name__)


class FireflyLeader(Teleoperator):

    config_class = FireflyLeaderConfig
    name = "firefly_leader"

    def __init__(self, config: FireflyLeaderConfig):
        super().__init__(config)
        self.config = config

        # arm
        self.__hex_api: hex_device.HexDeviceApi = None
        self.__arm: hex_device.MotorBase = None
        self.__gripper: hex_device.MotorBase = None
        self.__dyn_util: DynUtil = DynUtil(URDF_PATH)

        # control thread
        self.__state_lock = threading.Lock()
        self.__curr_state = None
        self.__arm_state = None
        self.__gripper_state = None
        self.__ctrl_thread = threading.Thread(target=self.__ctrl_loop,
                                              daemon=True)
        self.__ctrl_event = threading.Event()

    @property
    def action_features(self) -> dict[str, type]:
        return {f"joint_{i+1}.pos": float for i in range(7)}

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self.__ctrl_thread.is_alive() and self.__ctrl_event.is_set()

    def connect(self, calibrate: bool = True) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")

        self.configure()

        self.__ctrl_event.set()
        self.__ctrl_thread.start()

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        print(
            "Firefly is already calibrated at the factory, so no further calibration is needed."
        )

    def configure(self) -> None:
        self.__hex_api: hex_device.HexDeviceApi = hex_device.HexDevice(
            ws_url=f"ws://{self.config.ip}:{self.config.port}",
            control_hz=self.config.ctrl_rate,
            enable_kcp=True,
            local_port=0,
        )
        while self.__hex_api.find_device_by_robot_type(27) is None:
            print("\033[33mFirefly not found\033[0m")
            time.sleep(1)
        self.__arm: hex_device.MotorBase = self.__hex_api.find_device_by_robot_type(
            27)
        self.__arm.start()
        self.__gripper: hex_device.MotorBase = self.__hex_api.find_device_by_robot_id(
            1)

    def setup_motors(self) -> None:
        pass

    def get_action(self) -> dict[str, float]:
        curr_state = None
        with self.__state_lock:
            curr_state = self.__curr_state.copy()
        action = {f"joint_{i+1}.pos": curr_state[i, 0] for i in range(7)}
        return action

    def send_feedback(self, feedback: dict[str, float]) -> None:
        # TODO(rcadene, aliberts): Implement force feedback
        raise NotImplementedError

    def disconnect(self) -> None:
        if not self.is_connected:
            DeviceNotConnectedError(f"{self} is not connected.")

        self.__ctrl_event.clear()
        self.__ctrl_thread.join()
        self.__arm.stop()
        self.__hex_api.close()

        logger.info(f"{self} disconnected.")

    def __ctrl_loop(self) -> None:
        tau_comp = np.zeros(6)
        loop_time = 1 / self.config.ctrl_rate

        start_time = time.perf_counter()
        while self.__ctrl_event.is_set():
            time.sleep(max(0, start_time + loop_time - time.perf_counter()))
            start_time = time.perf_counter()

            # read state
            self.__arm_state = self.__arm.get_simple_motor_status(pop=False)
            self.__gripper_state = self.__gripper.get_simple_motor_status(
                pop=False)
            if self.__arm_state is not None and self.__gripper_state is not None:
                _, c_mat, g_vec, _, _ = self.__dyn_util.dyn_analysis(
                    self.__arm_state["pos"], self.__arm_state["vel"])
                tau_comp = c_mat @ self.__arm_state["vel"] + g_vec
                curr_state = np.concatenate(
                    [self.__arm_state["pos"], [self.__gripper_state["pos"]]])
                with self.__state_lock:
                    self.__curr_state = curr_state.copy()

            # send action
            arm_mit_cmd = self.__arm.construct_mit_command(
                np.zeros(6),
                np.zeros(6),
                tau_comp,
                np.zeros(6),
                np.zeros(6),
            )
            self.__arm.motor_command(
                hex_device.MotorCommand.create_mit_command(arm_mit_cmd))
            gripper_mit_cmd = self.__gripper.construct_mit_command(
                np.array([0.0]),
                np.array([0.0]),
                np.array([0.0]),
                np.zeros(1),
                np.zeros(1),
            )
            self.__gripper.motor_command(
                hex_device.MotorCommand.create_mit_command(gripper_mit_cmd))
