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
from functools import cached_property
from typing import Any

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from lerobot.robots.robot import Robot
from lerobot.robots.utils import ensure_safe_goal_position
from .config_firefly_follower import FireflyFollowerConfig, URDF_PATH

import hex_device
import numpy as np
from hex_robo_utils import HexDynUtil as DynUtil

logger = logging.getLogger(__name__)


class FireflyFollower(Robot):

    config_class = FireflyFollowerConfig
    name = "firefly_follower"

    def __init__(self, config: FireflyFollowerConfig):
        super().__init__(config)
        self.config = config

        # arm
        self.__hex_api: hex_device.HexDeviceApi = None
        self.__arm: hex_device.MotorBase = None
        self.__gripper: hex_device.MotorBase = None
        self.__mit_kp: np.ndarray = np.array(config.mit["mit_kp"])
        self.__mit_kd: np.ndarray = np.array(config.mit["mit_kd"])
        self.__dyn_util: DynUtil = DynUtil(URDF_PATH)

        # cam
        self.cameras = make_cameras_from_configs(config.cameras)

        # control thread
        self.__state_lock = threading.Lock()
        self.__action_lock = threading.Lock()
        self.__curr_state = None
        self.__arm_state = None
        self.__gripper_state = None
        self.__curr_action = None
        self.__ctrl_thread = threading.Thread(target=self.__ctrl_loop,
                                              daemon=True)
        self.__ctrl_event = threading.Event()

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {f"joint_{i+1}.pos": float for i in range(7)}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height,
                  self.config.cameras[cam].width, 3)
            for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        return self.__ctrl_thread.is_alive() and self.__ctrl_event.is_set()

    def connect(self, calibrate: bool = True) -> None:
        """
        We assume that at connection time, arm is in a rest position,
        and torque can be safely disabled to run calibration.
        """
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

    def get_observation(self) -> dict[str, Any]:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        while self.__curr_state is None:
            time.sleep(0.1)
            print("Waiting for state...")

        # Read arm position
        curr_state = None
        with self.__state_lock:
            curr_state = self.__curr_state.copy()
        obs_dict = {f"joint_{i+1}.pos": curr_state[i, 0] for i in range(7)}

        # Capture images from cameras
        for cam_key, cam in self.cameras.items():
            obs_dict[cam_key] = cam.async_read()

        return obs_dict

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Command arm to move to a target joint configuration.

        The relative action magnitude may be clipped depending on the configuration parameter
        `max_relative_target`. In this case, the action sent differs from original action.
        Thus, this function always returns the action actually sent.

        Raises:
            RobotDeviceNotConnectedError: if robot is not connected.

        Returns:
            the action sent to the motors, potentially clipped.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        goal_pos = {
            key.removesuffix(".pos"): val
            for key, val in action.items() if key.endswith(".pos")
        }

        # Cap goal position when too far away from present position.
        # /!\ Slower fps expected due to reading from the follower.
        if self.config.max_relative_target is not None:
            curr_state = None
            with self.__state_lock:
                curr_state = self.__curr_state.copy()
            goal_present_pos = {
                f"joint_{i+1}": (goal_pos[f"joint_{i+1}"], curr_state[i, 0])
                for i in range(7)
            }
            goal_pos = ensure_safe_goal_position(
                goal_present_pos, self.config.max_relative_target)

        # Send goal position to the arm
        curr_action = np.array([goal_pos[f"joint_{i+1}"] for i in range(7)])
        with self.__action_lock:
            self.__curr_action = curr_action.copy()
        return {f"{motor}.pos": val for motor, val in goal_pos.items()}

    def disconnect(self):
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        self.__ctrl_event.clear()
        self.__ctrl_thread.join()
        self.__arm.stop()
        self.__hex_api.close()

        logger.info(f"{self} disconnected.")

    def __ctrl_loop(self) -> None:
        tau_comp = np.zeros(6)
        arm_mit_kp = self.__mit_kp[:6].copy()
        arm_mit_kd = self.__mit_kd[:6].copy()
        gripper_mit_kp = np.array([self.__mit_kp[6]])
        gripper_mit_kd = np.array([self.__mit_kd[6]])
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
            curr_action = None
            with self.__action_lock:
                curr_action = self.__curr_action.copy()
            if curr_action is not None:
                arm_mit_cmd = self.__arm.construct_mit_command(
                    curr_action[:6],
                    np.zeros(6),
                    tau_comp,
                    arm_mit_kp,
                    arm_mit_kd,
                )
                self.__arm.motor_command(
                    hex_device.MotorCommand.create_mit_command(arm_mit_cmd))
                gripper_mit_cmd = self.__gripper.construct_mit_command(
                    np.array([curr_action[6]]),
                    np.array([0.0]),
                    np.array([0.0]),
                    gripper_mit_kp,
                    gripper_mit_kd,
                )
                self.__gripper.motor_command(
                    hex_device.MotorCommand.create_mit_command(
                        gripper_mit_cmd))
