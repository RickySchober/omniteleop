#!/usr/bin/env python3
"""Headless simulator for OmniTeleop.

Provides drop-in replacements for hardware-dependent components so the full
software stack can be exercised without a physical robot attached.

Classes
-------
HeadlessJointPublisher
    Owns a dexcomm Node and publishes synthetic joint feedback to the
    ``robot_joints`` topic at the same rate and with the same message shape
    as ``RobotController._publish_joint_feedback``.  The backend's
    ``_on_joints_received`` subscriber picks this up with zero changes.

HeadlessRobotSimulator
    Drop-in stub for ``dexcontrol.robot.Robot``.  Exposes the arm / sensor /
    estop surface used by ``TeleopApp`` (state-checker loop, direct fallback
    reads, camera frames).

HeadlessStateChecker
    Immediately returns ``"ACTIVE"`` so the frontend skips BOOT → DIAGNOSIS →
    ALIGN without real hardware topics being present.
"""

import threading
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from dexcomm import Node
from dexcomm.codecs import DictDataCodec
from dexcomm.utils import RateLimiter
from loguru import logger

from omniteleop.common import get_config


# ---------------------------------------------------------------------------
# Joint publisher — mirrors RobotController._publish_joint_feedback exactly
# ---------------------------------------------------------------------------

class HeadlessJointPublisher:
    """Publishes synthetic joint feedback on the ``robot_joints`` dexcomm topic.

    Message shape (identical to RobotController):
    ::

        {
            "timestamp_ns": <int>,
            "joints":      {component: [float, ...]},
            "velocities":  {component: [float, ...]},
        }

    Usage::

        pub = HeadlessJointPublisher(namespace="")
        pub.start()          # call once during TeleopApp.initialize()
        ...
        pub.stop()           # call from TeleopApp.cleanup()
    """

    # DOF counts mirror a typical Vega configuration.
    _DOF: Dict[str, int] = {
        "left_arm":   7,
        "right_arm":  7,
        "torso":      2,
        "head":       2,
        "left_hand":  6,
        "right_hand": 6,
    }
    _AMP: float       = 0.3   # radians
    _BASE_FREQ: float = 0.1   # Hz for the slowest DOF

    def __init__(self, namespace: str = "") -> None:
        self._t0 = time.time()
        self._config = get_config()
        self._feedback_rate: float = self._config.get_rate("feedback_rate", 50)

        self._node = Node(name="headless_joint_publisher", namespace=namespace)
        joint_topic = self._config.get_topic("robot_joints")
        self._publisher = self._node.create_publisher(
            joint_topic,
            encoder=DictDataCodec.encode,
        )
        logger.info(
            f"HeadlessJointPublisher: will publish to "
            f"'{self._node.resolve_topic(joint_topic)}' "
            f"at {self._feedback_rate} Hz"
        )

        self._thread: Optional[threading.Thread] = None
        self._running = False

    # ------------------------------------------------------------------
    # Synthetic data helpers
    # ------------------------------------------------------------------

    def _qpos(self, comp: str) -> List[float]:
        """Sinusoidal joint positions — each DOF has a slightly different freq."""
        n = self._DOF.get(comp, 4)
        t = time.time() - self._t0
        return [
            self._AMP * np.sin(2 * np.pi * (self._BASE_FREQ + 0.03 * i) * t + i)
            for i in range(n)
        ]

    def _qvel(self, comp: str) -> List[float]:
        """Analytical derivative of _qpos — so velocity is consistent with pos."""
        n = self._DOF.get(comp, 4)
        t = time.time() - self._t0
        return [
            self._AMP
            * 2 * np.pi
            * (self._BASE_FREQ + 0.03 * i)
            * np.cos(2 * np.pi * (self._BASE_FREQ + 0.03 * i) * t + i)
            for i in range(n)
        ]

    def _build_message(self) -> Dict[str, Any]:
        joints     = {comp: self._qpos(comp) for comp in self._DOF}
        velocities = {comp: self._qvel(comp) for comp in self._DOF}
        return {
            "timestamp_ns": time.time_ns(),
            "joints":      joints,
            "velocities":  velocities,
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _loop(self) -> None:
        rate = RateLimiter(self._feedback_rate)
        logger.info(
            f"HeadlessJointPublisher loop started at {self._feedback_rate} Hz"
        )
        while self._running:
            try:
                self._publisher.publish(self._build_message())
            except Exception as exc:
                logger.debug(f"HeadlessJointPublisher publish error: {exc}")
            rate.sleep()
        logger.debug("HeadlessJointPublisher loop stopped")

    def start(self) -> None:
        """Start publishing.  Safe to call multiple times."""
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=self._loop,
            daemon=True,
            name="HeadlessJointPublisher",
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop publishing and clean up the dexcomm node."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        if hasattr(self._node, "shutdown"):
            try:
                self._node.shutdown()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Robot stub — drop-in for dexcontrol.robot.Robot inside TeleopApp
# ---------------------------------------------------------------------------

class HeadlessRobotSimulator:
    """Minimal Robot-like object used by TeleopApp when headless=True.

    Only the surface area actually called by TeleopApp is implemented:
    - ``left_arm`` / ``right_arm``  — ``get_joint_pos()`` for state-checker loop
                                      and direct fallback in ``_get_robot_state``
    - ``sensors``                   — ``head_camera`` (None) for recording guards
    - ``has_sensor()``              — returns False
    - ``estop``                     — no-op activate / deactivate
    - ``shutdown()``                — no-op
    - ``get_camera_frame()``        — synthetic JPEG for ``video_publisher``

    Joint data for the WebSocket state stream comes from the dexcomm topic
    published by ``HeadlessJointPublisher``, not from this class directly.
    """

    _DOF: Dict[str, int] = {
        "left_arm":   7,
        "right_arm":  7,
        "torso":      2,
        "head":       2,
        "left_hand":  6,
        "right_hand": 6,
    }
    _AMP: float       = 0.3
    _BASE_FREQ: float = 0.1

    def __init__(self) -> None:
        self._t0 = time.time()

    def _qpos(self, comp: str) -> List[float]:
        n = self._DOF.get(comp, 4)
        t = time.time() - self._t0
        return [
            self._AMP * np.sin(2 * np.pi * (self._BASE_FREQ + 0.03 * i) * t + i)
            for i in range(n)
        ]

    # ---- Arm API (used by _state_checker_loop and _get_robot_state fallback) -

    class _FakeArm:
        def __init__(self, sim: "HeadlessRobotSimulator", comp: str) -> None:
            self._sim  = sim
            self._comp = comp
            self.wrench_sensor = None

        def get_joint_pos(self) -> np.ndarray:
            return np.array(self._sim._qpos(self._comp), dtype=np.float32)

    def _make_arm(self, comp: str) -> "_FakeArm":
        return self._FakeArm(self, comp)

    @property
    def left_arm(self) -> "_FakeArm":
        return self._make_arm("left_arm")

    @property
    def right_arm(self) -> "_FakeArm":
        return self._make_arm("right_arm")

    # ---- Sensor API (used by recording guards) ----------------------------

    class _FakeSensors:
        head_camera        = None
        left_wrist_camera  = None
        right_wrist_camera = None

    @property
    def sensors(self) -> "_FakeSensors":
        return self._FakeSensors()

    def has_sensor(self, _name: str) -> bool:
        return False

    # ---- Estop API --------------------------------------------------------

    class _FakeEstop:
        def activate(self)   -> None: pass
        def deactivate(self) -> None: pass

    @property
    def estop(self) -> "_FakeEstop":
        return self._FakeEstop()

    # ---- Lifecycle --------------------------------------------------------

    def shutdown(self) -> None:
        pass

    # ---- Camera frames (fed into video_publisher) -------------------------

    def get_camera_frame(self, _camera_id: str) -> bytes:
        """Return a synthetic JPEG: animated gradient with HEADLESS overlay."""
        t   = time.time()
        h, w = 480, 640
        gradient = np.linspace(0, 255, w, dtype=np.uint8)
        frame    = np.tile(gradient, (h, 1))
        pulse    = int(30 * np.sin(2 * np.pi * 0.5 * t) + 30)
        frame    = np.clip(frame.astype(np.int32) + pulse, 0, 255).astype(np.uint8)
        bgr      = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elapsed  = t - self._t0
        cv2.putText(
            bgr,
            f"HEADLESS  t={elapsed:.1f}s",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 200, 255),
            2,
        )
        _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes()


# ---------------------------------------------------------------------------
# StateChecker stub
# ---------------------------------------------------------------------------

class HeadlessStateChecker:
    """Returns ACTIVE immediately so the frontend skips BOOT/DIAGNOSIS/ALIGN."""

    def get_state(self) -> str:
        return "ACTIVE"

    def get_latest_exo_joints(self) -> Dict[str, Any]:
        return {}

    def get_missing_topics(self) -> Dict[str, Any]:
        return {"missing": [], "found": []}

    def get_diagnosis_details(self) -> Dict[str, Any]:
        return {}

    def get_component_errors(self):
        return {}, {}

    def get_out_of_limit_joints(self) -> Dict[str, Any]:
        return {"state": "ALIGN", "joints": []}

    def update_robot_joints(self, _left: Any, _right: Any) -> None:
        pass

    def cleanup(self) -> None:
        pass