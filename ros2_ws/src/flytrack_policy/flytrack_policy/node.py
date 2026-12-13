"""Thin ROS policy node: subscribe to corrupted sensory data only."""

from __future__ import annotations

import json
import math
import os
import signal
import time

import numpy as np
import rclpy
from flytrack_core.sensing.hex_eye import CAMERA_KERNELS, HexEye
from flytrack_interfaces.msg import NeuralActivity, OdorReading, WindReading
from geometry_msgs.msg import Twist
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image
from std_msgs.msg import Float64
from std_srvs.srv import Trigger

from .artifact import load_deployment_policy
from .cadence import SampleBarrier
from .contract import check_deployment_contract
from .profiling import PolicyProfiler
from .runtime import PolicyRuntime
from .timing import ControlTracer

SENSOR_TOPICS = (
    "/fly/camera/left/image_raw",
    "/fly/camera/right/image_raw",
    "/fly/odor",
)
WIND_TOPIC = "/fly/wind"
WORLDS = ("v1compat", "wind")
AUDIT_COMMANDS = os.environ.get("FLYTRACK_V3_COMMAND_LOG") == "1"


def control_timer(node, dt, phase_ms):
    """Optionally choose the initial timer phase, retaining the 50 ms period.

    The boot timer is cancelled permanently before the first command. No
    subscription callback, sensor age or episode state can retime this loop.
    """
    if phase_ms is None:
        return node.create_timer(dt, node.control_callback)
    phase = int(phase_ms)
    if dt != 0.05 or phase not in (0, 10, 20, 30, 40):
        raise ValueError("expected a 10 ms control phase in the 50 ms cycle")
    controller = node.create_timer(dt, node.control_callback, autostart=False)

    def start():
        stamp_ns = node.get_clock().now().nanoseconds
        if stamp_ns > 0 and (stamp_ns // 1_000_000) % 50 == phase:
            boot.cancel()
            controller.reset()

    boot = node.create_timer(0.01, start)
    return controller


def audit_event(event, stamp_ns, **details):
    """Local evidence only, after command publication. No new ROS subscriptions."""
    print(
        "CONTROL",
        json.dumps(
            dict(event=event, stamp_ns=stamp_ns, **details),
            allow_nan=False,
            separators=(",", ":"),
        ),
        flush=True,
    )


def image_to_grayscale(message: Image) -> np.ndarray:
    """Decode declared strides and encodings without a cv_bridge dependency."""
    encoding = message.encoding.lower()
    channels = {"mono8": 1, "rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}
    if message.width < 1 or message.height < 1 or message.step < 1:
        raise ValueError("Empty camera image")
    if len(message.data) < message.height * message.step:
        raise ValueError("Truncated camera image")
    if encoding == "32fc1":
        if message.step < message.width * 4:
            raise ValueError("Camera stride is shorter than one row")
        dtype = np.dtype(">f4" if message.is_bigendian else "<f4")
        image = np.ndarray(
            (message.height, message.width),
            dtype=dtype,
            buffer=message.data,
            strides=(message.step, 4),
        ).astype(np.float32)
        return np.clip(image, 0, 1)
    if encoding not in channels:
        raise ValueError(f"Unsupported camera encoding: {message.encoding}")
    count = channels[encoding]
    if message.step < message.width * count:
        raise ValueError("Camera stride is shorter than one row")
    rows = np.frombuffer(message.data, dtype=np.uint8, count=message.height * message.step).reshape(
        message.height, message.step
    )
    image = (
        rows[:, : message.width * count]
        .reshape(message.height, message.width, count)
        .astype(np.float32)
        / 255
    )
    if count == 1:
        return image[..., 0]
    rgb = image[..., :3]
    if encoding.startswith("bgr"):
        rgb = rgb[..., ::-1]
    return rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def stamp_seconds(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


class ConnectomePolicyNode(Node):
    def __init__(self):
        super().__init__("connectome_policy_node")
        if not self.has_parameter("use_sim_time"):
            self.declare_parameter("use_sim_time", True)
        if not self.get_parameter("use_sim_time").value:
            raise ValueError("connectome_policy_node requires use_sim_time=true")
        self.declare_parameter("artifact", "")
        self.declare_parameter("sensor_contract_json", "")
        self.declare_parameter("device", "cpu")
        self.declare_parameter("profiler_enabled", False)
        self.declare_parameter("profiler_output_path", "")
        # #111 G0e: "subrays" samples the camera with the 2D ray cast's quadrature (the kernel the
        # actors were trained on); "gaussian" reproduces the runs made before G0e (formal-v1 G2).
        self.declare_parameter("vision_kernel", "subrays")
        # #140: "wind" feeds a v2 policy the antenna reading from /fly/wind; "v1compat" gives it
        # wind 0 with valid 0, as the 2D v1compat world does.
        self.declare_parameter("world", "v1compat")
        profiler_enabled = bool(self.get_parameter("profiler_enabled").value)
        profiler_output_path = str(self.get_parameter("profiler_output_path").value)
        if profiler_enabled and not profiler_output_path:
            raise ValueError("profiler_output_path is required when profiler_enabled=true")
        artifact = str(self.get_parameter("artifact").value)
        if not artifact:
            raise ValueError(
                "The artifact parameter must identify a complete exported policy directory"
            )
        device = str(self.get_parameter("device").value)
        policy, contract, self.card, self.artifact_spec = load_deployment_policy(
            artifact, device=device
        )
        check_deployment_contract(str(self.get_parameter("sensor_contract_json").value), contract)
        if self.artifact_spec == "v3" and os.environ.get("FLYTRACK_V3_CPU_LIBRARY"):
            from flytrack_v3.compact import prepare_runtime

            policy = prepare_runtime(policy, os.environ["FLYTRACK_V3_CPU_LIBRARY"])
        self.contract = contract
        self.vision_kernel = str(self.get_parameter("vision_kernel").value)
        if self.vision_kernel not in CAMERA_KERNELS:
            raise ValueError(f"vision_kernel must be one of {CAMERA_KERNELS}")
        self.world = str(self.get_parameter("world").value)
        if self.world not in WORLDS:
            raise ValueError(f"world must be one of {WORLDS}, got {self.world!r}")
        if self.world == "wind" and self.artifact_spec not in ("v2", "v3"):
            raise ValueError("world=wind needs a v2 or v3 policy with wind input")
        self.eye = HexEye(contract)
        self.runtime = PolicyRuntime(
            policy,
            contract,
            device,
            profiler_enabled=profiler_enabled,
            wind=self.world == "wind",
            artifact_spec=self.artifact_spec,
        )
        self.tracer = ControlTracer(self, wind=self.world == "wind")
        camera_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=2, reliability=ReliabilityPolicy.BEST_EFFORT
        )
        odor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=5, reliability=ReliabilityPolicy.BEST_EFFORT
        )
        command_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE
        )
        activity_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=2, reliability=ReliabilityPolicy.BEST_EFFORT
        )
        self.command_publisher = self.create_publisher(Twist, "/cmd_vel", command_qos)
        self.activity_publisher = self.create_publisher(
            NeuralActivity, "/fly/neural_activity", activity_qos
        )
        self.latency_publisher = self.create_publisher(
            Float64, "/fly/inference_latency_ms", odor_qos
        )
        self.camera_subscriptions = [
            self.create_subscription(
                Image, SENSOR_TOPICS[0], lambda msg: self.camera_callback(msg, 0), camera_qos
            ),
            self.create_subscription(
                Image, SENSOR_TOPICS[1], lambda msg: self.camera_callback(msg, 1), camera_qos
            ),
        ]
        self.odor_subscription = self.create_subscription(
            OdorReading, SENSOR_TOPICS[2], self.odor_callback, odor_qos
        )
        self.wind_subscription = (
            self.create_subscription(WindReading, WIND_TOPIC, self.wind_callback, odor_qos)
            if self.world == "wind"
            else None
        )
        self.reset_service = self.create_service(
            Trigger, "/connectome_policy_node/reset", self.reset_callback
        )
        phase = os.getenv("FLYTRACK_V3_PHASE_MS")
        wait = os.getenv("FLYTRACK_V3_SENSOR_WAIT_MS")
        self.barrier = None
        if wait is None:
            self.timer = control_timer(self, contract.control_dt, phase)
        else:
            if phase is not None:
                raise ValueError("cannot combine a phase offset with the sensor barrier")
            self.barrier = SampleBarrier(int(wait), contract)
            self.timer = self.create_timer(0.01, self.dispatch_if_ready)
        self.profiler = PolicyProfiler(
            profiler_enabled,
            profiler_output_path,
            metadata={"device": device, "control_dt_s": contract.control_dt},
        )
        if profiler_enabled:
            self.tracer.on_trace_state = self.profiler.record_trace_state
        self.last_activity_stamp = -float("inf")
        self.get_logger().info(
            f"Loaded {self.artifact_spec} {self.card['variant']} policy with "
            f"{self.card.get('trainable_parameters', 'unrecorded')} trainable parameters"
        )

    def dispatch_if_ready(self) -> None:
        if self.barrier is not None and self.barrier.ready(
            self.get_clock().now().nanoseconds, self.runtime.stamps
        ):
            self.control_callback()

    def camera_callback(self, message: Image, eye: int) -> None:
        received_ns = time.monotonic_ns()
        sensor = ("left", "right")[eye]
        profile = self.profiler.begin_sensor_callback(sensor, message.header, received_ns)
        accepted = False
        try:
            if (
                message.width != self.contract.camera_width
                or message.height != self.contract.camera_height
            ):
                raise ValueError("Image dimensions differ from sensor contract")
            decode_started_ns = time.monotonic_ns() if profile is not None else 0
            gray = image_to_grayscale(message)
            if profile is not None:
                self.profiler.span(profile, "image_decode", decode_started_ns, time.monotonic_ns())
            if not np.isfinite(gray).all():
                self.runtime.mark_missing(eye, stamp_seconds(message.header))
                return
            sample_started_ns = time.monotonic_ns() if profile is not None else 0
            values = self.eye.sample_image(gray, eye=eye, kernel=self.vision_kernel)
            if profile is not None:
                self.profiler.span(
                    profile, "hex_eye_sample", sample_started_ns, time.monotonic_ns()
                )
            update_started_ns = time.monotonic_ns() if profile is not None else 0
            accepted = self.runtime.update_vision(eye, values, stamp_seconds(message.header))
            if profile is not None:
                self.profiler.span(profile, "buffer_update", update_started_ns, time.monotonic_ns())
            if accepted:
                self.tracer.received(eye, message.header, received_ns)
        except (ValueError, TypeError) as error:
            self.runtime.mark_missing(eye, stamp_seconds(message.header))
            self.get_logger().warning(f"Rejected camera sample: {error}", throttle_duration_sec=5)
        finally:
            self.profiler.end_sensor_callback(profile, time.monotonic_ns(), accepted)
            self.dispatch_if_ready()

    def odor_callback(self, message: OdorReading) -> None:
        received_ns = time.monotonic_ns()
        profile = self.profiler.begin_sensor_callback("odor", message.header, received_ns)
        accepted = False
        try:
            update_started_ns = time.monotonic_ns() if profile is not None else 0
            accepted = self.runtime.update_odor(
                np.array([message.left, message.right], dtype=np.float32),
                stamp_seconds(message.header),
                valid=bool(message.valid),
            )
            if profile is not None:
                self.profiler.span(profile, "buffer_update", update_started_ns, time.monotonic_ns())
            if accepted:
                self.tracer.received(2, message.header, received_ns)
        finally:
            self.profiler.end_sensor_callback(profile, time.monotonic_ns(), accepted)
            self.dispatch_if_ready()

    def wind_callback(self, message: WindReading) -> None:
        received_ns = time.monotonic_ns()
        profile = self.profiler.begin_sensor_callback("wind", message.header, received_ns)
        accepted = False
        try:
            update_started_ns = time.monotonic_ns() if profile is not None else 0
            accepted = self.runtime.update_wind(
                np.array([message.left, message.right], dtype=np.float32),
                stamp_seconds(message.header),
                valid=bool(message.valid),
            )
            if profile is not None:
                self.profiler.span(profile, "buffer_update", update_started_ns, time.monotonic_ns())
            if accepted:
                self.tracer.received(3, message.header, received_ns)
        finally:
            self.profiler.end_sensor_callback(profile, time.monotonic_ns(), accepted)
            self.dispatch_if_ready()

    def reset_callback(
        self, request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        now = self.get_clock().now()
        if self.barrier is not None:
            self.barrier.reset(now.nanoseconds)
        self.runtime.reset(minimum_stamp=now.nanoseconds * 1e-9)
        discarded = self.tracer.reset()
        self.profiler.record_reset(
            now.to_msg(), time.monotonic_ns(), discarded_trace_sequences=discarded
        )
        self.last_activity_stamp = -float("inf")
        self.publish_stop()
        if AUDIT_COMMANDS:
            audit_event("reset", now.nanoseconds, dropped=discarded)
        response.success, response.message = True, "Policy state and sensor buffers reset"
        return response

    def control_callback(self) -> None:
        cpu_started = time.thread_time_ns() if AUDIT_COMMANDS else 0
        started_ns = time.monotonic_ns()
        profile_sequence = self.profiler.next_command_sequence()
        now = self.get_clock().now()
        seconds = now.nanoseconds * 1e-9
        try:
            command, activity, valid = self.runtime.tick(seconds)
        except (ValueError, RuntimeError) as error:
            self.runtime.reset(minimum_stamp=seconds)
            publish_started_ns = time.monotonic_ns()
            self.publish_stop()
            published_ns = time.monotonic_ns()
            if AUDIT_COMMANDS:
                audit_event("failure", now.nanoseconds, published_ns=published_ns)
            self.get_logger().error(f"Policy inference failed: {error}", throttle_duration_sec=5)
            self.profiler.record_command(
                command_sequence=profile_sequence,
                trace_sequence=None,
                trace_status="not_submitted",
                sim_stamp=now.to_msg(),
                callback_entry_ns=started_ns,
                callback_exit_ns=time.monotonic_ns(),
                publish_start_ns=publish_started_ns,
                publish_done_ns=published_ns,
                spans_ns={"tick_error": [started_ns, publish_started_ns]},
                samples=self.profiler.sensor_references(
                    self.runtime.stamps, self.tracer.latest, [False] * len(self.runtime.stamps)
                ),
                inference_performed=False,
                valid=[False] * len(self.runtime.stamps),
            )
            return
        message = Twist()
        message.linear.x, message.angular.z = float(command[0]), float(command[1])
        publish_started_ns = time.monotonic_ns()
        self.command_publisher.publish(message)
        published_ns = time.monotonic_ns()
        cpu_elapsed = time.thread_time_ns() - cpu_started if AUDIT_COMMANDS else 0
        traced = len(self.runtime.stamps)
        samples = self.profiler.sensor_references(
            self.runtime.stamps[:traced], self.tracer.latest, valid[:traced]
        )
        trace_sequence, trace_status = self.tracer.command(
            now.to_msg(),
            started_ns,
            published_ns,
            valid[:traced],
            self.runtime.stamps[:traced],
            self.runtime.last_inference_latency_ms is not None,
        )
        if AUDIT_COMMANDS:
            audit_event(
                "command",
                now.nanoseconds,
                sequence=trace_sequence,
                started_ns=started_ns,
                published_ns=published_ns,
                thread_cpu_ns=cpu_elapsed,
                armed=bool(self.runtime.armed),
                inference=self.runtime.last_inference_latency_ms is not None,
                valid=[bool(v) for v in valid],
                sensor_stamps_ns=[
                    round(t * 1e9) if math.isfinite(t) else None for t in self.runtime.stamps
                ],
                action=[message.linear.x, message.angular.z],
            )
        if self.runtime.last_inference_latency_ms is not None:
            latency_message = Float64()
            latency_message.data = self.runtime.last_inference_latency_ms
            self.latency_publisher.publish(latency_message)
        if seconds < self.last_activity_stamp:
            self.last_activity_stamp = -float("inf")
        if (
            activity is not None
            and seconds - self.last_activity_stamp >= 0.1 - 1e-6
            and self.activity_publisher.get_subscription_count()
        ):
            activity_message = NeuralActivity()
            activity_message.header.stamp = now.to_msg()
            activity_message.header.frame_id = "base_link"
            activity_message.node_ids = self.runtime.policy.node_ids.detach().cpu().tolist()
            activity_message.activity = activity.astype(np.float32).tolist()
            activity_message.variant = self.card["variant"]
            self.activity_publisher.publish(activity_message)
            self.last_activity_stamp = seconds
        self.profiler.record_command(
            command_sequence=profile_sequence,
            trace_sequence=trace_sequence,
            trace_status=trace_status,
            sim_stamp=now.to_msg(),
            callback_entry_ns=started_ns,
            callback_exit_ns=time.monotonic_ns(),
            publish_start_ns=publish_started_ns,
            publish_done_ns=published_ns,
            spans_ns=self.runtime.last_profile_spans_ns,
            samples=samples,
            inference_performed=self.runtime.last_inference_latency_ms is not None,
            valid=valid,
        )

    def publish_stop(self) -> None:
        self.command_publisher.publish(Twist())


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def main(args=None) -> None:
    # rclpy's own SIGINT handler shut the context down before the finally block,
    # so the zero command never left and Gazebo kept the last cmd_vel. Python
    # handles SIGINT/SIGTERM here instead; spin_once with a timeout returns to the
    # interpreter so the interrupt is raised while the context is still valid. One
    # executor for the whole run, as rclpy.spin() does: rclpy.spin_once(node) adds
    # and removes the node on every call.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGTERM, _interrupt)
    node = executor = None
    try:
        node = ConnectomePolicyNode()
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        while rclpy.ok():
            executor.spin_once(timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None and rclpy.ok():
            node.publish_stop()
            # Reliable QoS: let subscribers acknowledge before teardown.
            node.command_publisher.wait_for_all_acked(Duration(seconds=1.0))
        # Unlike the global executor, our own is not closed by rclpy.shutdown().
        if executor is not None:
            executor.shutdown()
        if node is not None:
            node.profiler.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
