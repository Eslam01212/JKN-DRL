
#!/usr/bin/env python3
import math, time, re, resource, subprocess
import numpy as np
import torch
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan, Image, Imu, NavSatFix
from stable_baselines3 import PPO
from nets_student2 import StudentExtractor
from rclpy.qos import qos_profile_sensor_data

GOAL = (9.0, 9.0)
MODEL = "PPO_student_best.zip"
H, W = 120, 160
V_MAX, W_MAX = 0.8, 1.8
SAFE = 0.30
FRAME_STEP = 0.5
FRAME_MAX_TURN = math.radians(20)

STATS_LOG = "/tmp/jkn_tegrastats.log"


def wrap(a):
    while a > math.pi: a -= 2.0 * math.pi
    while a < -math.pi: a += 2.0 * math.pi
    return a


def quat_to_rpy(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    roll = math.atan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = math.asin(max(-1.0, min(1.0, 2*(w*z - x*y))))
    yaw = math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return roll, pitch, yaw


def resample(a, n):
    a = np.asarray(a, np.float32)
    if len(a) == n: return a
    return a[np.linspace(0, len(a) - 1, n).astype(np.int32)]


def load_model_inference(path):
    old = torch.optim.Optimizer.load_state_dict

    def safe_load(self, state_dict):
        try:
            return old(self, state_dict)
        except ValueError as e:
            print("Ignoring optimizer state for inference:", e)
            return None

    torch.optim.Optimizer.load_state_dict = safe_load
    try:
        return PPO.load(path, device="cpu")
    finally:
        torch.optim.Optimizer.load_state_dict = old


# Read mean Jetson hardware metrics from tegrastats.
def read_jetson_stats(path):
    data = {
        "cpu": [], "gpu": [],
        "cpu_freq": [], "gpu_freq": [],
        "temp": [], "power": []
    }

    try:
        with open(path, "r") as f:
            for line in f:

                # CPU utilization (%) and frequency (MHz).
                m = re.search(r"CPU \[([^\]]+)\]", line)
                if m:
                    cores = re.findall(r"(\d+)%@(\d+)", m.group(1))
                    if cores:
                        data["cpu"].append(
                            np.mean([float(x) for x, _ in cores])
                        )
                        data["cpu_freq"].append(
                            np.mean([float(x) for _, x in cores])
                        )

                # GPU utilization and frequency, when reported.
                m = re.search(
                    r"GR3D_FREQ\s+(\d+)%(?:@(\d+))?", line
                )
                if m:
                    data["gpu"].append(float(m.group(1)))
                    if m.group(2):
                        data["gpu_freq"].append(float(m.group(2)))

                # CPU temperature (Celsius).
                m = re.search(r"\bcpu@([\d.]+)C", line, re.I)
                if m:
                    data["temp"].append(float(m.group(1)))

                # Jetson VDD_IN instantaneous power (mW).
                m = re.search(r"\bVDD_IN\s+(\d+)mW/", line)
                if m:
                    data["power"].append(float(m.group(1)) / 1000.0)

    except OSError:
        pass

    result = {
        k: float(np.mean(v)) if v else float("nan")
        for k, v in data.items()
    }
    result["temp_peak"] = (
        float(np.max(data["temp"]))
        if data["temp"] else float("nan")
    )
    result["samples"] = len(data["power"])
    return result


class Run(Node):
    def __init__(self):
        super().__init__("real_goal_x4_y0")
        self.set_parameters([
            Parameter("use_sim_time", Parameter.Type.BOOL, False)
        ])

        self.cmd_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        self.create_subscription(
            LaserScan, "/scan", self.cb_scan, 10
        )
        self.create_subscription(
            Image, "/oak/stereo/image_raw", self.cb_depth, 10
        )
        self.create_subscription(
            Odometry, "/odom", self.cb_odom, 10
        )
        self.create_subscription(
            NavSatFix, "/fix", self.cb_fix, qos_profile_sensor_data
        )
        self.create_subscription(
            Imu, "/imu/data", self.cb_imu, 10
        )

        self.scan = self.depth = None
        self.x = self.y = self.yaw = 0.0
        self.roll = self.pitch = self.v = self.w = 0.0
        self.rmax = 3.5

        self.lat0 = self.lon0 = self.yaw0 = None
        self.gps_last_e = self.gps_last_n = self.gps_last_yaw = None
        self.head_c = self.head_s = 0.0
        self.gps_heading0 = None
        self.collide_count = 0

    def stop(self):
        self.cmd_pub.publish(Twist())

    def cb_scan(self, msg):
        r = np.asarray(msg.ranges, np.float32)
        self.rmax = min(float(msg.range_max), 3.5)

        if msg.angle_increment:
            r = np.roll(
                r,
                int(round((math.pi / 2.0) / float(msg.angle_increment)))
            )

        r = np.nan_to_num(
            r, nan=self.rmax, posinf=self.rmax, neginf=self.rmax
        )
        self.scan = np.clip(r, float(msg.range_min), self.rmax)

        front90 = (
            np.r_[self.scan[:45], self.scan[-45:]]
            if len(self.scan) >= 90 else self.scan
        )

        if float(np.min(front90)) < SAFE:
            self.collide_count += 1
        else:
            self.collide_count = 0

    def cb_depth(self, msg):
        if msg.encoding == "16UC1":
            dt, scale = np.uint16, 0.001
        elif msg.encoding == "32FC1":
            dt, scale = np.float32, 1.0
        else:
            return

        cols = msg.step // np.dtype(dt).itemsize
        d = np.frombuffer(
            msg.data, dtype=dt
        ).reshape(msg.height, cols)[:, :msg.width]

        self.depth = d.astype(np.float32) * scale

    def cb_fix(self, msg):
        if msg.status.status < 0:
            return

        if self.lat0 is None:
            self.lat0, self.lon0 = msg.latitude, msg.longitude

        east = (
            6378137.0
            * math.radians(msg.longitude - self.lon0)
            * math.cos(math.radians(self.lat0))
        )
        north = (
            6378137.0
            * math.radians(msg.latitude - self.lat0)
        )

        if self.yaw0 is None:
            return

        if self.gps_last_e is None:
            self.gps_last_e = east
            self.gps_last_n = north
            self.gps_last_yaw = self.yaw
            return

        de = east - self.gps_last_e
        dn = north - self.gps_last_n
        d = math.hypot(de, dn)

        if d >= FRAME_STEP:
            dyaw = wrap(self.yaw - self.gps_last_yaw)

            if abs(dyaw) <= FRAME_MAX_TURN:
                sample = wrap(
                    math.atan2(dn, de)
                    - wrap(self.gps_last_yaw + 0.5 * dyaw)
                )
                self.head_c += d * math.cos(sample)
                self.head_s += d * math.sin(sample)
                self.gps_heading0 = math.atan2(
                    self.head_s, self.head_c
                )

            self.gps_last_e = east
            self.gps_last_n = north
            self.gps_last_yaw = self.yaw

        if self.gps_heading0 is None:
            return

        c = math.cos(self.gps_heading0)
        s = math.sin(self.gps_heading0)

        self.x = c * east + s * north
        self.y = -s * east + c * north

    def cb_odom(self, msg):
        self.v = float(np.hypot(
            msg.twist.twist.linear.x,
            msg.twist.twist.linear.y
        ))

        if self.v < 1e-4:
            self.v = 0.0

        self.w = float(msg.twist.twist.angular.z)

    def cb_imu(self, msg):
        self.roll, self.pitch, yaw = quat_to_rpy(msg.orientation)

        if self.yaw0 is None:
            self.yaw0 = yaw

        self.yaw = wrap(yaw - self.yaw0)

    def obs(self):
        if self.depth is None:
            depth = np.zeros((1, H, W), np.float32)
        else:
            d = self.depth.copy()
            d[(~np.isfinite(d)) | (d <= 0.0)] = 5.0
            d = np.clip(d, 0.0, 5.0)

            yy = np.linspace(
                0, d.shape[0] - 1, H
            ).astype(np.int32)
            xx = np.linspace(
                0, d.shape[1] - 1, W
            ).astype(np.int32)

            depth = (
                (d[yy][:, xx] / 5.0) * 2.0 - 1.0
            )[None].astype(np.float32)

        if self.scan is None:
            lidar = np.zeros(180, np.float32)
            min_scan = self.rmax
        else:
            s = self.scan

            front180 = (
                np.r_[s[:90], s[-90:]]
                if len(s) >= 180 else s
            )
            front90 = (
                np.r_[s[:45], s[-45:]]
                if len(s) >= 90 else s
            )

            min_scan = float(np.min(front90))
            lidar = resample(
                np.clip(front180, 0.0, self.rmax), 180
            )
            lidar = (
                (lidar / max(self.rmax, 1e-3)) * 2.0 - 1.0
            ).astype(np.float32)

        dx = GOAL[0] - self.x
        dy = GOAL[1] - self.y
        dist = math.hypot(dx, dy)
        hdiff = wrap(math.atan2(dy, dx) - self.yaw)

        prop = np.array([
            2.0 * min(dist / 10.0, 1.0) - 1.0,
            hdiff / math.pi,
            self.roll / math.pi,
            self.pitch / math.pi,
            np.clip(self.v / V_MAX, -1.0, 1.0),
            np.clip(self.w / W_MAX, -1.0, 1.0),
        ], np.float32)

        return {
            "depth": depth,
            "lidar": lidar,
            "prop": prop
        }, dist, min_scan, hdiff


# ------------------------------------------------------------
# MAIN: Original navigation + additional Jetson measurements
# ------------------------------------------------------------

rclpy.init()
node = Run()
model = load_model_inference(MODEL)

# Original model parameter memory.
mu = sum(
    x.numel() * x.element_size()
    for x in [
        *model.policy.parameters(),
        *model.policy.buffers()
    ]
) / 2**20

tilts = []
times = []
control_times = []

monitor = None


def stop_monitor():
    if monitor is not None and monitor.poll() is None:
        monitor.terminate()
        try:
            monitor.wait(timeout=3)
        except subprocess.TimeoutExpired:
            monitor.kill()
            monitor.wait()


try:
    node.stop()

    for _ in range(30):
        rclpy.spin_once(node, timeout_sec=0.1)

    # Warm-up: exclude 30 predictions from measurements.
    warm_obs = node.obs()[0]
    for _ in range(30):
        model.predict(warm_obs, deterministic=True)

    # Start tegrastats inside Docker.
    open(STATS_LOG, "w").close()

    try:
        monitor = subprocess.Popen(
            [
                "tegrastats",
                "--interval", "500",
                "--logfile", STATS_LOG
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    except FileNotFoundError:
        print("Warning: tegrastats not found.")

    trial_start = time.perf_counter()

    while rclpy.ok():
        loop_start = time.perf_counter()

        obs, dist, min_scan, hdiff = node.obs()
        tilts.append(math.hypot(node.roll, node.pitch))

        reason = None

        if dist < 0.5:
            reason = "reached"
        elif node.collide_count >= 3:
            reason = "collide"
        elif (
            abs(node.roll) > math.radians(30)
            or abs(node.pitch) > math.radians(30)
        ):
            reason = "tilt"

        # Print all metrics only when the robot stops.
        if reason:
            trial_end = time.perf_counter()

            node.stop()
            stop_monitor()

            stats = read_jetson_stats(STATS_LOG)

            tm = (
                math.degrees(float(np.mean(tilts)))
                if tilts else 0.0
            )
            it = (
                1000.0 * float(np.mean(times))
                if times else 0.0
            )
            ctl = (
                1000.0 * float(np.mean(control_times))
                if control_times else 0.0
            )

            peak_ram = (
                resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss / 1024.0
            )

            duration = trial_end - trial_start
            steps = len(control_times)

            energy_step = (
                stats["power"] * duration / steps
                if steps > 0 else float("nan")
            )

            print(
                f"\nreason={reason},"
                f"TM={tm:.3f}deg,"
                f"MU={mu:.3f}MB,"
                f"IT={it:.3f}ms,"
                f"CTL={ctl:.3f}ms,"
                f"RAMpeak={peak_ram:.2f}MB,"
                f"CPU={stats['cpu']:.2f}%,"
                f"GPU={stats['gpu']:.2f}%,"
                f"CPUfreq={stats['cpu_freq']:.0f}MHz,"
                f"GPUfreq={stats['gpu_freq']:.0f}MHz,"
                f"CPUtemp={stats['temp']:.2f}C,"
                f"CPUtempPeak={stats['temp_peak']:.2f}C,"
                f"JetsonPower={stats['power']:.3f}W,"
                f"JetsonEnergy={energy_step:.3f}J/step,"
                f"Steps={steps},"
                f"Duration={duration:.2f}s,"
                f"PowerSamples={stats['samples']}"
            )
            break

        # Policy inference time (IT).
        t0 = time.perf_counter()
        action, _ = model.predict(
            obs, deterministic=True
        )
        times.append(time.perf_counter() - t0)

        cmd = Twist()
        cmd.linear.x = (
            V_MAX * (float(action[0]) + 1.0) / 2.0
        )
        cmd.angular.z = W_MAX * float(action[1])

        node.cmd_pub.publish(cmd)

        # Observation-to-command latency (CTL).
        control_times.append(
            time.perf_counter() - loop_start
        )

        print(
            f"x={node.x:.2f}, y={node.y:.2f}, "
            f"dist={dist:.2f}, "
            f"hdiff={math.degrees(hdiff):.1f}"
        )

        # Preserve the original 10 Hz control loop.
        deadline = loop_start + 0.1

        while rclpy.ok():
            remaining = deadline - time.perf_counter()
            if remaining <= 0.0:
                break

            rclpy.spin_once(
                node,
                timeout_sec=min(0.005, remaining)
            )

finally:
    stop_monitor()
    node.stop()
    node.destroy_node()
    rclpy.shutdown()
