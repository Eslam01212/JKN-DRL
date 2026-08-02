# env_utils.py

import math
import numpy as np
import cv2


def quat_to_rpy(qx, qy, qz, qw):
    """Quaternion → roll, pitch, yaw (ROS convention)."""
    sinr_cosp = 2 * (qw * qx + qy * qz)
    cosr_cosp = 1 - 2 * (qx * qx + qy * qz)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2 * (qw * qy - qz * qx)
    if abs(sinp) >= 1:
        pitch = math.copysign(math.pi / 2, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= math.pi * 2.0
    while a < -math.pi:
        a += math.pi * 2.0
    return a

def depth_image_norm(depth, h: int, w: int) -> np.ndarray:
    if depth is None:
        return np.zeros((1, h, w), dtype=np.float32)

    d = depth.astype(np.float32)

    # treat invalid/<=0 as FAR (5m) so it becomes +1 after normalization
    invalid = (~np.isfinite(d)) | (d <= 0.0)
    d[invalid] = 5.0

    d = np.clip(d, 0.0, 5.0)

    if d.shape != (h, w):
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_AREA)

    d_norm = (d / 5.0) * 2.0 - 1.0
    return d_norm[np.newaxis, :, :]


def show_depth_pair(depth_obs_clean: np.ndarray,
                    depth_obs_corrupt: np.ndarray,
                    win: str = "depth clean | corrupt") -> None:
    """
    Visualize (1,H,W) depth in [-1,1] side-by-side using OpenCV.

    Convention:
      - near (-1) -> white
      - far (+1)  -> black
      - invalid/outliers/NaN/Inf are assumed to already be mapped to FAR (+1)
    """
    if depth_obs_clean is None or depth_obs_corrupt is None:
        return

    a = np.nan_to_num(depth_obs_clean[0].astype(np.float32), nan=1.0, posinf=1.0, neginf=1.0)
    b = np.nan_to_num(depth_obs_corrupt[0].astype(np.float32), nan=1.0, posinf=1.0, neginf=1.0)

    a = np.clip(a, -1.0, 1.0)
    b = np.clip(b, -1.0, 1.0)

    # [-1,1] -> [0,255], then invert so near=white, far=black
    a8 = 255 - ((a + 1.0) * 127.5).astype(np.uint8)
    b8 = 255 - ((b + 1.0) * 127.5).astype(np.uint8)

    cv2.imshow(win, np.concatenate([a8, b8], axis=1))
    cv2.waitKey(1)

"""
def sample_depth_aug(rng: np.random.RandomState) -> dict:
    return dict(
        # Depth corruption - much stronger
        p_dropout=float(rng.uniform(0.15, 0.45)),
        noise_std=float(rng.uniform(0.05, 0.20)),
        scale=float(rng.uniform(0.70, 1.30)),
        bias=float(rng.uniform(-0.18, 0.18)),
        speckle_std=float(rng.uniform(0.10, 0.45)),
        blur_ks=int(rng.choice([0, 7, 9, 11, 13, 15, 17, 19, 21])),
        quant=float(rng.choice([0.0, 1/8, 1/4, 1/2, 1.0])),
        p_rowdrop=float(rng.uniform(0.08, 0.35)),
        p_coldrop=float(rng.uniform(0.05, 0.25)),
        p_saltpep=float(rng.uniform(0.06, 0.25)),
        shift_frac=float(rng.uniform(0.02, 0.15)),
        gamma=float(rng.uniform(0.30, 3.00)),
        p_blur2=float(rng.uniform(0.40, 0.90)),
        occl_rects=int(rng.choice([1, 2, 3, 4, 5])),

        # LiDAR corruption - much stronger
        lidar_noise_std=float(rng.uniform(0.03, 0.15)),
        lidar_dropout=float(rng.uniform(0.10, 0.40)),
        lidar_outlier=float(rng.uniform(0.05, 0.18)),
        lidar_bias=float(rng.uniform(-0.15, 0.15)),

        # Proprioception corruption - much stronger
        prop_noise_std=float(rng.uniform(0.03, 0.12)),
        prop_bias=float(rng.uniform(-0.10, 0.10)),
    )
"""
def sample_depth_aug(rng: np.random.RandomState) -> dict:
    return dict(
        # -------------------------
        # Depth corruption: small / moderate
        # -------------------------
        # Depth corruption - much stronger
        p_dropout=float(rng.uniform(0.15, 0.45)),
        noise_std=float(rng.uniform(0.05, 0.20)),
        scale=float(rng.uniform(0.70, 1.30)),
        bias=float(rng.uniform(-0.18, 0.18)),
        speckle_std=float(rng.uniform(0.10, 0.45)),
        blur_ks=int(rng.choice([0, 7, 9, 11, 13, 15, 17, 19, 21])),
        quant=float(rng.choice([0.0, 1/8, 1/4, 1/2, 1.0])),
        p_rowdrop=float(rng.uniform(0.08, 0.35)),
        p_coldrop=float(rng.uniform(0.05, 0.25)),
        p_saltpep=float(rng.uniform(0.06, 0.25)),
        shift_frac=float(rng.uniform(0.02, 0.15)),
        gamma=float(rng.uniform(0.30, 3.00)),
        p_blur2=float(rng.uniform(0.40, 0.90)),
        occl_rects=int(rng.choice([1, 2, 3, 4, 5])),

        # LiDAR corruption - much stronger
        lidar_noise_std=float(rng.uniform(0.03, 0.15)),
        lidar_dropout=float(rng.uniform(0.10, 0.40)),
        lidar_outlier=float(rng.uniform(0.05, 0.18)),
        lidar_bias=float(rng.uniform(-0.15, 0.15)),
        # Proprioception corruption: very small
        # distance, heading, roll, pitch, velocity, angular velocity
        # -------------------------
        prop_noise_std=float(rng.uniform(0.00, 0.025)),
        prop_bias=float(rng.uniform(-0.02, 0.02)),
    )

def augment_depth_norm(depth_norm: np.ndarray, params: dict, rng: np.random.RandomState) -> np.ndarray:
    """
    depth_norm: (1,h,w) in [-1,1] (your format).
    Returns same shape/range.
    """
    if depth_norm is None:
        return None

    d = depth_norm.astype(np.float32).copy()
    assert d.ndim == 3 and d.shape[0] == 1, f"Expected (1,h,w), got {d.shape}"

    x = d[0]  # (H,W)
    H, W = x.shape

    # --- helper: safe get (keeps backward compatibility if key missing)
    def g(key, default):
        return params[key] if key in params else default

    # 1) bias + scale (systematic)
    x = x * float(g("scale", 1.0)) + float(g("bias", 0.0))

    # 2) non-linear response (gamma curve) in [-1,1]
    gamma = float(g("gamma", 1.0))
    if abs(gamma - 1.0) > 1e-6:
        # map [-1,1] -> [0,1], apply gamma, map back
        u = (x + 1.0) * 0.5
        u = np.clip(u, 0.0, 1.0)
        u = np.power(u, gamma).astype(np.float32)
        x = u * 2.0 - 1.0

    # 3) gaussian additive noise
    ns = float(g("noise_std", 0.0))
    if ns > 0:
        x += rng.normal(0.0, ns, size=x.shape).astype(np.float32)

    # 4) speckle multiplicative noise (strong for depth sensors)
    sp = float(g("speckle_std", 0.0))
    if sp > 0:
        x = x * (1.0 + rng.normal(0.0, sp, size=x.shape).astype(np.float32))

    # 5) random shift (misalignment)
    sf = float(g("shift_frac", 0.0))
    if sf > 0:
        max_dx = max(1, int(sf * W))
        max_dy = max(1, int(sf * H))
        dx = int(rng.randint(-max_dx, max_dx + 1))
        dy = int(rng.randint(-max_dy, max_dy + 1))
        x = np.roll(x, shift=(dy, dx), axis=(0, 1))
        # rolled-in pixels become invalid
        if dy > 0: x[:dy, :] = 1.0
        if dy < 0: x[dy:, :] = 1.0
        if dx > 0: x[:, :dx] = 1.0
        if dx < 0: x[:, dx:] = 1.0

    # 6) dropout holes (pixel-wise) -> invalid = -1
    p = float(g("p_dropout", 0.0))
    if p > 0:
        m = rng.rand(H, W) < p
        x[m] = 1.0

    # 7) row/col dropouts (line failures)
    pr = float(g("p_rowdrop", 0.0))
    if pr > 0:
        rows = rng.rand(H) < pr
        if np.any(rows):
            x[rows, :] = 1.0

    pc = float(g("p_coldrop", 0.0))
    if pc > 0:
        cols = rng.rand(W) < pc
        if np.any(cols):
            x[:, cols] = 1.0

    # 8) block occlusions (rectangles) -> invalid = -1
    occl_rects = int(g("occl_rects", 0))
    for _ in range(occl_rects):
        h = int(rng.uniform(0.05, 0.35) * H)  # allow larger than before
        w = int(rng.uniform(0.05, 0.35) * W)
        y0 = int(rng.uniform(0, max(1, H - h)))
        x0 = int(rng.uniform(0, max(1, W - w)))
        x[y0:y0 + h, x0:x0 + w] = 1.0

    # 9) salt & pepper (some become invalid -1, some become saturated +1)
    psp = float(g("p_saltpep", 0.0))
    if psp > 0:
        m = rng.rand(H, W) < psp
        if np.any(m):
            # 50/50 pepper(-1) vs salt(+1)
            salt = rng.rand(H, W) < 0.5
            x[m & salt] = 1.0
            x[m & (~salt)] = 1.0

    # 10) blur (and sometimes an extra blur pass)
    k = int(g("blur_ks", 0))
    if k and k >= 3:
        x = cv2.GaussianBlur(x, (k, k), 0)
        if rng.rand() < float(g("p_blur2", 0.0)):
            # second pass with smaller kernel (adds stronger smoothing variability)
            k2 = max(3, k - 2)
            if k2 % 2 == 0:
                k2 += 1
            x = cv2.GaussianBlur(x, (k2, k2), 0)

    # 11) quantization (banding)
    q = float(g("quant", 0.0))
    if q and q > 0:
        x = np.round(x / q) * q

    # 12) clamp back to valid range
    x = np.clip(x, -1.0, 1.0)

    d[0] = x
    return d

def augment_lidar_norm(lidar_norm: np.ndarray, params: dict, rng: np.random.RandomState) -> np.ndarray:
    """
    Corrupt normalized LiDAR in [-1, 1].
    In your normalization: -1 = very close, +1 = max range/far.
    """
    if lidar_norm is None:
        return None

    x = lidar_norm.astype(np.float32).copy()

    noise_std = float(params.get("lidar_noise_std", 0.0))
    dropout_p = float(params.get("lidar_dropout", 0.0))
    outlier_p = float(params.get("lidar_outlier", 0.0))
    bias = float(params.get("lidar_bias", 0.0))

    # small episode-wise bias + Gaussian noise
    x = x + bias

    if noise_std > 0:
        x = x + rng.normal(0.0, noise_std, size=x.shape).astype(np.float32)

    # dropout beams -> no return / far reading
    if dropout_p > 0:
        m = rng.rand(*x.shape) < dropout_p
        x[m] = 1.0

    # sparse outlier beams
    if outlier_p > 0:
        m = rng.rand(*x.shape) < outlier_p
        x[m] = rng.uniform(-1.0, 1.0, size=np.count_nonzero(m)).astype(np.float32)

    return np.clip(x, -1.0, 1.0).astype(np.float32)


def augment_prop_norm(prop_norm: np.ndarray, params: dict, rng: np.random.RandomState) -> np.ndarray:
    """
    Corrupt normalized proprioceptive vector in [-1, 1].
    """
    if prop_norm is None:
        return None

    x = prop_norm.astype(np.float32).copy()

    noise_std = float(params.get("prop_noise_std", 0.0))
    bias = float(params.get("prop_bias", 0.0))

    x = x + bias

    if noise_std > 0:
        x = x + rng.normal(0.0, noise_std, size=x.shape).astype(np.float32)

    return np.clip(x, -1.0, 1.0).astype(np.float32)


def lidar_full_norm(scan, lidar_size: int, rmin: float, rmax: float) -> np.ndarray:
    """
    Normalize LiDAR scan to length lidar_size in [-1,1].
    If scan is None, return zeros (neutral).
    """
    if scan is None:
        return np.zeros(lidar_size, dtype=np.float32)

    arr = np.array(scan, dtype=np.float32)
    if len(arr) == lidar_size:
        s = arr
    else:
        idx = np.linspace(0, len(arr) - 1, lidar_size).astype(int)
        s = arr[idx]

    s = np.clip(s, rmin, rmax)
    max_range = max(rmax, 1e-3)

    # 0..max_range → 0..1 → -1..1
    s_norm01 = s / max_range
    s_norm = s_norm01 * 2.0 - 1.0

    return s_norm.astype(np.float32)



def goal_feats(x: float, y: float, yaw: float,
               goal_x: float, goal_y: float):
    dx = goal_x - x
    dy = goal_y - y
    dist = math.hypot(dx, dy)
    head_to_goal = math.atan2(dy, dx)
    hdiff = wrap_angle(head_to_goal - yaw)
    return hdiff, dist

def locomotion_feats(
    dist: float,
    hdiff: float,
    roll: float,
    pitch: float,
    v_meas: float,
    ang_vel: float,
    dist_norm: float,
    v_max: float,
    w_max: float,
) -> np.ndarray:
    """
    [d, ψ, φ, θ, v, ω] with simple normalization.
    """
    d_norm01 = min(dist / dist_norm, 1.0)
    d_norm = 2.0 * d_norm01 - 1.0  # now in [-1,1]
    psi_norm = hdiff / math.pi
    phi_norm = roll / math.pi
    theta_norm = pitch / math.pi
    v_norm = np.clip(v_meas / max(v_max, 1e-3), -1.0, 1.0)
    w_norm = np.clip(ang_vel / max(w_max, 1e-3), -1.0, 1.0)

    return np.array(
        [d_norm, psi_norm, phi_norm, theta_norm, v_norm, w_norm],
        dtype=np.float32,
    )


def compute_reward(
    hdiff: float,
    prev_dist: float,
    dist: float,
    roll: float,
    pitch: float,
    min_scan: float,
    prev_min_scan: float,
    step_i: int,
    max_steps: int,
    max_safe: float,
):
    import math
    import numpy as np

    done = False
    trunc = False

    # -----------------------------
    # Weights
    # -----------------------------
    alpha_p = 10.0   # progress
    alpha_i = 0.1   # inclination penalty
    alpha_h = 0.1   # heading penalty
    alpha_c = 0.1   # clearance shaping over full range
    alpha_e = 0.1   # escape shaping over full range

    # -----------------------------
    # Terminal thresholds / rewards
    # -----------------------------
    goal_radius = 0.50
    safe_tilt = math.radians(30.0)

    Rg = 100.0
    Ro = -10.0
    Rs = -10.0

    lidar_max = 3.5

    # -----------------------------
    # 1) Progress reward
    # -----------------------------
    if step_i > 1:
        delta_d = float(prev_dist - dist)
        delta_d = float(np.clip(delta_d, -0.05, 0.05))
    else:
        delta_d = 0.0
    r_progress = alpha_p * delta_d

    # -----------------------------
    # 2) Inclination penalty
    # -----------------------------
    r_incl = -alpha_i * (abs(roll) + abs(pitch))

    # -----------------------------
    # 3) Heading penalty
    # -----------------------------
    r_heading = -alpha_h * abs(hdiff)

    # -----------------------------
    # 4) Clearance shaping over full scan range
    # close -> negative, far -> positive
    # -----------------------------
    min_scan_clip = float(np.clip(min_scan, 0.0, lidar_max))
    c_t = 2.0 * (min_scan_clip / lidar_max) - 1.0
    r_clearance = alpha_c * c_t

    # -----------------------------
    # 5) Escape shaping over full scan range
    # getting farther from obstacles -> positive
    # getting closer to obstacles -> negative
    # -----------------------------
    prev_min_scan_clip = float(np.clip(prev_min_scan, 0.0, lidar_max))
    dmin = float(np.clip(min_scan_clip - prev_min_scan_clip, -0.10, 0.10))
    e_t = dmin / 0.10
    r_escape = alpha_e * e_t

    # -----------------------------
    # Total shaped reward
    # -----------------------------
    r = r_progress + r_incl + r_heading + r_clearance + r_escape

    """print(
        f"r_progress: {r_progress:.3f}, "
        f"r_incl: {r_incl:.3f}, "
        f"r_heading: {r_heading:.3f}, "
        f"r_clearance: {r_clearance:.3f}, "
        f"r_escape: {r_escape:.3f}, "
        f"prev_min_scan: {prev_min_scan_clip:.3f}, "
        f"min_scan: {min_scan_clip:.3f}"
    )"""

    # -----------------------------
    # Terminal conditions
    # -----------------------------
    if dist < goal_radius:
        r += Rg
        print("OK")
        done = True

    elif (prev_min_scan < max_safe) and (min_scan < max_safe):
        r += Ro
        print("Collision")
        done = True

    elif (abs(roll) > safe_tilt) or (abs(pitch) > safe_tilt):
        r += Rs
        print("Tilt")
        done = True

    if step_i >= max_steps:
        print("Steps")
        trunc = True

    return float(r), done, trunc
