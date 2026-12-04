"""任务二共用步骤：初始目标选择、观测关联、指数平滑与线性卡尔曼。"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lab.inputs import vehicle_case_files, vehicle_frames

# 皮卡片段选定、红车复验沿用的一组参数
PARAMS = {
    "alpha": 0.4,             # 指数平滑权重
    "sigma_a": 2000.0,        # 过程噪声：白加速度标准差，px/s^2
    "sigma_m": 3.0,           # 测量噪声标准差，px（皮卡选定组）
    "sigma_m_alt": 6.0,       # 对照组：标准差翻倍，R 变四倍
    "p0_pos": 25.0,           # P0 位置方差，px^2
    "p0_vel": 250000.0,       # P0 速度方差，(px/s)^2
    "tau": 0.5,               # 关联预测的指数减速时间常数，s
    "gate": 150.0,            # 关联门限，px
    "image_size": (1280, 720),
}


@dataclass(frozen=True)
class Observation:
    detection: object | None
    candidate_index: int | None

    @property
    def center(self):
        return None if self.detection is None else self.detection.center


def load_case(case, input_dir=None):
    """返回素材目录与逐帧记录；input_dir 用于验收复跑时替换输入。"""
    folder = Path(input_dir) if input_dir is not None else vehicle_case_files(case)
    return folder, vehicle_frames(case, folder)


def initial_target(case, frame, image_size):
    """从第 0 帧候选框中选定目标。

    A 选右半画面中面积最大的候选框（右侧深色皮卡）；
    B 选中心最接近画面中心的候选框（画面中部红车）。
    """
    if not frame.candidates:
        raise ValueError(f"片段 {case} 第 0 帧没有候选框")
    if case == "a":
        right = [c for c in frame.candidates if c.center[0] > image_size[0] / 2]
        return max(right, key=lambda c: (c.xyxy[2] - c.xyxy[0]) * (c.xyxy[3] - c.xyxy[1]))
    target = (image_size[0] / 2, image_size[1] / 2)
    return min(frame.candidates, key=lambda c: np.hypot(c.center[0] - target[0],
                                                        c.center[1] - target[1]))


def associate_observations(frames, case, params=PARAMS):
    """用独立于滤波的预测把候选框接成同一条观测序列。

    预测采用带指数减速的匀速外推：Δ = v·τ·(1−e^(−T/τ))。
    黑屏帧和关联失败的帧记为缺测；该序列供三种方法共用。
    """
    first = frames[0]
    chosen = initial_target(case, first, params["image_size"])
    observations = [Observation(None, None) for _ in frames]
    start = first.candidates.index(chosen)
    observations[0] = Observation(chosen, start)
    history = [(first.time_s, chosen.center)]

    for position, frame in enumerate(frames[1:], start=1):
        if frame.blackout or not frame.candidates:
            continue
        if len(history) >= 2:
            (t1, p1), (t2, p2) = history[-2], history[-1]
            vx = (p2[0] - p1[0]) / (t2 - t1)
            vy = (p2[1] - p1[1]) / (t2 - t1)
            gap = frame.time_s - t2
            decay = params["tau"] * (1.0 - np.exp(-gap / params["tau"]))
            predicted = (p2[0] + vx * decay, p2[1] + vy * decay)
        else:
            predicted = history[-1][1]
        index, candidate = min(
            enumerate(frame.candidates),
            key=lambda item: np.hypot(item[1].center[0] - predicted[0],
                                      item[1].center[1] - predicted[1]))
        distance = np.hypot(candidate.center[0] - predicted[0],
                            candidate.center[1] - predicted[1])
        if distance <= params["gate"]:
            observations[position] = Observation(candidate, index)
            history.append((frame.time_s, candidate.center))
    return observations


def process_noise(dt, sigma_a):
    """匀速模型的白加速度过程噪声。"""
    return sigma_a ** 2 * np.array([
        [dt ** 4 / 4, 0, dt ** 3 / 2, 0],
        [0, dt ** 4 / 4, 0, dt ** 3 / 2],
        [dt ** 3 / 2, 0, dt ** 2, 0],
        [0, dt ** 3 / 2, 0, dt ** 2],
    ], dtype=float)


def kalman(frames, observations, params, sigma_m):
    """线性匀速卡尔曼；返回每帧先验、后验和状态。"""
    count = len(frames)
    prior = np.full((count, 2), np.nan)
    posterior = np.full((count, 2), np.nan)
    status = ["missing"] * count

    state = np.array([*observations[0].center, 0.0, 0.0])
    covariance = np.diag([params["p0_pos"], params["p0_pos"],
                          params["p0_vel"], params["p0_vel"]]).astype(float)
    measurement_matrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=float)
    identity = np.eye(4)
    measurement_cov = np.eye(2) * sigma_m ** 2

    prior[0] = posterior[0] = state[:2]
    status[0] = "init"
    for position in range(1, count):
        dt = frames[position].time_s - frames[position - 1].time_s
        transition = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=float)
        state = transition @ state
        covariance = (transition @ covariance @ transition.T
                      + process_noise(dt, params["sigma_a"]))
        prior[position] = state[:2]
        if observations[position].detection is not None:
            measurement = np.array(observations[position].center)
            innovation_cov = measurement_matrix @ covariance @ measurement_matrix.T + measurement_cov
            gain = covariance @ measurement_matrix.T @ np.linalg.inv(innovation_cov)
            state = state + gain @ (measurement - measurement_matrix @ state)
            covariance = (identity - gain @ measurement_matrix) @ covariance
            posterior[position] = state[:2]
            status[position] = "corrected"
        else:
            posterior[position] = state[:2]
            status[position] = "predicted"
    return {"prior": prior, "posterior": posterior, "status": status}


def exponential_smoothing(frames, observations, alpha):
    """指数平滑；缺测帧保持上一次输出（只使用当前及以前的信息）。"""
    output = np.full((len(frames), 2), np.nan)
    smooth = None
    for position, frame in enumerate(frames):
        if observations[position].detection is not None:
            measured = np.array(observations[position].center)
            smooth = measured if smooth is None else alpha * measured + (1 - alpha) * smooth
        if smooth is not None:
            output[position] = smooth
    return output


def direct_outputs(observations):
    """逐帧直接输出；黑屏或关联失败处为缺测（NaN）。"""
    output = np.full((len(observations), 2), np.nan)
    for position, item in enumerate(observations):
        if item.detection is not None:
            output[position] = item.center
    return output


def segments(frames):
    """按黑屏把帧分成前、黑屏、后三段，返回 (名称, 起始, 结束)。"""
    blackout = [index for index, frame in enumerate(frames) if frame.blackout]
    if not blackout:
        return [("pre", 0, len(frames))]
    start, stop = blackout[0], blackout[-1] + 1
    return [("pre_blackout", 0, start),
            ("blackout", start, stop),
            ("post_blackout", stop, len(frames))]
