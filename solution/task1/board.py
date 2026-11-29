"""棋盘检测与位姿求解的共用步骤（任务一）。

角点统一按"印刷文字正向"编号：索引 = (行-1)*9 + (列-1)，行列均从 1 开始。
"""

import cv2
import numpy as np

PATTERN = (9, 6)
DETECT_FLAGS = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
CUBE_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def detect(frame):
    """返回按印刷方向重排的 54 个内角点，失败返回 None。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, PATTERN, flags=DETECT_FLAGS)
    if not found:
        return None
    # 本素材中检测器从画面右下角起编号，翻转行列后与印刷文字方向一致。
    return corners.reshape(PATTERN[1], PATTERN[0], 2)[::-1, ::-1].reshape(-1, 2).astype(np.float32)


def object_points(square_size):
    """印刷坐标系下的 54 个角点，x 向右、y 向下、z 垂直板面向里。"""
    cols, rows = np.meshgrid(np.arange(PATTERN[0]), np.arange(PATTERN[1]))
    points = np.stack([cols, rows, np.zeros_like(cols)], axis=-1)
    return points.astype(np.float32).reshape(-1, 3) * square_size


def solve_pose(corners, square_size, matrix, distortion):
    """PnP + LM 精化，返回 (rvec, tvec, 重投影 RMSE 像素)；失败返回 None。"""
    points = object_points(square_size)
    ok, rvec, tvec = cv2.solvePnP(
        points, corners, matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(points, corners, matrix, distortion, rvec, tvec)
    projected, _ = cv2.projectPoints(points, rvec, tvec, matrix, distortion)
    error = projected.reshape(-1, 2) - corners
    rmse = float(np.sqrt(np.mean(np.sum(error ** 2, axis=1))))
    return rvec, tvec, rmse


def pattern_center(square_size):
    """棋盘图案中心在印刷坐标系中的位置。"""
    return np.array([(PATTERN[0] - 1) / 2, (PATTERN[1] - 1) / 2, 0.0]) * square_size


def cube_vertices(square_size):
    """边长两格、底面固定于第 2/4 行与第 4/6 列内角点的立方体。"""
    base = np.array([[3, 1], [5, 1], [5, 3], [3, 3]], dtype=np.float64) * square_size
    base = np.c_[base, np.zeros(4)]
    top = base + np.array([0.0, 0.0, -2.0 * square_size])  # 可见侧为 -z
    return np.vstack([base, top])
