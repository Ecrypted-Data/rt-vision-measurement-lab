"""任务一：用原片前 7 秒（0–167 帧）自选帧标定相机。

用法（仓库根目录）：
    python3 -m solution.task1.calibrate
输出：
    results/task1/calibration.npz   供回放脚本读取
    results/task1/calibration.txt   内参与选帧记录（可上传）
    results/task1/selection.csv     选帧明细
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from lab.inputs import BOARD_START, ROOT, board_frames
from solution.task1 import board

SQUARE_M = 0.020
IMAGE_SIZE = (640, 360)
CALIBRATION_FLAGS = cv2.CALIB_FIX_K3


def collect(frame_range):
    """逐帧检测，返回 (源帧号, 秒数, 角点) 列表。"""
    found = []
    for index, time_s, image in board_frames(*frame_range):
        corners = board.detect(image)
        if corners is not None:
            found.append((index, time_s, corners))
    return found


def frame_features(found, matrix, distortion, square_size):
    """用临时内参求每帧位姿，得到覆盖用的位置/尺度/倾角/残差。"""
    rows = []
    for index, time_s, corners in found:
        pose = board.solve_pose(corners, square_size, matrix, distortion)
        if pose is None:
            continue
        rvec, _, rmse = pose
        rotation, _ = cv2.Rodrigues(rvec)
        tilt = float(np.degrees(np.arccos(np.clip(abs(rotation[2, 2]), -1.0, 1.0))))
        grid = corners.reshape(board.PATTERN[1], board.PATTERN[0], 2)
        spacing = float(np.linalg.norm(np.diff(grid, axis=1), axis=2).mean())
        centroid = corners.mean(axis=0)
        rows.append({
            "frame": index, "time": time_s, "corners": corners,
            "cx": float(centroid[0]), "cy": float(centroid[1]),
            "spacing": spacing, "tilt": tilt, "rmse": rmse,
        })
    return rows


def pick_diverse(rows, count):
    """在标准化特征空间中做最远点采样，覆盖位置、尺度与倾角。"""
    features = np.array([
        [row["cx"], row["cy"], np.log(row["spacing"]), row["tilt"]] for row in rows
    ])
    features = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-9)
    seed = int(np.argmin(np.linalg.norm(features - np.median(features, axis=0), axis=1)))
    chosen = [seed]
    nearest = np.linalg.norm(features - features[seed], axis=1)
    while len(chosen) < min(count, len(rows)):
        index = int(np.argmax(nearest))
        chosen.append(index)
        nearest = np.minimum(nearest, np.linalg.norm(features - features[index], axis=1))
    return sorted(chosen)


def calibrate(found, square_size):
    """对给定帧做标定，返回 (rms, K, dist)。"""
    points = board.object_points(square_size)
    return cv2.calibrateCamera(
        [points] * len(found), [corners for _, _, corners in found],
        IMAGE_SIZE, None, None, flags=CALIBRATION_FLAGS)


def ranges(rows, key):
    values = [row[key] for row in rows]
    return min(values), max(values)


def write_outputs(out, pick, rms, matrix, distortion, coverage_all, coverage_pick):
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "calibration.npz", K=matrix, dist=distortion,
        image_size=np.array(IMAGE_SIZE), square_size_m=np.array(SQUARE_M))

    frames = ", ".join(str(row["frame"]) for row in pick)
    lines = [
        "棋盘格标定结果（原片前 7 秒，自选帧）",
        f"参与标定帧数: {len(pick)}；来源帧号: {frames}",
        f"标定重投影 RMS: {rms:.4f} px",
        f"图像尺寸 (width, height): {IMAGE_SIZE[0]}, {IMAGE_SIZE[1]}",
        f"格长 square_size_m: {SQUARE_M}",
        "相机矩阵 K:",
        np.array2string(matrix, precision=3, suppress_small=True),
        "畸变系数 dist [k1, k2, p1, p2, k3]:",
        np.array2string(distortion.ravel(), precision=5, suppress_small=True),
        "",
        "覆盖范围（全部可用帧 / 选中帧）:",
    ]
    for name, key, fmt in (
        ("角点中心 x", "cx", "px"), ("角点中心 y", "cy", "px"),
        ("相邻角点间距", "spacing", "px"), ("板面倾角", "tilt", "deg"),
    ):
        all_low, all_high = coverage_all[key]
        pick_low, pick_high = coverage_pick[key]
        lines.append(
            f"  {name}: {all_low:.2f} – {all_high:.2f} / "
            f"{pick_low:.2f} – {pick_high:.2f} {fmt}")
    (out / "calibration.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with (out / "selection.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["source_frame", "time_s", "centroid_x_px", "centroid_y_px",
                         "mean_spacing_px", "tilt_deg", "reprojection_rmse_px"])
        for row in pick:
            writer.writerow([
                row["frame"], f"{row['time']:.3f}", f"{row['cx']:.2f}", f"{row['cy']:.2f}",
                f"{row['spacing']:.2f}", f"{row['tilt']:.2f}", f"{row['rmse']:.3f}",
            ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=24, help="参与标定的帧数")
    parser.add_argument("--max-rmse", type=float, default=0.4,
                        help="特征阶段剔除重投影误差过大的帧（像素）")
    parser.add_argument("--out", type=Path, default=ROOT / "results/task1")
    args = parser.parse_args()

    found = collect((0, BOARD_START))
    if len(found) < args.count:
        raise SystemExit(f"只检出 {len(found)} 帧，少于要求的 {args.count} 帧")
    # 临时内参只用于计算选帧特征，抽 40 帧即可；对全部 168 帧做标定会慢一个数量级。
    spread = [found[round(k * (len(found) - 1) / 39)] for k in range(40)]
    provisional_rms, provisional_k, provisional_dist, *_ = calibrate(spread, SQUARE_M)
    features = frame_features(found, provisional_k, provisional_dist, SQUARE_M)
    usable = [row for row in features if row["rmse"] <= args.max_rmse]
    if len(usable) < args.count:
        raise SystemExit(f"可用帧只有 {len(usable)} 帧，少于要求的 {args.count} 帧")

    pick = [usable[index] for index in pick_diverse(usable, args.count)]
    pick.sort(key=lambda row: row["frame"])
    rms, matrix, distortion, *_ = calibrate(
        [(row["frame"], row["time"], row["corners"]) for row in pick], SQUARE_M)

    # 用正式内参重算选中帧的残差，写入记录
    for row in pick:
        pose = board.solve_pose(row["corners"], SQUARE_M, matrix, distortion)
        row["rmse"] = pose[2]

    coverage_all = {key: ranges(usable, key) for key in ("cx", "cy", "spacing", "tilt")}
    coverage_pick = {key: ranges(pick, key) for key in ("cx", "cy", "spacing", "tilt")}
    write_outputs(args.out, pick, rms, matrix, distortion, coverage_all, coverage_pick)

    print(f"检测成功 {len(found)}/{BOARD_START} 帧；临时标定 RMS {provisional_rms:.3f} px")
    print(f"选中 {len(pick)} 帧: {[row['frame'] for row in pick]}")
    print(f"正式标定 RMS {rms:.4f} px")
    print(f"K=\n{np.array2string(matrix, precision=3)}")
    print(f"dist={distortion.ravel().round(5).tolist()}")
    for name, key in (("x 像素", "cx"), ("y 像素", "cy"),
                      ("角点间距/px", "spacing"), ("倾角/deg", "tilt")):
        all_low, all_high = coverage_all[key]
        pick_low, pick_high = coverage_pick[key]
        print(f"  覆盖 {name}: 全部 {all_low:.2f} – {all_high:.2f}，"
              f"选中 {pick_low:.2f} – {pick_high:.2f}")
    print(f"输出目录: {args.out}")


if __name__ == "__main__":
    main()
