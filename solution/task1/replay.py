"""任务一：离线回放指定源帧区间，叠加立方体并显示测距。

默认回放源帧 168–431（7.0 s 起、18.0 s 前），输出帧号从 0 开始。
用法（仓库根目录，需先运行 calibrate）：
    python3 -m solution.task1.replay
    python3 -m solution.task1.replay --start 168 --stop 432
输出：
    results/task1/replay_168_432.mp4
    results/task1/frame_0180.png / frame_0420.png / acceptance_pair.png
    results/task1/measurements.csv
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from lab.inputs import BOARD_START, BOARD_STOP, ROOT, board_frames, load_calibration
from solution.task1 import board

CHECK_FRAMES = (180, 420)  # 7.5 s 与 17.5 s 验收帧
SCALE_FRAME = 420
SCALE_SQUARE_M = 0.040
MEASUREMENT_HEADER = [
    "source_frame", "time_s", "square_size_mm", "optical_depth_m",
    "straight_distance_m", "distance_minus_depth_m", "reprojection_rmse_px",
]


def measure(corners, square_size, matrix, distortion):
    pose = board.solve_pose(corners, square_size, matrix, distortion)
    if pose is None:
        return None
    rvec, tvec, rmse = pose
    rotation, _ = cv2.Rodrigues(rvec)
    center_camera = rotation @ board.pattern_center(square_size) + tvec.ravel()
    depth = float(center_camera[2])
    distance = float(np.linalg.norm(center_camera))
    return {
        "rvec": rvec, "tvec": tvec, "rmse": rmse,
        "depth": depth, "distance": distance, "difference": distance - depth,
    }


def draw_label(image, text, origin, color):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                color, 1, cv2.LINE_AA)


def draw_cube(image, pose, square_size, matrix, distortion):
    projected, _ = cv2.projectPoints(
        board.cube_vertices(square_size), pose["rvec"], pose["tvec"], matrix, distortion)
    points = np.round(projected.reshape(-1, 2)).astype(int)
    for start, end in board.CUBE_EDGES:
        cv2.line(image, tuple(points[start]), tuple(points[end]),
                 (0, 255, 0), 2, cv2.LINE_AA)


def write_measurements(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(MEASUREMENT_HEADER)
        for row in rows:
            writer.writerow(row)


def rows_for_frame(source_frame, time_s, corners, square_m, matrix, distortion):
    result = measure(corners, square_m, matrix, distortion)
    if result is None:
        raise RuntimeError(f"源帧 {source_frame} 位姿求解失败，无法写入测距表")
    return [
        source_frame, f"{time_s:.1f}", f"{square_m * 1000:.0f}",
        f"{result['depth']:.4f}", f"{result['distance']:.4f}",
        f"{result['difference']:.4f}", f"{result['rmse']:.3f}",
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=BOARD_START)
    parser.add_argument("--stop", type=int, default=BOARD_STOP)
    parser.add_argument("--calibration", type=Path,
                        default=ROOT / "results/task1/calibration.npz")
    parser.add_argument("--out", type=Path, default=None,
                        help="输出目录；默认写入 results/task1，非默认区间写入 work/")
    parser.add_argument("--scale-frame", type=int, default=SCALE_FRAME)
    parser.add_argument("--scale-square-m", type=float, default=SCALE_SQUARE_M)
    args = parser.parse_args()
    if args.stop <= args.start:
        raise SystemExit("--stop 必须大于 --start")

    calibration = load_calibration(args.calibration)
    matrix, distortion = calibration.matrix, calibration.distortion
    square = calibration.square_size_m
    default_range = (args.start, args.stop) == (BOARD_START, BOARD_STOP)
    out = args.out or (
        ROOT / "results/task1" if default_range
        else ROOT / f"work/task1_rerun_{args.start}_{args.stop}")
    out.mkdir(parents=True, exist_ok=True)

    video_path = out / f"replay_{args.start}_{args.stop}.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, calibration.image_size)
    if not writer.isOpened():
        raise SystemExit(f"无法创建视频 {video_path}")

    invalid, screenshots, corners_by_frame = [], {}, {}
    expected = 0
    for play_index, (source_frame, time_s, image) in enumerate(
            board_frames(args.start, args.stop)):
        expected += 1
        corners = board.detect(image)
        pose = None if corners is None else measure(
            corners, square, matrix, distortion)
        if pose is None:
            invalid.append(source_frame)
            draw_label(image, f"pose invalid: source {source_frame}",
                       (8, 24), (0, 0, 255))
        else:
            draw_cube(image, pose, square, matrix, distortion)
            draw_label(image, f"distance {pose['distance'] * 1000:.1f} mm",
                       (8, 24), (0, 255, 255))
            draw_label(image,
                       f"frame {play_index:03d} | source {source_frame} | {time_s:.2f} s",
                       (8, 46), (255, 255, 0))
        if corners is not None and (
                source_frame in CHECK_FRAMES or source_frame == args.scale_frame):
            corners_by_frame[source_frame] = (corners, time_s)
        if source_frame in CHECK_FRAMES:
            screenshots[source_frame] = image.copy()
        writer.write(image)
    writer.release()

    for source_frame in CHECK_FRAMES:
        if source_frame in screenshots:
            cv2.imwrite(str(out / f"frame_{source_frame:04d}.png"),
                        screenshots[source_frame])
    if len(screenshots) == len(CHECK_FRAMES):
        left, right = (screenshots[frame] for frame in CHECK_FRAMES)
        cv2.imwrite(str(out / "acceptance_pair.png"), np.hstack([left, right]))

    rows = []
    for source_frame in CHECK_FRAMES:
        if source_frame in corners_by_frame:
            corners, time_s = corners_by_frame[source_frame]
            rows.append(rows_for_frame(
                source_frame, time_s, corners, square, matrix, distortion))
    if args.scale_frame in corners_by_frame:
        corners, time_s = corners_by_frame[args.scale_frame]
        rows.append(rows_for_frame(args.scale_frame, time_s, corners,
                                   args.scale_square_m, matrix, distortion))
    if rows:
        write_measurements(out / "measurements.csv", rows)

    reader = cv2.VideoCapture(str(video_path))
    decoded = 0
    while True:
        ok, frame = reader.read()
        if not ok:
            break
        if frame.shape[:2] != (calibration.image_size[1], calibration.image_size[0]):
            raise RuntimeError("输出视频尺寸与标定图像尺寸不一致")
        decoded += 1
    reader.release()
    if decoded != expected:
        raise RuntimeError(f"输出视频 {decoded} 帧，预期 {expected} 帧")

    print(f"回放源帧 {args.start}–{args.stop - 1}，共 {expected} 帧；"
          f"其中位姿无效 {len(invalid)} 帧 {invalid}")
    print(f"视频: {video_path}（{video_path.stat().st_size / 1e6:.2f} MB，"
          f"{decoded} 帧，24 fps）")
    if rows:
        print("测距表（光轴深度 / 直线距离 / 差值 单位 m，RMSE 单位 px）:")
        for row in rows:
            print("  " + ", ".join(str(value) for value in row))
    else:
        print("当前区间不含验收帧，未写测距表；results/task1 中的提交文件保持不变。")
    print(f"输出目录: {out}")


if __name__ == "__main__":
    main()
