"""任务二：黑屏前后的车辆轨迹估计（A 右侧皮卡、B 中部红车）。

用法（仓库根目录）：
    python3 -m solution.task2.estimate
    python3 -m solution.task2.estimate --case b --input-dir work/task2_ext --out work/task2_ext_out
输出：
    results/task2/a_trajectory.png / b_trajectory.png
    results/task2/a_recover_020.png / b_recover_018.png
    results/task2/frame_results.csv
    results/task2/reference_errors.csv / valid_counts.csv
    results/task2/recovery_comparison.csv / parameters.csv
"""

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from lab.inputs import ROOT
from solution.task2 import common

TITLES = {
    "a": "Case A: dark pickup on the right (source 270-305)",
    "b": "Case B: red car in the middle (source 791-827)",
}
FRAME_HEADER = [
    "case", "frame", "source_frame", "time_s", "blackout",
    "observation_x_px", "observation_y_px",
    "direct_x_px", "direct_y_px",
    "ema_x_px", "ema_y_px",
    "kalman_x_px", "kalman_y_px", "kalman_status", "candidate_index",
]
REFERENCE_HEADER = [
    "case", "frame", "stage", "manual_x_px", "manual_y_px",
    "direct_error_px", "ema_error_px", "kalman_error_px",
]
RECOVERY_HEADER = [
    "setting", "case", "frame", "pred_x_px", "pred_y_px",
    "obs_x_px", "obs_y_px", "corrected_x_px", "corrected_y_px", "selected_for_b",
]


def read_manual(path):
    rows = {}
    with Path(path).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            rows.setdefault(row["case"], []).append({
                "frame": int(row["frame"]),
                "stage": row["stage"],
                "center": (float(row["manual_x_px"]), float(row["manual_y_px"])),
            })
    return rows


def point_text(point, digits=2):
    if point is None or not np.isfinite(point).all():
        return ["", ""]
    return [f"{point[0]:.{digits}f}", f"{point[1]:.{digits}f}"]


def pixel_error(point, reference):
    if point is None or not np.isfinite(point).all():
        return None
    return float(np.hypot(point[0] - reference[0], point[1] - reference[1]))


def recovery_index(frames, observations):
    blackout = [index for index, frame in enumerate(frames) if frame.blackout]
    start = blackout[-1] + 1 if blackout else 0
    for index in range(start, len(frames)):
        if observations[index].detection is not None:
            return index
    return None


def kalman_error_sum(kf, frames, manual):
    total = 0.0
    for item in manual:
        index = next(i for i, frame in enumerate(frames) if frame.index == item["frame"])
        error = pixel_error(kf["posterior"][index], item["center"])
        total += 0.0 if error is None else error
    return total


def write_frame_results(path, results):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FRAME_HEADER)
        for case, result in results.items():
            frames, obs = result["frames"], result["observations"]
            ema, kf = result["ema"], result["kf"]
            for index, frame in enumerate(frames):
                observed = obs[index].center
                writer.writerow([
                    case, frame.index, frame.source_index, f"{frame.time_s:.3f}",
                    int(frame.blackout),
                    *point_text(observed), *point_text(observed),
                    *point_text(ema[index]), *point_text(kf["posterior"][index]),
                    kf["status"][index],
                    "" if obs[index].candidate_index is None else obs[index].candidate_index,
                ])


def write_reference_errors(path, results, manual):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(REFERENCE_HEADER)
        for case, result in results.items():
            frames, obs = result["frames"], result["observations"]
            ema, kf = result["ema"], result["kf"]
            for item in manual[case]:
                index = next(i for i, frame in enumerate(frames) if frame.index == item["frame"])
                observed = obs[index].center
                direct = pixel_error(observed, item["center"])
                smoothed = pixel_error(ema[index], item["center"])
                filtered = pixel_error(kf["posterior"][index], item["center"])
                writer.writerow([
                    case, item["frame"], item["stage"],
                    f"{item['center'][0]:.1f}", f"{item['center'][1]:.1f}",
                    "" if direct is None else f"{direct:.2f}",
                    "" if smoothed is None else f"{smoothed:.2f}",
                    "" if filtered is None else f"{filtered:.2f}",
                ])


def write_valid_counts(path, results):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "segment", "frames", "direct_valid",
                         "ema_valid", "kalman_valid"])
        for case, result in results.items():
            frames = result["frames"]
            direct = result["direct"]
            ema, kf = result["ema"], result["kf"]
            for name, start, stop in common.segments(frames):
                count = stop - start
                writer.writerow([
                    case, name, count,
                    int(np.isfinite(direct[start:stop, 0]).sum()),
                    int(np.isfinite(ema[start:stop, 0]).sum()),
                    int(np.isfinite(kf["posterior"][start:stop, 0]).sum()),
                ])


def write_recovery_comparison(path, case, result_a):
    frames = result_a["frames"]
    observations = result_a["observations"]
    index = recovery_index(frames, observations)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(RECOVERY_HEADER)
        for setting, key, sigma in (
                (1, "setting1", common.PARAMS["sigma_m"]),
                (2, "setting2", common.PARAMS["sigma_m_alt"])):
            kf = result_a[key]
            writer.writerow([
                setting, case, frames[index].index,
                *point_text(kf["prior"][index]),
                *point_text(observations[index].center),
                *point_text(kf["posterior"][index]),
                int(result_a["sigma"] == sigma),
            ])


def write_parameters(path, sigma):
    rows = [
        ("alpha", "0.4", "", "指数平滑权重"),
        ("Q_sigma_a", "2000", "px/s^2", "白加速度标准差；Q(dt) 按匀速模型生成"),
        ("R_setting_1_sigma", "3", "px", "R = 9 I（皮卡组 1）"),
        ("R_setting_2_sigma", "6", "px", "R = 36 I（皮卡组 2）"),
        ("P0_position_var", "25", "px^2", "初始位置方差（5 px）"),
        ("P0_velocity_var", "250000", "(px/s)^2", "初始速度方差（500 px/s）"),
        ("tau_association", "0.5", "s", "关联外推的指数减速时间常数"),
        ("gate", "150", "px", "候选框关联门限"),
        ("selected_sigma_m", f"{sigma}", "px", "皮卡片段选定，红车复验沿用"),
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["parameter", "value", "unit", "note"])
        writer.writerows(rows)


def plot_case(case, result, manual, path):
    frames = result["frames"]
    obs, ema, kf = result["observations"], result["ema"], result["kf"]
    index = np.array([frame.index for frame in frames])
    observed = np.array([(np.nan, np.nan) if item.detection is None else item.center
                         for item in obs], dtype=float)
    predicted = np.array([status == "predicted" for status in kf["status"]])
    blackout = np.array([frame.blackout for frame in frames])
    blackout_frames = index[blackout]
    references = {item["frame"]: item["center"] for item in manual[case]}

    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.25, 1, 1]})

    axis = axes[0]
    axis.plot(observed[:, 0], observed[:, 1], "o", color="black", ms=3,
              label="observation / direct")
    axis.plot(ema[:, 0], ema[:, 1], "-", color="tab:blue", lw=1.2, label="EMA")
    for position in range(1, len(frames)):
        style = ("--", "tab:orange", 2.0) if predicted[position] else ("-", "tab:red", 1.5)
        axis.plot(kf["posterior"][position - 1:position + 1, 0],
                  kf["posterior"][position - 1:position + 1, 1],
                  style[0], color=style[1], lw=style[2], zorder=3)
    if blackout.any():
        axis.plot(kf["posterior"][blackout, 0], kf["posterior"][blackout, 1],
                  color="tab:orange", alpha=0.22, lw=10, solid_capstyle="round",
                  zorder=0)
    if references:
        axis.plot([value[0] for value in references.values()],
                  [value[1] for value in references.values()],
                  "x", color="magenta", ms=8, label="manual center")
    for frame_index, center in references.items():
        axis.annotate(str(frame_index), center, textcoords="offset points",
                      xytext=(5, -10), fontsize=7, color="magenta")
    axis.set_title("image plane trajectory")
    axis.set_xlabel("x (px)")
    axis.set_ylabel("y (px)")
    axis.invert_yaxis()
    axis.grid(alpha=0.3)
    handles = [
        Line2D([], [], marker="o", color="black", lw=0, ms=4,
               label="observation / direct"),
        Line2D([], [], color="tab:blue", lw=1.2, label="EMA"),
        Line2D([], [], color="tab:red", lw=1.5, label="Kalman (corrected)"),
        Line2D([], [], color="tab:orange", lw=2, ls="--",
               label="Kalman (pure prediction)"),
        Line2D([], [], color="tab:orange", alpha=0.3, lw=8, label="blackout window"),
    ]
    if references:
        handles.append(Line2D([], [], marker="x", color="magenta", lw=0, ms=8,
                              label="manual center"))
    axis.legend(handles=handles, fontsize=6.3, loc="best")

    for position, (values, label) in enumerate((
            (np.c_[observed[:, 0], ema[:, 0], kf["posterior"][:, 0]], "x (px)"),
            (np.c_[observed[:, 1], ema[:, 1], kf["posterior"][:, 1]], "y (px)"))):
        axis = axes[position + 1]
        if blackout.any():
            axis.axvspan(blackout_frames.min() - 0.5, blackout_frames.max() + 0.5,
                         color="0.85", zorder=0)
            axis.text(blackout_frames.mean(), 0.97, "blackout: no observation",
                      transform=axis.get_xaxis_transform(), ha="center", va="top",
                      fontsize=7, color="0.35")
        axis.plot(index, values[:, 0], "o", color="black", ms=3)
        axis.plot(index, values[:, 1], "-", color="tab:blue", lw=1.2)
        for step in range(1, len(frames)):
            style = ("--", "tab:orange", 2.0) if predicted[step] else ("-", "tab:red", 1.5)
            axis.plot(index[step - 1:step + 1], values[step - 1:step + 1, 2],
                      style[0], color=style[1], lw=style[2], zorder=3)
        axis.plot(index[predicted], values[predicted, 2], "o", mfc="none",
                  mec="tab:orange", ms=5, zorder=4)
        for frame_index in references:
            axis.axvline(frame_index, color="magenta", ls=":", lw=0.9)
            axis.annotate(str(frame_index), (frame_index, 0.98),
                          xycoords=("data", "axes fraction"), ha="center",
                          va="top", fontsize=7, color="magenta")
        axis.set_title(label + " vs frame")
        axis.set_xlabel("clip frame")
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
        if position == 0:
            time_handles = [
                Line2D([], [], marker="o", color="black", lw=0, ms=4,
                       label="observation"),
                Line2D([], [], color="tab:blue", lw=1.2, label="EMA"),
                Line2D([], [], color="tab:red", lw=1.5, label="Kalman (corrected)"),
                Line2D([], [], color="tab:orange", lw=2, ls="--",
                       label="Kalman (pure prediction)"),
            ]
            axis.legend(handles=time_handles, fontsize=6.3, loc="best")
    axes[2].invert_yaxis()

    figure.suptitle(
        f"{TITLES[case]}  |  alpha={common.PARAMS['alpha']}, "
        f"sigma_a={common.PARAMS['sigma_a']:.0f} px/s^2, "
        f"sigma_m={result['sigma']:.0f} px, "
        f"P0=diag(25,25,250000,250000)", fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=170)
    plt.close(figure)


def draw_label(image, text, origin, color):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                color, 1, cv2.LINE_AA)


def recovery_screenshot(case, folder, result, path):
    frames, obs, kf = result["frames"], result["observations"], result["kf"]
    index = recovery_index(frames, obs)
    if index is None or obs[index].detection is None:
        print(f"{case}: 黑屏后没有成功关联的观测，跳过恢复截图")
        return None
    video = cv2.VideoCapture(str(Path(folder) / f"{case}_clean.mp4"))
    image = None
    for _ in range(index + 1):
        ok, image = video.read()
        if not ok:
            image = None
            break
    video.release()
    if image is None:
        print(f"{case}: 无法读取清晰视频，跳过恢复截图")
        return None

    box = obs[index].detection
    x1, y1, x2, y2 = (int(round(value)) for value in box.xyxy)
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cx, cy = box.center
    cv2.circle(image, (int(round(cx)), int(round(cy))), 4, (0, 255, 0), -1)
    prior = kf["prior"][index]
    cv2.drawMarker(image, (int(round(prior[0])), int(round(prior[1]))),
                   (0, 165, 255), cv2.MARKER_CROSS, 22, 2)
    frame = frames[index]
    draw_label(image, f"{case.upper()} clip frame {frame.index} | source "
                      f"{frame.source_index} | {frame.time_s:.2f} s", (8, 28), (0, 255, 255))
    draw_label(image, f"reassociated candidate #{obs[index].candidate_index} "
                      f"obs=({cx:.1f},{cy:.1f}) pred=({prior[0]:.1f},{prior[1]:.1f})",
               (8, 56), (0, 255, 0))
    cv2.imwrite(str(path), image)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("both", "a", "b"), default="both")
    parser.add_argument("--input-dir", type=Path, default=None,
                        help="替换 work/vehicle_inputs 的输入目录（验收复跑用）")
    parser.add_argument("--out", type=Path, default=ROOT / "results/task2")
    parser.add_argument("--manual-centers", type=Path,
                        default=ROOT / "solution/task2/manual_centers.csv")
    parser.add_argument("--sigma-m", type=float, default=common.PARAMS["sigma_m"],
                        help="只跑 B 时使用的测量噪声标准差")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manual = read_manual(args.manual_centers)

    cases = ["a", "b"] if args.case == "both" else [args.case]
    results, kf_alt_a = {}, None
    chosen_sigma = args.sigma_m

    for case in cases:
        folder, frames = common.load_case(case, args.input_dir)
        observations = common.associate_observations(frames, case)
        smoothed = common.exponential_smoothing(
            frames, observations, common.PARAMS["alpha"])
        direct = common.direct_outputs(observations)
        if case == "a":
            kf_setting1 = common.kalman(frames, observations, common.PARAMS,
                                        common.PARAMS["sigma_m"])
            kf_setting2 = common.kalman(frames, observations, common.PARAMS,
                                        common.PARAMS["sigma_m_alt"])
            error_main = kalman_error_sum(kf_setting1, frames, manual[case])
            error_alt = kalman_error_sum(kf_setting2, frames, manual[case])
            chosen_sigma = (common.PARAMS["sigma_m"] if error_main <= error_alt
                            else common.PARAMS["sigma_m_alt"])
            kf = kf_setting1 if chosen_sigma == common.PARAMS["sigma_m"] else kf_setting2
            kf_alt_a = {"setting1": kf_setting1, "setting2": kf_setting2,
                        "frames": frames, "observations": observations,
                        "sigma": chosen_sigma}
            print(f"皮卡两组卡尔曼参考帧误差和：setting1={error_main:.2f}px，"
                  f"setting2={error_alt:.2f}px -> 选 setting"
                  f"{1 if chosen_sigma == common.PARAMS['sigma_m'] else 2}")
        else:
            kf = common.kalman(frames, observations, common.PARAMS, chosen_sigma)
        results[case] = {
            "folder": folder, "frames": frames, "observations": observations,
            "ema": smoothed, "direct": direct, "kf": kf, "sigma": chosen_sigma,
        }

    write_frame_results(args.out / "frame_results.csv", results)
    write_reference_errors(args.out / "reference_errors.csv", results, manual)
    write_valid_counts(args.out / "valid_counts.csv", results)
    write_parameters(args.out / "parameters.csv", chosen_sigma)
    shutil.copyfile(args.manual_centers, args.out / "manual_centers.csv")
    if "a" in results:
        write_recovery_comparison(args.out / "recovery_comparison.csv", "a", kf_alt_a)

    shots = {}
    for case, result in results.items():
        plot_case(case, result, manual, args.out / f"{case}_trajectory.png")
        index = recovery_index(result["frames"], result["observations"])
        if index is not None:
            image = recovery_screenshot(case, result["folder"], result,
                                        args.out / f"{case}_recover_{index:03d}.png")
            if image is not None:
                shots[case] = image
    if len(shots) == 2:
        cv2.imwrite(str(args.out / "recovery_pair.png"),
                    np.hstack([shots["a"], shots["b"]]))

    print(f"选定测量噪声标准差 sigma_m={chosen_sigma:.1f} px，"
          f"红车复验沿用该设置")
    for case, result in results.items():
        frames = result["frames"]
        index = recovery_index(frames, result["observations"])
        recovery = "none" if index is None else frames[index].index
        print(f"{case.upper()}：{len(frames)} 帧，黑屏 "
              f"{[frame.index for frame in frames if frame.blackout]}，"
              f"恢复帧 {recovery}")
    print(f"输出目录: {args.out}")


if __name__ == "__main__":
    main()
