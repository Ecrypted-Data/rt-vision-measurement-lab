# RT 视觉测量与状态估计

本节的两项任务共用这个仓库。任务一用实拍棋盘格视频自行标定，再叠加立方体并测距，任务二在车流片段中估计指定车辆的轨迹。

## 开始练习

1. 用你的 GitHub 账号打开仓库并 Fork，再在 WSL Ubuntu 中克隆自己的 Fork。
2. 进入仓库根目录，按下方说明检查素材。
3. 按[《开发管理》](https://gcnhkq914dqv.feishu.cn/wiki/Joxswv4PziPcdCkVL0McQKnhnAg)创建工作分支。

已有能运行 OpenCV、NumPy 和 Matplotlib 的 Python 环境可以继续使用。

```bash
python3 -c "import cv2, numpy, matplotlib"
python3 -m lab.check_inputs
```

缺少依赖时，可以用项目虚拟环境安装。WSL Ubuntu 若提示缺少 `ensurepip`，先安装 `python3-venv`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lab.check_inputs
```

检查通过时，可读取任务一的前 168 帧标定素材和 264 帧回放片段，并能解包、读取任务二两个片段及其各 8 帧连续黑屏。检查命令验证素材与读取入口。

## 任务与素材

- [飞书《视觉测量与状态估计》](https://gcnhkq914dqv.feishu.cn/wiki/Jyb1we3zQiWfZlk3G8ucBJgFnbg)可先阅读原理和实拍示范，从「三、培训任务」开始动手。
- [任务一及测量记录模板](task1/)
- [任务二及验收记录模板](task2/)
- [素材清单](assets/)和[素材读取模块](lab/inputs.py)

运行产物可放在本地的 `work/`。在你自己的 README 中说明使用的输入、复跑命令和结果。需提交的文件可放到 `results/` 或给出评审人可直接访问的链接。两项任务可共用一个工作分支。工作分支和结果在飞书文章所链接的本节作业验收问卷提交。

## 我的实现与复跑入口

以下为本人提交的代码与结果；老师的素材、任务书和模板未改动。

### 任务一：棋盘格标定与立方体回放

- 说明、选帧依据与逐项填写草稿：[`solution/task1/README.md`](solution/task1/README.md)
- 复跑（仓库根目录）：

  ```bash
  python3 -m solution.task1.calibrate   # 标定，约 20 秒
  python3 -m solution.task1.replay      # 回放，约 30 秒
  ```

- 产物：`results/task1/`（标定参数与选帧记录、264 帧回放视频、7.5 s / 17.5 s 截图、测距与尺度对照表）。

### 任务二：黑屏前后的车辆轨迹估计

- 说明、参数与逐项填写草稿：[`solution/task2/README.md`](solution/task2/README.md)
- 复跑（仓库根目录）：

  ```bash
  python3 -m solution.task2.estimate    # 两段轨迹与误差表，约 2 秒
  ```

- 产物：`results/task2/`（两段轨迹对照图、两张恢复首帧截图、逐帧表、参考帧误差与有效帧数、恢复帧参数对照、参数表）。
