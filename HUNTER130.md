# Hunter130 训练与评估

Hunter130 使用 25 个关节、14 个跟踪部位，双手跟踪到腕部滚转连杆。配置文件为 [configs/hunter130.yaml](configs/hunter130.yaml)。训练和评估都通过 MuJoCo-Warp 直接加载 [Hunter130 MJCF](data/hunter130_description/hunter130.xml)，控制频率为 50 Hz，每次控制执行 4 个 5 ms 物理子步。

## 环境

从 `mimic_now` 根目录执行。以下命令适用于 Linux、支持 CUDA 13、FP8 和 BF16 的 NVIDIA 显卡，以及带 C/C++ 编译器的环境。Hunter130 依赖与 G1 的 Isaac Lab 环境分开安装。如果已为 G1 创建 `.venv`，请给 Hunter130 使用独立目录。

```bash
uv venv --python 3.13 .venv-hunter
uv pip install --python .venv-hunter/bin/python -r requirements.hunter130.txt
source .venv-hunter/bin/activate
```

## 参考动作库

训练默认读取 `data/hunter130_50hz/` 中已准备好的 50 Hz 动作库。该目录由本地提供，Git 不跟踪其中的数据。

- `library.json` 记录 `robot: hunter130`、25 个关节的名称和顺序、帧率、总帧数及各动作的名称和帧数。
- `states.npy` 为每帧 68 个 float32，依次保存骨盆位置、旋转矩阵、世界坐标系下的线速度与角速度、关节角度和关节速度。
- `categories.json` 提供采样用的分类信息，动作顺序需与 `library.json` 一致。

如使用其他目录，在 YAML 中指定 `motion_dir`，程序默认读取同一目录里的 `categories.json`。

## 训练

```bash
python scripts/train.py --config configs/hunter130.yaml \
  --run-dir runs/hunter130_seed0 --cache-dir runs/hunter_cache \
  --seed 0 --max-wall-seconds 900 --evaluate
```

Hunter130 共使用 4096 个并行环境，其中 3840 个用于训练采样，256 个用于局部搜索。其余训练参数沿用上游默认值，包括 FP8 和 32 步预测时域。首次执行包含 Torch、Triton 和 Warp 编译时间。前 250 次迭代只训练世界模型。短时验证时，请检查 `train_log.csv` 中 250 次迭代之后的策略和价值损失。再次训练需要新的 `--run-dir`，可以复用缓存目录。

`final.pt` 和 `final_live.pt` 分别保存交付策略和实时策略。自动评估写入 `final_evaluation.json`。也可以选择部分动作单独评估。

```bash
python scripts/evaluate.py --robot hunter130 \
  --checkpoint runs/hunter130_seed0/final.pt \
  --motion-dir data/hunter130_50hz --limit 3 \
  --output runs/hunter130_seed0/first_three.json
```

新权重记录机器人名称和关节顺序。评估时可省略 `--robot`，程序会从权重读取并校验维度。旧版权重视为 G1，仓库自带的 G1 策略无法直接控制 Hunter130。仿真评估的失败判据沿用原版，骨盆高度误差超过 0.25 m 或姿态矩阵的 Rzz 误差超过 0.8。以上流程仅用于仿真。

## 碰撞与驱动

- 原始 XML 和 26 个 STL 保留了全部碰撞网格、脚底接触属性和自碰撞排除对。仿真加载时去掉纯显示几何和未使用的传感器，加入地面和位置驱动。训练随机化摩擦、躯干质心和关节偏置，评估按 MimicNow 设置摩擦系数为 1，关闭噪声和随机化。
- 力矩上限、刚度、阻尼、转子惯量和动作缩放来自 [motors.json](data/hunter130_description/motors.json)。动作先验按各关节的实际阻尼和刚度计算。
- 两个距离网络使用原始碰撞网格计算的 MuJoCo 距离拟合。它们用于初始双腿间距调整和策略在世界模型中的碰撞惩罚。仿真步进始终使用原始碰撞网格。权重来源和重拟合方法见[资产说明](data/hunter130_description/README.md)。

## 回归测试

```bash
uv pip install pytest
python -m pytest -q tests/test_hunter130.py
```

测试覆盖原始网格与排除对、驱动参数、正向运动学、动作库读取、训练参数一致性、策略镜像、世界模型梯度、GPU 重置与步进、旧版 G1 权重加载。GPU 测试在没有 CUDA 时自动跳过。
