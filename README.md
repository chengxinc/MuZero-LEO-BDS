# MuZero-LEO-BDS-Positioning

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-green.svg)](https://www.python.org/)
[![PyTorch 1.10+](https://img.shields.io/badge/PyTorch-1.10%2B-ee4c2c.svg)](https://pytorch.org/)

Official PyTorch implementation of:

> **一种赋能智慧物流多式联运的北斗-低轨卫星互联网双系统协作自学习定位增强算法**  
> *A Dual-System Collaborative Self-Learning Positioning Augmentation Algorithm Empowering Smart Logistics Multimodal Transport with BeiDou-LEO Satellite Internet*  
> Journal of Chengdu University of Technology (Science & Technology Edition), 2025.

---

## Overview

本仓库提供北斗-低轨（LEO-BDS）混合星座协作自学习定位增强实验代码，包含：

- **混合星座与多源噪声仿真环境**：构建 8 颗 LEO（Walker Delta 4 轨道面 × 2 星，h = 1100 km）、3 颗 BDS-MEO（h = 21500 km）与 1 颗 BDS-GEO（h = 35786 km）混合星座，内置轨道相位动态摄动、接收机钟差与钟漂、以及 LEO/BDS 异构伪距噪声模型。
- **基于 MuZero 的协作定位模型**：通过卫星类型嵌入层（Embedding）融合 144 维多源观测特征，利用 `LSTMCell` 动态网络建模时序状态演化，结合 50 步连续动作蒙特卡洛树搜索（MCTS）、北斗占比加权策略损失与循环学习率（`CyclicLR`）实现高精度动态定位估计。
- **对比基线与消融模块**：内置 SAC、PPO、DDPG、WLS 对比实验，支持北斗卫星占比（`0%`–`50%`）消融分析、多随机种子评估、模型权重保存及实验结果可视化。

---

## Repository Structure

```text
MuZero-LEO-BDS-Positioning/
├── muzero_leo_bds_positioning.py   # 主实验脚本（星座环境 + MuZero/SAC/PPO/DDPG/WLS + 消融 + 可视化）
├── requirements.txt                # 依赖列表
├── README.md                       # 项目说明
├── LICENSE                         # MIT 许可证
└── .gitignore                      # Git 忽略规则
```

---

## Requirements

- Python >= 3.8
- PyTorch >= 1.10.0（推荐使用 CUDA GPU 加速）
- NumPy >= 1.21.0
- Matplotlib >= 3.5.0

```bash
pip install -r requirements.txt
```

---

## Usage

### 1. 运行四算法对比实验与北斗占比消融

```bash
python muzero_leo_bds_positioning.py --episodes 10000 --eval_every 250 --mcts_sims 50 --run_bds_ablation
```

### 2. 指定算法、多随机种子统计或保存模型权重

```bash
# 仅运行 MuZero 并保存权重
python muzero_leo_bds_positioning.py --algos MuZero --episodes 10000 --save_ckpt

# 多随机种子运行（自动输出均值与标准差）
python muzero_leo_bds_positioning.py --episodes 10000 --eval_every 250 --seeds 42 43 44 --save_ckpt

# 完整 100,000 轮训练配置
python muzero_leo_bds_positioning.py --episodes 100000 --eval_every 2000 --mcts_sims 50 --run_bds_ablation
```

### 3. 基于已有实验数据重新绘图

实验运行完成后，指标与图表默认输出至 `results/metrics.json` 和 `results/figures/`（包含 `constellation_3d.png`、`accuracy_comparison.png`、`convergence_curve.png`、`compute_cost.png`、`bds_ablation.png`）。如需单独重新出图：

```bash
python muzero_leo_bds_positioning.py --plot_only --out_dir results
```

### 主要命令行参数

| 参数 | 默认值 | 说明 |
| :--- | :---: | :--- |
| `--episodes` | `10000` | 每个算法的训练轮次 |
| `--eval_every` | `250` | 验证集评估间隔（100 历元动态快照） |
| `--mcts_sims` | `50` | MuZero 单步 MCTS 模拟次数 |
| `--algos` | `MuZero SAC PPO DDPG` | 参与实验的算法列表 |
| `--run_bds_ablation` | `False` | 开启北斗卫星占比（`0%, 16.7%, 33.3%, 50.0%`）消融实验 |
| `--seed` / `--seeds` | `42` | 单随机种子或多随机种子列表 |
| `--save_ckpt` | `False` | 保存模型权重至 `<out_dir>/checkpoints/` |
| `--out_dir` | `results` | 实验数据与图表输出目录 |
| `--plot_only` | `False` | 跳过训练，仅根据已有 `metrics.json` 生成图表 |

---

## License

This project is released under the [MIT License](LICENSE).
