# SUSTech Robotics Assignment · G1 地形感知行走

基于 [Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab) 的机器人课程作业。在 Isaac Lab 中用 PPO 训练 Unitree G1（29 自由度）跟踪前进、侧移和转向指令。实验关注两个问题：策略能否利用高程图感知脚下的地面？从平地换到台阶和坡面后，速度跟踪还稳不稳？

**当前分支是 `complex_terrain`。** 这里是复杂地形的初版实验。提交记录提到策略在较复杂地形上表现欠佳，仓库中没有配套的定量评测结果。

## 选分支和任务

| 分支 | 任务 ID | 实际地形 | 策略输入高程图 |
| --- | --- | --- | --- |
| [flat_terrain](https://github.com/zhongzhengli13/SUSTech-Robotics-Assignment/tree/flat_terrain) | `Unitree-G1-29dof-Velocity` | 平地 | 否 |
| [flat_terrain](https://github.com/zhongzhengli13/SUSTech-Robotics-Assignment/tree/flat_terrain) | `Unitree-G1-29dof-Velocity-Rough` | 平地 | 是 |
| [complex_terrain](https://github.com/zhongzhengli13/SUSTech-Robotics-Assignment/tree/complex_terrain) | `Unitree-G1-29dof-Velocity-Rough` | 正反台阶、随机方块、起伏地面、上下坡 | 是 |

两个分支共用任务名。**只有切到 `complex_terrain` 并选择 `-Rough`，才会生成复杂地形。** 普通速度任务在两个分支上都用平地。

[复杂地形配置](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/rough_env_cfg.py) 启用了 `BEGINNER_ROUGH_TERRAINS_CFG`，台阶高 2–8 cm，随机方块高 2–6 cm。这个分支还调整了[速度课程](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/curriculums.py)，根据跟踪表现扩大或缩小指令范围，并增加了转向速度课程。

两个分支的 Rough 任务都按扫描到的地面估计机身相对高度，低于 0.74 m 时施加惩罚。要让机器人按指令主动蹲下或站起，见独立的 mjlab 项目 [AdaptiveHeightLocomotion](https://github.com/zhongzhengli13/AdaptiveHeightLocomotion)。

## 运行实验

### 1. 安装与模型路径

仓库原始环境为 Isaac Sim 5.1.0、Isaac Lab 2.3.0 和 RSL-RL。先激活装好这些依赖的 Conda 环境。以下命令在 Isaac Lab 源码目录外执行。

```bash
git clone --branch complex_terrain https://github.com/zhongzhengli13/SUSTech-Robotics-Assignment.git
cd SUSTech-Robotics-Assignment
python -m pip install -e source/unitree_rl_lab argcomplete prettytable
python scripts/list_envs.py
```

任务列表应包含上表中的两个 G1 速度任务。启动仿真前，下载 [Unitree 模型库](https://huggingface.co/datasets/unitreerobotics/unitree_model/tree/main)，保留目录结构。将 [unitree.py](source/unitree_rl_lab/unitree_rl_lab/assets/robots/unitree.py) 顶部的 `UNITREE_MODEL_DIR` 改为本机模型库的绝对路径，确认该目录下有以下文件。

```text
G1/29dof/usd/g1_29dof_rev_1_0/g1_29dof_rev_1_0.usd
```

当前 G1 配置默认加载 USD。切换分支时，先保存本地修改，并检查新分支的模型路径。

### 2. 训练

在仓库根目录执行。先用 64 个环境和 2 轮迭代检查能否启动，再按显存调整并行环境数。

```bash
TASK=Unitree-G1-29dof-Velocity-Rough
python scripts/rsl_rl/train.py --headless --task "$TASK" \
  --num_envs 64 --max_iterations 2 --run_name complex_terrain_check
```

正式训练示例。要训练平地基线，将 `TASK` 改为 `Unitree-G1-29dof-Velocity`。

```bash
python scripts/rsl_rl/train.py --headless --task "$TASK" \
  --num_envs 4096 --run_name complex_terrain
```

两个分支的 Rough 任务共用 `logs/rsl_rl/unitree_g1_29dof_velocity_rough/`。训练命令用分支名标记实验，方便回看时找到对应的模型和 `params/` 配置。

### 3. 回放与导出

将示例路径替换为本次训练生成的 `model_*.pt`，使用训练时的分支和任务。回放脚本会在权重旁的 `exported/` 下导出 `policy.pt` 和 `policy.onnx`。

```bash
python scripts/rsl_rl/play.py --task Unitree-G1-29dof-Velocity-Rough \
  --num_envs 16 \
  --checkpoint logs/rsl_rl/unitree_g1_29dof_velocity_rough/2026-06-01_12-00-00_complex_terrain/model_1000.pt
```

仓库中的 [G1 部署配置](deploy/robots/g1_29dof/config/policy/velocity/v0/params/deploy.yaml) 列出了基础速度策略的输入，缺少 Rough 策略使用的高程图。复现 Rough 实验时使用对应训练记录的权重和观测配置。

## 代码与资料

- [任务注册](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/__init__.py) 将任务 ID 映射到[平地基线](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py)和[高程图任务](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/rough_env_cfg.py)。
- [奖励函数](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/rewards.py) 中的 `base_height_l2_safe` 计算相对地面的高度惩罚。[速度课程](source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/mdp/curriculums.py) 调整指令范围。
- [训练脚本中文笔记](docs/train_code_explained.md) 讲解任务注册、配置加载和训练过程。对应入口为 [train.py](scripts/rsl_rl/train.py) 和 [play.py](scripts/rsl_rl/play.py)。
- [原英文 README](https://github.com/zhongzhengli13/SUSTech-Robotics-Assignment/blob/ee18b35aa6212106ff794d56fc2a0b16bc4754fa/README.md) 保留了上游安装、MuJoCo 仿真和部署说明。复现课程实验时使用本页的仓库地址和任务名。

项目沿用 [Apache 2.0 许可证](LICENCE)。感谢 [Isaac Lab](https://github.com/isaac-sim/IsaacLab)、[MuJoCo](https://github.com/google-deepmind/mujoco)、[robot_lab](https://github.com/fan-ziqi/robot_lab) 和 [whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking)。
