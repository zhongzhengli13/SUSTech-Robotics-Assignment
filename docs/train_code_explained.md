# train.py 代码详解

本文档详细讲解 `scripts/rsl_rl/train.py` 的每一行代码，帮助理解从命令行输入到环境创建的完整流程。

---

## 目录

1. [程序入口与基础导入](#1-程序入口与基础导入)
2. [任务注册机制](#2-任务注册机制)
3. [命令行参数解析](#3-命令行参数解析)
4. [Isaac Sim 启动](#4-isaac-sim-启动)
5. [Hydra 配置加载](#5-hydra-配置加载)
6. [环境创建](#6-环境创建)
7. [训练执行](#7-训练执行)
8. [完整流程图](#8-完整流程图)

---

## 1. 程序入口与基础导入

```python
# train.py 第11-13行
import gymnasium as gym
import pathlib
import sys
```

- `gymnasium`：强化学习环境框架（OpenAI Gym 的升级版）
- `pathlib`：处理文件路径
- `sys`：Python 系统功能

**此时 `gym.registry` 是空的**，还没有注册任何任务。

---

## 2. 任务注册机制

### 2.1 添加搜索路径

```python
# train.py 第15行
sys.path.insert(0, f"{pathlib.Path(__file__).parent.parent}")
```

- `__file__`：当前文件路径 → `.../scripts/rsl_rl/train.py`
- `.parent`：上一级目录 → `.../scripts/rsl_rl/`
- `.parent.parent`：上两级目录 → `.../scripts/`

把 `scripts/` 目录加入 Python 搜索路径，这样就能找到 `list_envs.py`。

### 2.2 导入 list_envs 模块

```python
# train.py 第16行
from list_envs import import_packages  # noqa: F401
```

**关键点：** 这行代码导入 `list_envs.py` 时，Python 会**先执行** `list_envs.py` 中的所有顶层代码。

看看 `list_envs.py` 的第68行：

```python
# list_envs.py 第68行
import_packages()  # 导入时自动执行！
```

### 2.3 import_packages() 做了什么

```python
# list_envs.py 第59-65行
def import_packages():
    sys.path.insert(0, ".../tasks/")
    for package in ["locomotion.robots", "mimic.robots"]:
        package = importlib.import_module(package)
        for _ in _walk_packages(package.__path__, package.__name__ + "."):
            pass
    sys.path.pop(0)
```

这个函数**递归遍历** `locomotion/robots/` 和 `mimic/robots/` 下的所有子包，导入它们。

最终会导入到：
```
locomotion/robots/g1/29dof/__init__.py
```

### 2.4 gym.register() 注册任务

```python
# locomotion/robots/g1/29dof/__init__.py
import gymnasium as gym

gym.register(
    id="Unitree-G1-29dof-Velocity",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotEnvCfg",
        "rsl_rl_cfg_entry_point": f"unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)
```

**`gym.register()` 把任务信息存入全局注册表！**

此时 `gym.registry` 中有了：
```python
{
    "Unitree-G1-29dof-Velocity": {
        "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
        "kwargs": {
            "env_cfg_entry_point": "...velocity_env_cfg:RobotEnvCfg",
            "rsl_rl_cfg_entry_point": "...rsl_rl_ppo_cfg:BasePPORunnerCfg",
        }
    }
}
```

### 2.5 清理路径

```python
# train.py 第18行
sys.path.pop(0)
```

移除之前添加的搜索路径，保持干净。

---

## 3. 命令行参数解析

### 3.1 构建任务列表

```python
# train.py 第20-23行
tasks = []
for task_spec in gym.registry.values():
    if "Unitree" in task_spec.id and "Isaac" not in task_spec.id:
        tasks.append(task_spec.id)
```

此时 `gym.registry` 中已经有 `"Unitree-G1-29dof-Velocity"` 了（第2步注册的）。

循环遍历注册表，找出所有包含 `"Unitree"` 但不包含 `"Isaac"` 的任务名。

结果：`tasks = ["Unitree-G1-29dof-Velocity", ...]`

### 3.2 定义命令行参数

```python
# train.py 第35-45行
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--video_interval", type=int, default=2000)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default=None, choices=tasks)  # 关键！
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--distributed", action="store_true", default=False)
```

**`choices=tasks`** 限制了 `--task` 参数只能从 `tasks` 列表中选择。

### 3.3 解析命令行

```python
# train.py 第51行
args_cli, hydra_args = parser.parse_known_args()
```

当你运行：
```bash
python train.py --task Unitree-G1-29dof-Velocity --num_envs 4096
```

解析结果：
- `args_cli.task` = `"Unitree-G1-29dof-Velocity"`
- `args_cli.num_envs` = `4096`
- `hydra_args` = 其他未识别的参数（留给 Hydra 处理）

---

## 4. Isaac Sim 启动

```python
# train.py 第61-62行
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app
```

启动 Isaac Sim 仿真器。这是 NVIDIA 的物理仿真引擎，用于模拟机器人和环境。

---

## 5. Hydra 配置加载

### 5.1 装饰器语法

```python
# train.py 第120-121行
@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
```

Python 看到 `@` 符号，知道这是装饰器。它会：

1. **先执行** `hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")`
2. **用返回的结果** 去装饰 `main` 函数

### 5.2 hydra_task_config 函数做了什么

```python
# isaaclab_tasks/utils/hydra.py 第62-107行
def hydra_task_config(task_name: str, agent_cfg_entry_point: str):
    
    def decorator(func):
        def wrapper(*args, **kwargs):
            # 注册任务到 Hydra
            env_cfg, agent_cfg = register_task_to_hydra(task_name, agent_cfg_entry_point)
            
            # 定义 Hydra 主函数
            @hydra.main(config_path=None, config_name=task_name)
            def hydra_main(hydra_env_cfg):
                # 更新配置
                env_cfg.from_dict(hydra_env_cfg["env"])
                agent_cfg.from_dict(hydra_env_cfg["agent"])
                # 调用原函数
                func(env_cfg, agent_cfg)
            
            # 调用 Hydra 主函数
            hydra_main()
        
        return wrapper
    
    return decorator
```

### 5.3 register_task_to_hydra 做了什么

```python
# isaaclab_tasks/utils/hydra.py 第25-59行
def register_task_to_hydra(task_name: str, agent_cfg_entry_point: str):
    # 从注册表加载环境配置
    env_cfg = load_cfg_from_registry(task_name, "env_cfg_entry_point")
    
    # 从注册表加载算法配置
    agent_cfg = load_cfg_from_registry(task_name, agent_cfg_entry_point)
    
    # 存入 Hydra 的 ConfigStore
    ConfigStore.instance().store(name=task_name, node=cfg_dict)
    
    return env_cfg, agent_cfg
```

### 5.4 load_cfg_from_registry 怎么从注册表加载配置

```python
# isaaclab_tasks/utils/parse_cfg.py 第20-117行
def load_cfg_from_registry(task_name: str, entry_point_key: str):
    
    # 第58行：从 gym 注册表中获取配置路径
    cfg_entry_point = gym.spec(task_name).kwargs.get(entry_point_key)
```

**这行代码是关键！**

#### gym.spec() 是什么

`gym.spec("Unitree-G1-29dof-Velocity")` 从 Gymnasium 全局注册表中查找任务的注册信息。

返回的就是 `gym.register()` 时传入的信息：
```python
{
    "entry_point": "isaaclab.envs:ManagerBasedRLEnv",
    "kwargs": {
        "env_cfg_entry_point": "...velocity_env_cfg:RobotEnvCfg",
        "rsl_rl_cfg_entry_point": "...rsl_rl_ppo_cfg:BasePPORunnerCfg",
    }
}
```

#### .kwargs.get() 获取配置路径

```python
cfg_entry_point = gym.spec(task_name).kwargs.get("env_cfg_entry_point")
# 结果: "unitree_rl_lab.tasks.locomotion.robots.g1.29dof.velocity_env_cfg:RobotEnvCfg"
```

#### 动态导入配置类

```python
# parse_cfg.py 第104-116行
mod_name, attr_name = cfg_entry_point.split(":")
# mod_name = "unitree_rl_lab.tasks.locomotion.robots.g1.29dof.velocity_env_cfg"
# attr_name = "RobotEnvCfg"

mod = importlib.import_module(mod_name)  # 导入模块
cfg_cls = getattr(mod, attr_name)        # 获取类
cfg = cfg_cls()                           # 实例化配置类
```

**`importlib.import_module()`** 动态导入 Python 模块，相当于 `import xxx`。

**`getattr()`** 从模块中获取类，相当于 `from xxx import RobotEnvCfg`。

**`cfg_cls()`** 实例化配置类，创建配置对象。

---

## 6. 环境创建

### 6.1 gym.make() 创建环境

```python
# train.py 第158行
env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
```

`gym.make("Unitree-G1-29dof-Velocity", cfg=env_cfg)` 做了什么？

1. **查找注册表**：找到 `"Unitree-G1-29dof-Velocity"` 的注册信息
2. **获取入口类**：根据 `entry_point="isaaclab.envs:ManagerBasedRLEnv"`
3. **实例化环境**：`ManagerBasedRLEnv(cfg=env_cfg)`

### 6.2 ManagerBasedRLEnv 初始化

```python
class ManagerBasedRLEnv:
    def __init__(self, cfg):
        # 创建物理仿真场景
        self.scene = InteractiveScene(cfg.scene)
        
        # 创建观测管理器
        self.observation_manager = ObservationManager(cfg.observations)
        
        # 创建动作管理器
        self.action_manager = ActionManager(cfg.actions)
        
        # 创建奖励管理器
        self.reward_manager = RewardManager(cfg.rewards)
        
        # 创建终止管理器
        self.termination_manager = TerminationManager(cfg.terminations)
```

### 6.3 场景创建细节

`InteractiveScene` 根据 `env_cfg.scene` 创建：

```python
# velocity_env_cfg.py 中定义的场景
class RobotSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(...)      # 地面地形
    robot = ArticulationCfg(...)           # 机器人
    contact_forces = ContactSensorCfg(...) # 接触传感器
    height_scanner = RayCasterCfg(...)     # 高度扫描器
    sky_light = DomeLightCfg(...)          # 灯光
```

---

## 7. 训练执行

### 7.1 包装环境

```python
# train.py 第181行
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
```

把 IsaacLab 环境包装成 RSL-RL 库能使用的向量化环境格式。

### 7.2 创建训练器

```python
# train.py 第184行
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
```

创建 PPO 训练器，包含：
- Actor-Critic 神经网络
- 优化器
- 数据缓冲区

### 7.3 保存配置

```python
# train.py 第194-196行
dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
export_deploy_cfg(env.unwrapped, log_dir)
```

把环境配置和算法配置保存到日志目录，方便后续复现。

### 7.4 开始训练

```python
# train.py 第204行
runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
```

开始训练循环：
1. 收集数据：在环境中运行策略
2. 更新网络：用 PPO 算法更新
3. 保存 checkpoint：每隔一定轮数保存

---

## 8. 完整流程图

```
train.py --task Unitree-G1-29dof-Velocity
│
├─ 第11行: import gymnasium (gym.registry 为空)
│
├─ 第16行: from list_envs import import_packages
│          │
│          ├─ Python 先执行 list_envs.py 的所有代码
│          │   │
│          │   └─ 第68行: import_packages() 被调用
│          │       │
│          │       ├─ 导入 locomotion.robots.g1.29dof
│          │       │   │
│          │       │   └─ 执行 __init__.py
│          │       │       │
│          │       │       └─ gym.register("Unitree-G1-29dof-Velocity", ...)
│          │       │           │
│          │       │           └─ 注册表中有了这个任务！
│          │       │
│          │       └─ 函数返回
│          │
│          └─ 导入 import_packages 函数（但不再执行）
│
├─ 第20行: tasks = [] + 循环
│          │
│          └─ 此时注册表有内容，找到任务，tasks = ["Unitree-G1-29dof-Velocity"]
│
├─ 第40行: parser.add_argument("--task", choices=tasks)
│
├─ 第51行: args_cli.task = "Unitree-G1-29dof-Velocity"
│
├─ 第61行: AppLauncher 启动 Isaac Sim
│
├─ 第120行: @hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
│   │
│   ├─ gym.spec("Unitree-G1-29dof-Velocity")
│   │   └─ 从注册表获取 kwargs
│   │
│   ├─ kwargs.get("env_cfg_entry_point")
│   │   └─ 获取配置路径 "...velocity_env_cfg:RobotEnvCfg"
│   │
│   ├─ importlib.import_module("...velocity_env_cfg")
│   │   └─ 导入配置模块
│   │
│   ├─ getattr(mod, "RobotEnvCfg")
│   │   └─ 获取配置类
│   │
│   └─ cfg = RobotEnvCfg()
│       └─ 实例化环境配置
│
├─ 第158行: env = gym.make(args_cli.task, cfg=env_cfg)
│   │
│   ├─ 查找注册表 → ManagerBasedRLEnv
│   │
│   └─ 实例化 ManagerBasedRLEnv(cfg=env_cfg)
│       ├─ 创建场景 (地形、机器人、传感器)
│       ├─ 创建观测管理器
│       ├─ 创建动作管理器
│       ├─ 创建奖励管理器
│       └─ 创建终止管理器
│
├─ 第181行: RslRlVecEnvWrapper 包装环境
│
├─ 第184行: OnPolicyRunner 创建训练器
│
└─ 第204行: runner.learn() 开始训练
    ├─ 收集数据
    ├─ 更新网络
    └─ 保存 checkpoint
```

---

## 核心机制总结

1. **Gymnasium 注册表**：`gym.register()` 注册任务，`gym.spec()` 查找任务
2. **动态导入**：`importlib.import_module()` 根据字符串导入模块
3. **装饰器**：`@hydra_task_config` 在函数调用前执行配置加载
4. **Hydra 配置管理**：支持命令行覆盖配置参数
5. **管理器架构**：IsaacLab 用不同管理器分别处理观测、动作、奖励等

---

## 关键文件路径

| 文件 | 作用 |
|------|------|
| `scripts/rsl_rl/train.py` | 训练入口 |
| `scripts/list_envs.py` | 任务注册辅助 |
| `tasks/locomotion/robots/g1/29dof/__init__.py` | 任务注册 |
| `tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py` | 环境配置 |
| `tasks/locomotion/agents/rsl_rl_ppo_cfg.py` | PPO 算法配置 |
| `isaaclab_tasks/utils/hydra.py` | Hydra 装饰器 |
| `isaaclab_tasks/utils/parse_cfg.py` | 配置加载 |
