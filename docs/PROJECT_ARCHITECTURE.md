# 项目架构文档

## 目录
- [概述](#概述)
- [整体架构](#整体架构)
- [核心模块](#核心模块)
- [数据流程](#数据流程)
- [技术栈](#技术栈)
- [目录结构](#目录结构)

---

## 概述

本项目实现了基于MATD3（Multi-Agent Twin Delayed Deep Deterministic Policy Gradient）算法的自动化集装箱码头泊位分配与岸电协同优化系统。

### 核心特性
- **多智能体强化学习**: MATD3算法实现CTDE架构
- **连续动作空间**: 泊位位置、等待时间、岸电使用概率
- **多目标优化**: 泊位利用率、船舶等待时间、碳排放
- **Web可视化**: FastAPI后端 + HTML/JavaScript前端
- **实时训练监控**: TensorBoard集成

---

## 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        MARL泊位分配系统                           │
└─────────────────────────────────────────────────────────────────┘

┌──────────────────────┐  ┌──────────────────────┐  ┌──────────────────────┐
│   训练子系统          │  │   Web可视化子系统     │  │   评估子系统          │
│                      │  │                      │  │                      │
│  - RLlib框架         │  │  - FastAPI后端       │  │  - 策略评估          │
│  - MATD3算法         │  │  - HTML/JS前端       │  │  - 指标计算          │
│  - TensorBoard       │  │  - WebSocket实时     │  │  - 结果分析          │
└──────────────────────┘  └──────────────────────┘  └──────────────────────┘
           │                        │                        │
           └────────────────────────┼────────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │      核心环境与智能体          │
                    │                               │
                    │  - BerthAllocationEnv        │
                    │  - MATD3Agent                │
                    │  - RewardCalculator          │
                    │  - ShorePowerManager         │
                    └───────────────────────────────┘
```

---

## 核心模块

### 1. 环境模块 (`environment/`)

#### BerthAllocationEnv (berth_env.py)
连续泊位分配环境，实现Gymnasium接口。

**关键特性：**
- **观测空间**: 17维局部特征（POMDP）
  - 静态特征: 船长、到港时间、优先级、岸电能力 (4维)
  - 动态特征: 当前时间、已等待时间、操作时间 (3维)
  - 岸电特征: 5段使用率 + 总使用率 (6维)
  - 空间特征: 左右邻近距离、可用空间 (4维)

- **动作空间**: 3维连续动作 [0, 1]
  - position: 泊位位置（归一化）
  - waiting_time: 等待时长（归一化）
  - shore_power_prob: 岸电使用概率

**文件位置**: `environment/berth_env.py` (~800行)

#### Vessel & VesselGenerator (vessel.py)
船舶类和船舶生成器。

**支持两种生成模式：**
- **realistic**: 非齐次泊松到港 + 多峰船长分布
- **simple**: 简单均匀分布（基线）

**船舶属性：**
- 船长、到港时间、优先级
- 操作时间、功率需求
- 岸电能力标志

**文件位置**: `environment/vessel.py`

#### ShorePowerManager (shore_power.py)
岸电管理器，负责岸电资源分配和使用率监控。

**功能：**
- 岸电段划分管理（5段）
- 使用率计算和监控
- 负载均衡检查

**文件位置**: `environment/shore_power.py`

---

### 2. 智能体模块 (`agents/`)

#### MATD3Agent (matd3.py)
MATD3算法核心实现，支持CTDE架构。

**关键组件：**
- **Actor网络**: 每个智能体独立策略
  - 输入: 17维观测
  - 输出: 3维连续动作
  - 激活: Tanh (输出范围[0,1])

- **Critic网络**: 共享双Critic（集中价值估计）
  - 输入: 全局状态 + 所有动作
  - 输出: Q值
  - 双Q学习抑制价值高估

**核心机制：**
1. **双Q学习**: 两个Critic网络，取最小值
2. **延迟策略更新**: 每N步更新一次Actor
3. **目标策略平滑**: 给目标动作加噪声
4. **分维度探索噪声**: 位置/时间用高斯，概率用均匀

**文件位置**: `agents/matd3.py` (~600行)

#### Actor & Critic Networks (networks.py)
神经网络架构定义。

**Actor网络：**
```python
Input (17) -> FC(256) -> ReLU -> FC(256) -> ReLU -> FC(3) -> Tanh
```

**Critic网络：**
```python
Input (obs_dim * n_agents + act_dim * n_agents)
  -> FC(256) -> ReLU -> FC(256) -> ReLU -> FC(1)
```

**文件位置**: `agents/networks.py`

#### ReplayBuffer (replay_buffer.py)
经验回放池，支持多智能体经验存储。

**存储内容：**
- observations: 所有智能体观测
- actions: 所有智能体动作
- rewards: 所有智能体奖励
- next_observations: 下一步观测
- dones: 终止标志

**文件位置**: `agents/replay_buffer.py`

---

### 3. 奖励模块 (`rewards/`)

#### RewardCalculator (reward_calculator.py)
多目标奖励计算器，实现复杂的奖励塑形。

**奖励组成：**
```python
reward = c1 * base_reward              # 基础正奖励（优先级相关）
       - c2 * waiting_penalty          # 等待惩罚（二次惩罚）
       - c3 * emission_penalty         # 碳排放惩罚
       + c4 * shore_power_bonus        # 岸电奖励
       + c5 * utilization_reward       # 利用率奖励
       + c6 * spacing_reward           # 分散靠泊奖励（改进）
       - c8 * invalid_penalty          # 无效动作惩罚
```

**改进设计（基于论文评审）：**
- `spacing_reward`: 基于邻近拥挤度，而非岸线中心距离
- `waiting_penalty`: 二次惩罚函数，更重惩罚长时间等待
- `emission_penalty`: 区分船舶发电和岸电的排放因子

**评估指标计算：**
- 平均等待时间
- 总碳排放
- 泊位利用率（时空占用率）
- 岸电使用率

**文件位置**: `rewards/reward_calculator.py` (372行)

---

### 4. 训练模块 (`training/`)

#### Trainer (trainer.py)
训练器，封装MATD3训练流程。

**功能：**
- 训练循环管理
- 经验采集
- 网络更新
- 检查点保存

**文件位置**: `training/trainer.py`

#### Evaluator (evaluator.py)
评估器，评估训练好的策略。

**评估指标：**
- berth_utilization: 泊位利用率
- avg_waiting_time: 平均等待时间
- total_emissions: 总碳排放
- shore_power_usage_rate: 岸电使用率
- avg_inference_time: 平均推理时间

**文件位置**: `training/evaluator.py`

#### Logger (logger.py)
日志工具，集成TensorBoard。

**功能：**
- 训练指标记录
- TensorBoard可视化
- 结构化日志输出

**文件位置**: `training/logger.py`

---

### 5. RLlib集成 (`rllib_env/`, `rllib_matd3/`)

#### RLlib环境适配 (rllib_env/)
将BerthAllocationEnv适配为RLlib MultiAgentEnv。

**关键文件：**
- `berth_allocation_env.py`: RLlib环境包装
- `test_env.py`: 环境测试脚本

#### MATD3算法RLlib实现 (rllib_matd3/)
MATD3算法的RLlib版本实现。

**文件位置**: `rllib_matd3/matd3.py`

---

### 6. Web可视化模块 (`backend/`, `frontend/`)

#### 后端服务 (backend/)

**FastAPI应用 (app.py)**
- 端口: 8100
- REST API + WebSocket
- CORS配置
- API文档: `/docs`

**API路由：**

1. **任务管理** (`api/task.py`)
   - `POST /api/task/generate`: 生成任务
   - `GET /api/task/{task_id}`: 获取任务

2. **算法执行** (`api/algorithm.py`)
   - `POST /api/algorithm/run`: 运行算法
   - `GET /api/algorithm/result/{allocation_id}`: 获取结果

3. **WebSocket流式** (`api/websocket.py`)
   - `WS /ws/stream`: 实时数据流

**业务服务 (services/):**
- `task_manager.py`: 任务管理器
- `algorithm_runner.py`: 算法执行器
- `result_cache.py`: 结果缓存

**数据模型 (models/):**
- `request.py`: 请求模型
- `response.py`: 响应模型

#### 前端界面 (frontend/)

**静态文件 (static/index.html)**
- 端口: 3000
- 纯HTML/JavaScript实现
- 实时可视化
- 响应式设计

**功能模块：**
- 任务配置界面
- 算法选择（MATD3/Greedy/FCFS）
- 结果可视化
- 性能指标展示

---

### 7. 配置模块 (`config/`)

#### default_config.yaml
默认训练配置文件。

**主要配置项：**
- 环境参数（泊位长度、船舶数量等）
- 奖励权重（c1-c8）
- 网络结构（隐藏层维度）
- 训练超参数（学习率、批量大小等）
- RLlib配置

#### logging_config.yaml
日志配置文件。

**配置内容：**
- 日志级别
- 日志格式
- 输出路径
- 轮转策略

---

### 8. 工具模块 (`tools/`)

#### analyze_training.py
训练结果分析工具。

**功能：**
- 解析训练日志
- 生成性能曲线
- 统计分析
- 报告生成

**文件位置**: `tools/analyze_training.py`

---

### 9. 论文参考 (`paper_reference/`)

包含论文相关资料：
- PDF文档
- 参考代码
- 算法说明

---

### 10. 归档模块 (`archived/`)

历史代码归档：
- EPyMARL框架备份
- 旧训练脚本
- 归档清单文档

---

## 数据流程

### 1. 训练流程

```
┌─────────────┐
│ 开始训练     │
└──────┬──────┘
       │
       ▼
┌─────────────────────────────────────┐
│ 1. 环境初始化                        │
│    - VesselGenerator生成船舶         │
│    - BerthAllocationEnv初始化        │
│    - MATD3Agent初始化                │
└──────┬──────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│ 2. 回合循环 (Episodes)               │
│    ┌──────────────────────────┐    │
│    │ 2.1 环境重置             │    │
│    │     env.reset()          │    │
│    └───────┬──────────────────┘    │
│            │                        │
│            ▼                        │
│    ┌──────────────────────────┐    │
│    │ 2.2 步骤循环 (Steps)     │    │
│    │  ┌─────────────────┐    │    │
│    │  │ a. 智能体决策    │    │    │
│    │  │    Actor(obs)    │    │    │
│    │  │    + 探索噪声    │    │    │
│    │  └────┬────────────┘    │    │
│    │       │                  │    │
│    │       ▼                  │    │
│    │  ┌─────────────────┐    │    │
│    │  │ b. 环境交互      │    │    │
│    │  │    env.step()    │    │    │
│    │  │    冲突检测      │    │    │
│    │  │    岸电分配      │    │    │
│    │  └────┬────────────┘    │    │
│    │       │                  │    │
│    │       ▼                  │    │
│    │  ┌─────────────────┐    │    │
│    │  │ c. 奖励计算      │    │    │
│    │  │  RewardCalculator│    │    │
│    │  │  多目标奖励      │    │    │
│    │  └────┬────────────┘    │    │
│    │       │                  │    │
│    │       ▼                  │    │
│    │  ┌─────────────────┐    │    │
│    │  │ d. 经验存储      │    │    │
│    │  │   ReplayBuffer   │    │    │
│    │  └────┬────────────┘    │    │
│    │       │                  │    │
│    │       ▼                  │    │
│    │  ┌─────────────────┐    │    │
│    │  │ e. 网络更新      │    │    │
│    │  │  - Critic更新    │    │    │
│    │  │  - Actor更新     │    │    │
│    │  │    (延迟更新)    │    │    │
│    │  │  - 目标网络更新  │    │    │
│    │  └─────────────────┘    │    │
│    │                          │    │
│    └──────────────────────────┘    │
└──────┬──────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────┐
│ 3. 日志与评估                        │
│    - TensorBoard记录                │
│    - 周期性评估                      │
│    - 检查点保存                      │
└──────┬──────────────────────────────┘
       │
       ▼
┌─────────────┐
│ 训练完成     │
└─────────────┘
```

### 2. Web可视化流程

```
┌──────────┐
│ 用户访问  │
│  :3000   │
└────┬─────┘
     │
     ▼
┌────────────────────────────────┐
│ 前端界面 (index.html)           │
│                                │
│ 1. 配置任务参数                 │
│    - 船舶数量                   │
│    - 规划窗口                   │
│    - 泊位长度                   │
└────┬───────────────────────────┘
     │ HTTP POST
     ▼
┌────────────────────────────────┐
│ 后端API (FastAPI :8100)        │
│                                │
│ POST /api/task/generate        │
│  ↓                             │
│ TaskManager.generate_task()    │
│  ↓                             │
│ VesselGenerator.generate()     │
└────┬───────────────────────────┘
     │ 返回task_id
     ▼
┌────────────────────────────────┐
│ 前端接收task_id                 │
│                                │
│ 2. 选择算法运行                 │
│    - MATD3                     │
│    - Greedy                    │
│    - FCFS                      │
└────┬───────────────────────────┘
     │ HTTP POST
     ▼
┌────────────────────────────────┐
│ POST /api/algorithm/run        │
│  ↓                             │
│ AlgorithmRunner.run()          │
│  ↓                             │
│ MATD3Agent.select_action()     │
│  ↓                             │
│ BerthAllocationEnv.step()      │
│  ↓                             │
│ RewardCalculator.calculate()   │
└────┬───────────────────────────┘
     │ 返回结果
     ▼
┌────────────────────────────────┐
│ 前端可视化                      │
│                                │
│ - 泊位分配甘特图                │
│ - 岸电使用曲线                  │
│ - 性能指标表                    │
│ - 船舶信息列表                  │
└────────────────────────────────┘
```

### 3. 评估流程

```
┌──────────────┐
│ 加载训练模型  │
└──────┬───────┘
       │
       ▼
┌─────────────────────────────┐
│ Evaluator.evaluate()        │
│                             │
│ 1. 生成测试任务集           │
│    多个随机种子             │
└──────┬──────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│ 2. 运行评估回合             │
│    - 无探索噪声             │
│    - 确定性策略             │
│    - 记录详细指标           │
└──────┬──────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│ 3. 计算统计指标             │
│    - 平均性能               │
│    - 标准差                 │
│    - 最好/最差结果          │
└──────┬──────────────────────┘
       │
       ▼
┌─────────────────────────────┐
│ 4. 生成评估报告             │
│    - 性能对比               │
│    - 可视化图表             │
│    - JSON结果文件           │
└─────────────────────────────┘
```

---

## 技术栈

### 核心框架
- **强化学习**: RLlib 2.50.1 (Ray框架)
- **深度学习**: PyTorch 2.0+
- **环境接口**: Gymnasium
- **并行计算**: Ray

### Web技术
- **后端**: FastAPI
- **前端**: HTML/JavaScript (原生)
- **通信**: REST API + WebSocket
- **服务器**: Uvicorn

### 开发工具
- **版本控制**: Git
- **日志**: Python logging + TensorBoard
- **配置**: YAML
- **脚本**: Bash (manage.sh)

### 环境管理
- **包管理**: pip
- **虚拟环境**: venv / Conda
- **依赖**: requirements.txt

---

## 目录结构

```
MARL-task/
├── manage.sh                    # 统一项目管理脚本
├── requirements.txt             # Python依赖列表
│
├── agents/                      # 智能体模块
│   ├── __init__.py
│   ├── matd3.py                # MATD3算法核心 (~600行)
│   ├── networks.py             # Actor/Critic网络
│   └── replay_buffer.py        # 经验回放池
│
├── environment/                 # 环境模块
│   ├── __init__.py
│   ├── berth_env.py            # 泊位环境 (~800行)
│   ├── vessel.py               # 船舶类与生成器
│   └── shore_power.py          # 岸电管理器
│
├── rewards/                     # 奖励模块 ✅ 存在
│   ├── __init__.py
│   └── reward_calculator.py    # 奖励计算器 (372行)
│
├── training/                    # 训练工具
│   ├── __init__.py
│   ├── trainer.py              # 训练器
│   ├── evaluator.py            # 评估器
│   └── logger.py               # 日志工具
│
├── rllib_env/                   # RLlib环境适配
│   ├── __init__.py
│   ├── berth_allocation_env.py # RLlib环境包装
│   └── test_env.py             # 环境测试
│
├── rllib_matd3/                 # MATD3算法RLlib实现
│   ├── __init__.py
│   ├── matd3.py                # MATD3算法
│   └── README.md               # 算法说明
│
├── backend/                     # Web后端 (端口8100)
│   ├── __init__.py
│   ├── app.py                  # FastAPI应用主入口
│   ├── api/                    # REST API路由
│   │   ├── __init__.py
│   │   ├── task.py             # 任务管理API
│   │   ├── algorithm.py        # 算法执行API
│   │   └── websocket.py        # WebSocket流式API
│   ├── services/               # 业务逻辑服务
│   │   ├── __init__.py
│   │   ├── task_manager.py     # 任务管理
│   │   ├── algorithm_runner.py # 算法执行器
│   │   └── result_cache.py     # 结果缓存
│   ├── models/                 # 数据模型
│   │   ├── __init__.py
│   │   ├── request.py          # 请求模型
│   │   └── response.py         # 响应模型
│   └── utils/                  # 工具类
│       ├── __init__.py
│       └── logger.py           # 日志工具
│
├── frontend/                    # Web前端 (端口3000)
│   ├── logs/                   # 前端日志
│   └── static/
│       └── index.html          # 可视化界面
│
├── config/                      # 配置文件
│   ├── default_config.yaml     # 默认训练配置
│   └── logging_config.yaml     # 日志配置
│
├── tools/                       # 工具脚本
│   ├── __init__.py
│   └── analyze_training.py     # 训练分析工具
│
├── docs/                        # 项目文档
│   ├── README.md               # 文档索引
│   ├── PROJECT_ARCHITECTURE.md # 项目架构文档 (本文件)
│   ├── ALGORITHM_DESIGN.md    # 算法设计文档
│   ├── RLLIB_COMPLETE_GUIDE.md # RLlib完整指南
│   ├── SYSTEM_ARCHITECTURE.md  # 系统架构文档
│   ├── MATD3_RLLIB_IMPLEMENTATION.md # MATD3实现文档
│   ├── CLEANUP_SUMMARY_20251106.md # 清理总结
│   ├── 论文笔记.md            # 论文笔记
│   ├── archives/              # 历史文档归档
│   ├── development/           # 开发文档
│   ├── guides/                # 快速指南
│   └── references/            # 参考文档
│
├── paper_reference/             # 论文参考资料
│   ├── AAS-CN-2025-0504_Proof_hi (1).pdf
│   ├── MATD3_PAPER_REFERENCE.md
│   └── matd3_algorithm/        # MATD3算法参考代码
│       ├── matd3.py
│       ├── networks.py
│       ├── replay_buffer.py
│       ├── trainer.py
│       ├── evaluator.py
│       └── train_example.py
│
├── archived/                    # 历史代码归档
│   ├── README.md               # 归档说明
│   ├── ARCHIVE_MANIFEST_20251105.md
│   ├── ARCHIVE_MANIFEST_20251106.md
│   ├── epymarl_backup_20251105/ # EPyMARL框架备份
│   └── old_scripts_20251105/   # 旧训练脚本备份
│
├── data/                        # 数据目录
├── results/                     # 结果目录
├── ray_results/                 # RLlib训练结果
│   └── [实验目录]/
│       ├── params.json
│       ├── progress.csv
│       └── checkpoint_*/
│
└── logs/                        # 运行时日志
    ├── backend.log             # 后端运行日志
    ├── frontend.log            # 前端运行日志
    ├── tensorboard.log         # TensorBoard日志
    ├── backend/                # 后端结构化日志
    │   ├── access.log
    │   ├── api.log
    │   ├── algorithm.log
    │   ├── task.log
    │   └── error.log
    ├── training/               # 训练日志
    │   └── tensorboard/        # TensorBoard事件文件
    └── testing/                # 测试日志
        └── tensorboard/
```

---

## 模块依赖关系

```
┌────────────────────────────────────────────────────────────────┐
│                          应用层                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐        │
│  │ Web Frontend │  │  manage.sh   │  │    tools/    │        │
│  │  (HTML/JS)   │  │   (管理脚本)  │  │  (分析工具)   │        │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘        │
└─────────┼──────────────────┼──────────────────┼────────────────┘
          │                  │                  │
┌─────────┼──────────────────┼──────────────────┼────────────────┐
│         ▼                  ▼                  ▼   服务层        │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐        │
│  │   backend/   │  │   training/  │  │   rllib_*/   │        │
│  │  (FastAPI)   │  │  (训练工具)   │  │ (RLlib集成)  │        │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘        │
└─────────┼──────────────────┼──────────────────┼────────────────┘
          │                  │                  │
          └──────────────────┼──────────────────┘
                             │
┌────────────────────────────┼────────────────────────────────────┐
│                            ▼              核心层                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐        │
│  │ environment/ │◄─┤   agents/    │◄─┤   rewards/   │        │
│  │  (环境实现)   │  │ (MATD3算法)  │  │ (奖励计算)    │        │
│  └──────────────┘  └──────────────┘  └──────────────┘        │
└────────────────────────────────────────────────────────────────┘
          │
┌─────────┼──────────────────────────────────────────────────────┐
│         ▼                            基础层                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐        │
│  │   config/    │  │     docs/    │  │  archived/   │        │
│  │  (配置文件)   │  │   (文档)     │  │  (历史归档)   │        │
│  └──────────────┘  └──────────────┘  └──────────────┘        │
└────────────────────────────────────────────────────────────────┘

依赖说明：
- environment/ ← 被所有训练和评估模块依赖
- agents/ ← 依赖environment/，被训练模块使用
- rewards/ ← 被environment/使用
- backend/ ← 使用agents/和environment/进行算法运行
- training/ ← 使用agents/和environment/进行训练
- rllib_*/ ← 封装environment/和agents/为RLlib接口
```

---

## 关键设计模式

### 1. 策略模式 (Strategy Pattern)
**位置**: `rewards/reward_calculator.py`

不同的奖励组件（等待惩罚、排放惩罚等）可以独立修改和组合。

### 2. 工厂模式 (Factory Pattern)
**位置**: `environment/vessel.py` - VesselGenerator

根据配置生成不同模式的船舶（realistic/simple）。

### 3. 观察者模式 (Observer Pattern)
**位置**: `training/logger.py`

TensorBoard日志记录，订阅训练事件。

### 4. 单例模式 (Singleton Pattern)
**位置**: `backend/services/result_cache.py`

全局结果缓存，确保唯一实例。

### 5. 适配器模式 (Adapter Pattern)
**位置**: `rllib_env/berth_allocation_env.py`

将BerthAllocationEnv适配为RLlib MultiAgentEnv接口。

---

## 性能优化

### 1. 经验回放缓冲区
- 固定大小循环缓冲区
- 高效批量采样
- CPU/GPU数据传输优化

### 2. 并行化
- Ray框架并行训练
- 多Worker环境采样
- GPU加速网络计算

### 3. 内存优化
- 观测归一化减少数值范围
- Replay buffer预分配内存
- 及时清理中间结果

### 4. 计算优化
- 批量网络推理
- 延迟策略更新（减少Actor更新频率）
- 目标网络软更新（避免完全复制）

---

## 扩展性设计

### 1. 配置化
所有超参数通过YAML配置文件管理，便于实验。

### 2. 模块化
各模块职责单一，接口清晰，易于替换和扩展。

### 3. 算法无关
环境设计遵循Gymnasium标准，支持其他RL算法。

### 4. 可视化解耦
前后端分离，API标准化，便于开发不同前端。

---

## 测试策略

### 1. 单元测试
- 环境逻辑测试
- 奖励计算测试
- 网络前向传播测试

### 2. 集成测试
- 完整训练流程测试
- API端到端测试
- 环境-智能体交互测试

### 3. 性能测试
- 训练速度基准
- 内存使用监控
- 推理延迟测试

---

## 部署架构

### 开发环境
```
本地开发机
├── Python venv/conda
├── manage.sh (启动所有服务)
├── TensorBoard (端口6006)
├── Backend (端口8100)
└── Frontend (端口3000)
```

### 生产环境（可选）
```
服务器
├── Docker容器
│   ├── 训练容器 (GPU)
│   ├── API容器 (CPU)
│   └── Web容器 (Nginx)
├── Redis (结果缓存)
└── 对象存储 (模型检查点)
```

---

## 常见问题 (FAQ)

### Q1: rewards文件夹在哪里？
**A**: rewards文件夹确实存在于项目根目录下，包含 `reward_calculator.py` (372行) 和 `__init__.py`。

### Q2: 为什么有两套MATD3实现？
**A**:
- `agents/matd3.py`: 原始实现，用于后端API服务
- `rllib_matd3/matd3.py`: RLlib版本，用于大规模训练

### Q3: 如何添加新的奖励组件？
**A**: 在 `rewards/reward_calculator.py` 中：
1. 添加新的权重系数 `self.cX`
2. 实现新的奖励函数 `_new_reward()`
3. 在 `calculate()` 中组合新奖励

### Q4: 如何扩展到更多智能体？
**A**: 修改 `config/default_config.yaml` 中的 `num_agents` 和 `max_vessels`。

### Q5: 训练结果保存在哪里？
**A**:
- RLlib结果: `ray_results/`
- TensorBoard日志: `logs/training/tensorboard/`
- 自定义日志: `logs/training/`

---

## 后续优化建议

### 短期 (1-2周)
1. 添加单元测试覆盖
2. 完善API错误处理
3. 优化前端交互体验
4. 增加配置验证

### 中期 (1-2月)
1. 实现分布式训练
2. 添加模型压缩和量化
3. 开发在线学习模式
4. 集成真实数据接口

### 长期 (3-6月)
1. Docker化部署
2. 云端训练平台
3. A/B测试框架
4. 自动调参系统

---

## 参考资料

### 论文
- MATD3原始论文 (见 `paper_reference/`)
- 泊位分配综述论文

### 文档
- [RLlib完整指南](RLLIB_COMPLETE_GUIDE.md)
- [算法设计文档](ALGORITHM_DESIGN.md)
- [系统架构文档](SYSTEM_ARCHITECTURE.md)

### 代码参考
- `paper_reference/matd3_algorithm/`: 参考实现
- `archived/`: 历史版本

---

## 贡献指南

### 代码规范
- 遵循PEP 8
- 添加类型注解
- 编写docstring
- 保持模块单一职责

### 提交规范
- feat: 新功能
- fix: 错误修复
- docs: 文档更新
- refactor: 重构
- test: 测试相关

### 开发流程
1. 创建功能分支
2. 编写代码和测试
3. 运行 `manage.sh test`
4. 提交PR并描述变更

---

## 联系方式

- 项目维护者: [Your Name]
- 邮箱: your.email@example.com
- 问题反馈: GitHub Issues

---

**文档版本**: v1.0
**最后更新**: 2025-01-06
**维护者**: 项目团队
