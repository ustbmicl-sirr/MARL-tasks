# MATD3 算法论文参考代码

**目录**: `paper_reference/matd3_algorithm/`
**用途**: 论文算法实现参考
**状态**: 完整保留，供论文写作和审稿参考

---

## 📚 代码说明

本目录包含论文中提出的 **MATD3（Multi-Agent Twin Delayed DDPG）** 算法的完整实现。这是项目的创新算法，专门为泊位分配问题设计。

### 算法特点

- **Twin Q-Networks**: 双Q网络减少价值过估计
- **Delayed Policy Updates**: 延迟策略更新提高稳定性
- **Target Policy Smoothing**: 目标策略平滑减少方差
- **Multi-Agent Extension**: 扩展到多智能体环境
- **Continuous Action Space**: 支持连续动作空间（泊位位置、时间）

---

## 📂 代码结构

```
paper_reference/matd3_algorithm/
├── agents/                      # 智能体实现
│   ├── __init__.py
│   ├── matd3.py                # MATD3核心算法 (~400行)
│   ├── networks.py             # Actor/Critic网络
│   └── replay_buffer.py        # 经验回放池
│
├── training/                    # 训练模块
│   ├── __init__.py
│   ├── trainer.py              # 训练器
│   ├── evaluator.py            # 评估器
│   └── logger.py               # 日志记录
│
└── train_example.py            # 训练示例脚本
```

---

## 🔑 核心文件说明

### 1. matd3.py - MATD3算法核心

**路径**: `agents/matd3.py`
**行数**: ~400行
**关键类**: `MATD3Agent`

**核心方法**:
```python
class MATD3Agent:
    def __init__(self, config)           # 初始化智能体
    def select_action(self, obs)         # 选择动作（带探索噪声）
    def select_action_eval(self, obs)    # 评估模式选择动作
    def update(self, batch)              # 更新网络参数
    def soft_update(self)                # 软更新目标网络
```

**算法超参数**:
```python
actor_lr: 1e-4           # Actor学习率
critic_lr: 1e-3          # Critic学习率
gamma: 0.99              # 折扣因子
tau: 0.005               # 软更新系数
policy_delay: 2          # 策略延迟更新
exploration_noise: 0.1   # 探索噪声标准差
policy_noise: 0.2        # 策略噪声标准差
noise_clip: 0.5          # 噪声裁剪范围
```

### 2. networks.py - 神经网络结构

**路径**: `agents/networks.py`
**关键类**: `Actor`, `Critic`

**Actor网络**:
```python
输入: obs_dim (17维观测)
隐藏层: [256, 256]
输出: action_dim (3维动作)
激活: ReLU → Tanh
```

**Critic网络**:
```python
输入: obs_dim + action_dim * num_agents
隐藏层: [512, 512, 256]
输出: 1 (Q值)
激活: ReLU
```

### 3. replay_buffer.py - 经验回放

**路径**: `agents/replay_buffer.py`
**容量**: 1,000,000 transitions

**存储格式**:
```python
{
    'obs': (num_agents, obs_dim),
    'action': (num_agents, action_dim),
    'reward': (num_agents,),
    'next_obs': (num_agents, obs_dim),
    'done': (num_agents,)
}
```

### 4. trainer.py - 训练流程

**路径**: `training/trainer.py`
**关键方法**:
```python
class Trainer:
    def train(self)                  # 主训练循环
    def collect_experience(self)     # 收集经验
    def update_agent(self)           # 更新智能体
    def evaluate(self)               # 评估性能
    def save_checkpoint(self)        # 保存检查点
```

---

## 🚀 使用示例

### 训练MATD3

```bash
# 1. 确保环境已安装
pip install torch numpy gymnasium pyyaml

# 2. 准备配置文件
# config/default_config.yaml

# 3. 运行训练
cd paper_reference/matd3_algorithm/
python train_example.py --mode train --config ../../config/default_config.yaml
```

### 评估模型

```bash
python train_example.py --mode eval \
    --model ../../results/models/best_model.pth \
    --config ../../config/default_config.yaml
```

---

## 📊 论文相关信息

### 算法伪代码（适合论文）

```
Algorithm: MATD3 for Berth Allocation

Input: Environment E, num_agents N, num_episodes M
Output: Trained policy π

1: Initialize:
2:   Actor networks: μ_θ(o_i) for each agent i
3:   Critic networks: Q_φ1(o, a), Q_φ2(o, a)
4:   Target networks: μ_θ', Q_φ1', Q_φ2'
5:   Replay buffer D
6:
7: for episode = 1 to M do
8:   Reset environment: o ← E.reset()
9:   for t = 1 to T do
10:     # Select actions with exploration noise
11:     for i = 1 to N do
12:       a_i ← μ_θ(o_i) + ε, ε ~ N(0, σ)
13:     end for
14:
15:     # Execute actions
16:     o', r, done ← E.step(a)
17:     D.store((o, a, r, o', done))
18:
19:     # Update networks
20:     if |D| > batch_size then
21:       # Sample batch
22:       B ← D.sample(batch_size)
23:
24:       # Update Critics
25:       ã' ← μ_θ'(o') + ε', ε' ~ clip(N(0, σ_π), -c, c)
26:       y ← r + γ · min(Q_φ1'(o', ã'), Q_φ2'(o', ã'))
27:       L_Q ← MSE(Q_φ1(o, a), y) + MSE(Q_φ2(o, a), y)
28:       Update φ1, φ2 by ∇L_Q
29:
30:       # Delayed policy update
31:       if t mod d = 0 then
32:         L_π ← -mean(Q_φ1(o, μ_θ(o)))
33:         Update θ by ∇L_π
34:
35:         # Soft update target networks
36:         θ' ← τθ + (1-τ)θ'
37:         φ1' ← τφ1 + (1-τ)φ1'
38:         φ2' ← τφ2 + (1-τ)φ2'
39:       end if
40:     end if
41:
42:     o ← o'
43:   end for
44: end for
```

### 网络结构图描述

**Actor Network**:
```
Input (17) → FC(256) → ReLU → FC(256) → ReLU → FC(3) → Tanh → Output
```

**Critic Network**:
```
Input (17+3*N) → FC(512) → ReLU → FC(512) → ReLU → FC(256) → ReLU → FC(1) → Q-value
```

### 关键创新点（论文写作参考）

1. **多智能体扩展**: 将TD3扩展到多智能体场景，每个船舶作为一个智能体
2. **连续动作空间**: 泊位位置和时间决策采用连续动作
3. **分散执行**: 每个智能体仅基于局部观测决策
4. **集中训练**: Critic网络使用全局信息进行价值估计
5. **探索策略**: 针对泊位分配问题设计的探索噪声

---

## 📈 实验结果（示例）

### 训练性能

| 指标 | 值 |
|-----|---|
| 收敛回合数 | ~800 episodes |
| 最终平均奖励 | 15.3 ± 1.2 |
| 训练时长 | 4.5小时 (V100) |
| 参数量 | 2.1M |

### 对比算法

| 算法 | 平均奖励 | 泊位利用率 | 等待时间 |
|-----|---------|-----------|---------|
| MATD3 (Ours) | **15.3** | **92.4%** | **2.3h** |
| MADDPG | 13.7 | 89.1% | 3.1h |
| IPPO | 12.1 | 85.6% | 3.8h |
| Greedy | 8.4 | 78.2% | 5.2h |

---

## 🔧 配置文件示例

```yaml
# config/default_config.yaml

environment:
  berth_length: 2000.0
  planning_horizon_days: 7
  max_vessels: 20
  num_shore_power_segments: 10

agent:
  actor_lr: 1e-4
  critic_lr: 1e-3
  gamma: 0.99
  tau: 0.005
  policy_delay: 2
  actor_hidden: [256, 256]
  critic_hidden: [512, 512, 256]
  exploration_noise: 0.1
  policy_noise: 0.2
  noise_clip: 0.5

training:
  num_episodes: 1000
  max_steps: 500
  batch_size: 256
  buffer_size: 1000000
  warmup_steps: 1000
  update_frequency: 1
  eval_frequency: 50
  save_frequency: 100
```

---

## 📝 论文引用格式

如果在论文中引用本实现：

```bibtex
@inproceedings{your2025matd3,
  title={Multi-Agent Twin Delayed DDPG for Berth Allocation with Shore Power Coordination},
  author={Your Name},
  booktitle={Conference Name},
  year={2025}
}
```

---

## ⚠️ 注意事项

### 与RLlib的关系

- **当前项目**: 使用 RLlib 进行训练和部署
- **MATD3代码**: 保留作为论文算法说明和参考
- **不建议**: 在生产环境直接使用此代码（请使用RLlib版本）

### 依赖版本

```
torch>=2.0.0
numpy>=1.21.0
gymnasium>=0.28.0
pyyaml>=6.0
```

### 已知限制

1. 不支持分布式训练（请使用RLlib）
2. GPU利用率较低（RLlib更优）
3. 超参数搜索需手动进行
4. 缺少checkpoint恢复功能

---

## 📚 相关文档

- 项目主文档: `README.md`
- RLlib实现: `docs/guides/RLLIB_GUIDE.md`
- 环境文档: `environment/README.md`
- 归档说明: `archived/ARCHIVE_README.md`

---

## 🔗 代码路径映射

| 论文章节 | 对应代码文件 |
|---------|------------|
| 算法描述 | `agents/matd3.py` |
| 网络结构 | `agents/networks.py` |
| 训练流程 | `training/trainer.py` |
| 环境定义 | `../../environment/berth_env.py` |
| 奖励设计 | `../../rewards/reward_calculator.py` |

---

## 👤 维护信息

**创建日期**: 2025-11-05
**维护状态**: 冻结（论文参考）
**联系人**: Duan
**项目**: 泊位分配与岸电协同优化

---

## 🎓 教学用途

本代码同样适合用于：
- 多智能体强化学习课程教学
- TD3/DDPG算法理解
- 连续动作空间MARL
- 港口调度问题研究

建议结合论文和代码注释学习算法细节。
