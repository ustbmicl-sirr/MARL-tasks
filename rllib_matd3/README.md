# MATD3 - RLlib Implementation

**Multi-Agent Twin Delayed DDPG for Berth Allocation**

基于 RLlib 的 MATD3 算法实现，用于泊位分配与岸电协同优化问题。

---

## 🎯 算法特性

MATD3 扩展自 RLlib 的 TD3 算法，包含以下核心特性：

- ✅ **Twin Q-Networks**: 双Q网络减少价值过估计
- ✅ **Delayed Policy Updates**: 延迟策略更新提高稳定性
- ✅ **Target Policy Smoothing**: 目标策略平滑减少方差
- ✅ **Multi-Agent Support**: 原生支持多智能体训练
- ✅ **Distributed Training**: Ray 分布式训练支持
- ✅ **GPU Acceleration**: 自动GPU加速

---

## 📦 文件结构

```
rllib_matd3/
├── __init__.py          # 包初始化
├── matd3.py             # MATD3算法实现
└── README.md            # 本文档

项目根目录:
├── train_matd3.py       # 训练脚本
├── eval_matd3.py        # 评估脚本
└── test_matd3.py        # 测试脚本
```

---

## 🚀 快速开始

### 1. 测试安装

```bash
# 快速测试MATD3是否正常工作
python test_matd3.py
```

### 2. 基础训练

```bash
# 使用默认参数训练
python train_matd3.py --iterations 100 --num-workers 4

# 使用GPU加速
python train_matd3.py --iterations 1000 --num-gpus 1 --num-workers 8
```

### 3. 使用配置文件

```bash
# 使用YAML配置文件
python train_matd3.py --config config/default_config.yaml --iterations 1000
```

### 4. 评估模型

```bash
# 评估训练好的模型
python eval_matd3.py --checkpoint ray_results/MATD3_berth_xxx/checkpoint_000100 --num-episodes 100
```

---

## ⚙️ 配置选项

### 环境参数

```bash
--berth-length 2000.0      # 泊位总长度(m)
--num-vessels 20           # 最大船舶数量
--horizon 7                # 规划周期(天)
```

### MATD3 超参数

```bash
# 学习率
--actor-lr 1e-4           # Actor学习率
--critic-lr 1e-3          # Critic学习率

# TD3核心参数
--tau 0.005               # 软更新系数
--policy-delay 2          # 策略延迟更新
--gamma 0.99              # 折扣因子

# 探索噪声
--exploration-noise 0.1   # 探索噪声标准差
--target-noise 0.2        # 目标策略噪声
--noise-clip 0.5          # 噪声裁剪范围

# 训练配置
--batch-size 256          # 批次大小
--buffer-size 1000000     # 经验回放池大小
```

### 网络结构

```bash
--actor-hiddens 256 256              # Actor隐藏层
--critic-hiddens 512 512 256         # Critic隐藏层
```

### 分布式训练

```bash
--num-workers 8           # Rollout worker数量
--num-gpus 1              # GPU数量
--num-cpus-per-worker 1   # 每个worker的CPU数
```

---

## 📊 完整训练示例

### 本地训练（调试）

```bash
python train_matd3.py \
    --num-vessels 10 \
    --iterations 50 \
    --num-workers 0 \
    --local
```

### 单机多核训练

```bash
python train_matd3.py \
    --num-vessels 20 \
    --iterations 1000 \
    --num-workers 8 \
    --num-cpus-per-worker 1 \
    --checkpoint-freq 50 \
    --log-freq 5
```

### GPU加速训练

```bash
python train_matd3.py \
    --num-vessels 20 \
    --iterations 2000 \
    --num-workers 16 \
    --num-gpus 1 \
    --batch-size 512 \
    --checkpoint-freq 50
```

### 使用 Ray Tune

```bash
python train_matd3.py \
    --use-tune \
    --iterations 1000 \
    --num-workers 8 \
    --num-gpus 1
```

---

## 🔬 与自研 MATD3 的对应关系

| 自研 MATD3 | RLlib MATD3 | 说明 |
|-----------|-------------|------|
| `actor_lr` | `--actor-lr` | Actor学习率 |
| `critic_lr` | `--critic-lr` | Critic学习率 |
| `gamma` | `--gamma` | 折扣因子 |
| `tau` | `--tau` | 软更新系数 |
| `policy_delay` | `--policy-delay` | 策略延迟 |
| `exploration_noise` | `--exploration-noise` | 探索噪声 |
| `policy_noise` | `--target-noise` | 目标噪声 |
| `noise_clip` | `--noise-clip` | 噪声裁剪 |
| `actor_hidden` | `--actor-hiddens` | Actor网络 |
| `critic_hidden` | `--critic-hiddens` | Critic网络 |
| `batch_size` | `--batch-size` | 批次大小 |
| `buffer_size` | `--buffer-size` | 回放池大小 |

---

## 📈 监控训练

### TensorBoard

```bash
# 启动TensorBoard
tensorboard --logdir=ray_results

# 访问 http://localhost:6006
```

### 日志输出

训练过程会输出：
- Episode reward mean/min/max
- Episode length
- Custom metrics (berth utilization, shore power usage, etc.)

---

## 💾 Checkpoint管理

### 保存

```python
# 自动保存（训练脚本）
--checkpoint-freq 50  # 每50次迭代保存一次
--keep-checkpoints 5  # 保留最近5个checkpoint
```

### 加载

```python
# 从checkpoint恢复训练
from rllib_matd3 import MATD3

algo = MATD3.from_checkpoint("path/to/checkpoint")
```

### 评估

```bash
python eval_matd3.py \
    --checkpoint ray_results/MATD3_berth_xxx/checkpoint_000100 \
    --num-episodes 100 \
    --save-results
```

---

## 🎓 高级用法

### 自定义 Policy

```python
from ray.rllib.algorithms.td3.td3_torch_policy import TD3TorchPolicy

class CustomBerthPolicy(TD3TorchPolicy):
    def compute_actions(self, obs_batch, **kwargs):
        actions, state, extra = super().compute_actions(obs_batch, **kwargs)
        # 自定义动作后处理
        return constrained_actions, state, extra
```

### 自定义 Callbacks

```python
from ray.rllib.algorithms.callbacks import DefaultCallbacks

class BerthCallbacks(DefaultCallbacks):
    def on_episode_end(self, *, worker, base_env, policies, episode, **kwargs):
        # 收集自定义指标
        metrics = base_env.get_sub_environments()[0].get_metrics()
        for k, v in metrics.items():
            episode.custom_metrics[k] = v
```

---

## ⚡ 性能优化

### 并行度设置

```bash
# CPU密集型
--num-workers 16 --num-cpus-per-worker 1

# GPU加速
--num-workers 8 --num-gpus 1 --num-gpus-per-worker 0
```

### 批次大小

```bash
# 小规模：batch_size=128
# 中规模：batch_size=256
# 大规模：batch_size=512 or 1024
```

### 经验回放

```bash
# 标准：buffer_size=1000000
# 大规模：buffer_size=2000000
```

---

## 🐛 故障排除

### Ray 初始化错误

```bash
# 使用本地模式调试
python train_matd3.py --local
```

### GPU内存不足

```bash
# 减小batch size
--batch-size 128

# 减少worker数量
--num-workers 4
```

### 训练不稳定

```bash
# 降低学习率
--actor-lr 5e-5 --critic-lr 5e-4

# 增加policy delay
--policy-delay 3
```

---

## 📚 相关文档

- **论文参考代码**: `../paper_reference/MATD3_PAPER_REFERENCE.md`
- **RLlib 实现指南**: `../docs/MATD3_RLLIB_IMPLEMENTATION.md`
- **RLlib 官方文档**: https://docs.ray.io/en/latest/rllib/

---

## ✅ 验证清单

在训练之前确认：

- [ ] Ray 已安装 (`pip install ray[rllib]`)
- [ ] PyTorch 已安装
- [ ] 环境测试通过 (`python test_matd3.py`)
- [ ] GPU可用（如果使用）
- [ ] 足够的磁盘空间用于checkpoint

---

**维护者**: Duan
**创建日期**: 2025-11-05
**版本**: v1.0
