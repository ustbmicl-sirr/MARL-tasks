# 代码归档清单 - 2025-11-05

**归档日期**: 2025-11-05
**归档原因**: RLlib框架迁移完成，清理旧代码
**执行人**: Duan

---

## 📦 归档内容总览

### 1. EPyMARL框架
**归档路径**: `archived/epymarl_backup_20251105/`
**原路径**: `epymarl/`
**大小**: ~18个文件/目录
**归档原因**:
- 项目未使用EPyMARL框架
- 已完全迁移到RLlib
- 保留作为参考

**内容**:
```
epymarl_backup_20251105/
├── .git/                    # Git子模块
├── src/                     # 源代码
│   ├── main.py
│   ├── learners/           # 15+学习算法
│   ├── modules/            # 网络模块
│   ├── controllers/        # 动作控制器
│   ├── envs/               # 环境包装器
│   └── runners/            # 训练运行器
├── docker/
├── requirements.txt
└── README.md
```

### 2. 旧训练脚本
**归档路径**: `archived/old_scripts_20251105/`
**归档内容**:
- `main.py` - MATD3训练主入口
- `test_system.py` - 系统集成测试

**归档原因**:
- 已被 `rllib_train.py` 和 `rllib_train_advanced.py` 替代
- 使用旧的MATD3算法
- RLlib提供更完善的训练流程

---

## 📚 论文参考代码

### MATD3算法实现
**保留路径**: `paper_reference/matd3_algorithm/`
**状态**: 完整保留
**用途**: 论文写作和算法说明

**内容**:
```
paper_reference/matd3_algorithm/
├── agents/                  # MATD3算法核心
│   ├── matd3.py            (~400行)
│   ├── networks.py         (~200行)
│   └── replay_buffer.py    (~150行)
├── training/                # 训练模块
│   ├── trainer.py          (~180行)
│   ├── evaluator.py        (~120行)
│   └── logger.py           (~150行)
├── train_example.py         # 训练示例
└── MATD3_PAPER_REFERENCE.md # 完整文档
```

**说明文档**: `paper_reference/MATD3_PAPER_REFERENCE.md`

**保留原因**:
- MATD3是论文创新算法
- 需要作为论文算法部分的代码参考
- 适合用于算法伪代码、流程图制作
- 代码清晰，适合审稿人理解

---

## ✅ 当前项目结构（保留使用）

### RLlib实现（主要）
```
MARL-task/
├── rllib_env/                   # RLlib环境
│   ├── berth_allocation_env.py
│   └── test_env.py
├── rllib_train.py              # 基础训练
├── rllib_train_advanced.py     # 高级训练
├── environment/                 # 环境模块
├── rewards/                     # 奖励函数
├── backend/                     # 后端服务
└── frontend/                    # 前端界面
```

### 后端Web服务
```
backend/
├── app.py                      # FastAPI应用
├── api/                        # REST API
├── services/                   # 业务逻辑
│   ├── algorithm_runner.py    # ⚠️ 目前仍使用agents/
│   └── task_manager.py
└── models/                     # 数据模型
```

**注意**: 后端services仍在使用 `agents/` 和 `training/` 目录，因此这两个目录暂时保留在项目根目录。

---

## 📊 归档对比

### 迁移前（2025-10-28 v1.0）
```
项目框架: EPyMARL + 自研MATD3
训练方式: 单机训练
算法支持: MATD3
代码行数: ~6000行
文档数量: 基础文档
```

### 迁移后（2025-11-05 v2.1）
```
项目框架: RLlib
训练方式: 分布式训练（支持Ray Cluster）
算法支持: SAC, PPO, TD3, APPO等10+算法
代码行数: ~4500行（更简洁）
文档数量: 完整文档体系（14份）
```

---

## 🗂️ 目录映射表

| 旧位置 | 新位置 | 状态 |
|-------|-------|------|
| `epymarl/` | `archived/epymarl_backup_20251105/` | ✅ 已归档 |
| `main.py` | `archived/old_scripts_20251105/main.py` | ✅ 已归档 |
| `test_system.py` | `archived/old_scripts_20251105/test_system.py` | ✅ 已归档 |
| `agents/` | `paper_reference/matd3_algorithm/agents/` | 📚 论文参考（保留原目录） |
| `training/` | `paper_reference/matd3_algorithm/training/` | 📚 论文参考（保留原目录） |

**注意**:
- `agents/` 和 `training/` 在项目根目录和 `paper_reference/` 中都有保留
- 根目录版本供后端使用
- `paper_reference/` 版本供论文参考

---

## 🔄 恢复指南

### 恢复EPyMARL
```bash
cd /Users/duan/mac-miclsirr/Sensors-models/MARL-task
cp -r archived/epymarl_backup_20251105/epymarl/ ./
```

### 恢复旧训练脚本
```bash
cp archived/old_scripts_20251105/main.py ./
cp archived/old_scripts_20251105/test_system.py ./
```

### 使用MATD3论文代码
```bash
# 查看文档
cat paper_reference/MATD3_PAPER_REFERENCE.md

# 运行训练示例
cd paper_reference/matd3_algorithm/
python train_example.py --mode train --config ../../config/default_config.yaml
```

---

## 📝 后续计划

### 短期（1周内）
- [ ] 更新后端使用RLlib模型
- [ ] 移除后端对 `agents/` 的依赖
- [ ] 完整归档 `agents/` 和 `training/` 到 archived/

### 中期（1个月内）
- [ ] 完成论文实验数据收集
- [ ] 基于MATD3参考代码完成论文算法部分
- [ ] 添加更多RLlib算法对比

### 长期
- [ ] 考虑是否开源MATD3实现
- [ ] 发布论文后更新README

---

## ⚠️ 重要提醒

### 保留原因
1. **agents/ + training/** (项目根目录)
   - 后端API服务仍在使用
   - 暂不能删除
   - 待后端迁移到RLlib后归档

2. **paper_reference/matd3_algorithm/**
   - 论文创新算法
   - 永久保留
   - 供论文写作和审稿参考

### 不要删除
- `paper_reference/` - 论文参考代码
- `agents/` - 后端仍在使用
- `training/` - 后端仍在使用

### 可以删除（已归档）
- `archived/epymarl_backup_20251028/` - 旧EPyMARL备份（已有新版本）
- `archived/matd3_backup_20251028/` - 旧MATD3备份（已整理到paper_reference）

---

## 📞 联系信息

**归档维护**: Duan
**项目路径**: `/Users/duan/mac-miclsirr/Sensors-models/MARL-task`
**创建日期**: 2025-11-05
**版本**: v2.1

如有问题，请查看:
- 项目主文档: `README.md`
- RLlib指南: `docs/guides/RLLIB_GUIDE.md`
- 归档说明: `archived/ARCHIVE_README.md`
- MATD3参考: `paper_reference/MATD3_PAPER_REFERENCE.md`
