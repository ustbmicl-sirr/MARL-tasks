# 代码归档清单 - 2025-11-06

**归档日期**: 2025-11-06
**归档原因**: 清理历史日志和临时文件，整理项目结构
**执行人**: Duan

---

## 📦 需要归档的文件

### 1. 历史日志文件（logs根目录）
**归档路径**: `archived/old_logs_20251106/`
**归档原因**: 开发调试过程中的历史日志，已无用

**文件列表**:
- `logs/backend_correct.log` - 后端调试日志
- `logs/backend_final.log` - 后端调试日志
- `logs/backend_fixed.log` - 后端调试日志
- `logs/backend_restarted.log` - 后端重启日志
- `logs/backend_test.log` - 后端测试日志
- `logs/frontend_test.log` - 前端测试日志

**保留文件**:
- `logs/backend.log` - 当前运行日志
- `logs/frontend.log` - 当前运行日志
- `logs/tensorboard.log` - TensorBoard日志
- `logs/backend/` - 结构化日志目录
- `logs/training/` - 训练日志目录
- `logs/testing/` - 测试日志目录

### 2. PID临时文件（根目录）
**处理方式**: 删除（已在.gitignore中忽略）
**归档原因**: 运行时生成的临时文件，不应归档

**文件列表**:
- `.backend.pid`
- `.frontend.pid`
- `.tensorboard.pid`

---

## 📁 当前项目结构（保留）

### 核心代码目录
```
MARL-task/
├── agents/                      # MATD3智能体实现（后端使用）
│   ├── matd3.py
│   ├── networks.py
│   └── replay_buffer.py
├── environment/                 # 环境模块
│   ├── vessel.py
│   ├── shore_power.py
│   └── berth_env.py
├── rewards/                     # 奖励函数
│   └── reward_calculator.py
├── training/                    # 训练工具（后端使用）
│   ├── trainer.py
│   ├── evaluator.py
│   └── logger.py
├── rllib_env/                   # RLlib环境适配
│   ├── berth_allocation_env.py
│   └── test_env.py
├── rllib_matd3/                 # MATD3算法RLlib实现
│   ├── matd3.py
│   └── README.md
├── backend/                     # Web后端API服务
│   ├── app.py                   # FastAPI应用（端口8100）
│   ├── api/                     # REST API路由
│   │   ├── task.py             # 任务管理API
│   │   ├── algorithm.py        # 算法执行API
│   │   └── websocket.py        # WebSocket流式API
│   ├── services/               # 业务逻辑服务
│   │   ├── task_manager.py     # 任务管理
│   │   ├── algorithm_runner.py # 算法执行器（使用agents/）
│   │   └── result_cache.py     # 结果缓存
│   ├── models/                 # 数据模型
│   │   ├── request.py
│   │   └── response.py
│   └── utils/                  # 工具类
│       └── logger.py
├── frontend/                     # Web前端界面
│   └── static/
│       └── index.html           # 可视化界面（端口3000）
└── tools/                        # 工具脚本
    └── analyze_training.py
```

### 配置文件
```
config/
├── default_config.yaml          # 默认训练配置
└── logging_config.yaml          # 日志配置
```

### 训练脚本
```
rllib_train_advanced.py          # RLlib高级训练脚本（主训练入口）
```

### 管理脚本
```
manage.sh                         # 统一项目管理脚本
```

### 文档目录
```
docs/
├── README.md                    # 文档索引
├── ALGORITHM_DESIGN.md          # 算法设计文档
├── RLLIB_COMPLETE_GUIDE.md      # RLlib完整指南
├── SYSTEM_ARCHITECTURE.md        # 系统架构文档
├── MATD3_RLLIB_IMPLEMENTATION.md # MATD3实现文档
├── CLEANUP_SUMMARY_20251106.md  # 清理总结
├── 论文笔记.md                  # 论文笔记
├── archives/                    # 历史文档归档
├── development/                 # 开发文档
├── guides/                      # 快速指南
└── references/                  # 参考文档
```

### 论文参考
```
paper_reference/
├── AAS-CN-2025-0504_Proof_hi (1).pdf  # 论文PDF
├── MATD3_PAPER_REFERENCE.md           # MATD3参考文档
└── matd3_algorithm/                   # MATD3算法参考代码
    ├── matd3.py
    ├── networks.py
    ├── replay_buffer.py
    ├── trainer.py
    ├── evaluator.py
    └── train_example.py
```

### 归档目录
```
archived/
├── ARCHIVE_MANIFEST_20251105.md       # 2025-11-05归档清单
├── ARCHIVE_MANIFEST_20251106.md       # 2025-11-06归档清单（本文档）
├── ARCHIVE_README.md                  # 归档说明
├── epymarl_backup_20251105/           # EPyMARL框架备份
└── old_scripts_20251105/              # 旧训练脚本备份
```

### 数据目录
```
data/                              # 数据存储目录（空）
results/                           # 结果存储目录（空）
ray_results/                       # RLlib训练结果
logs/                              # 运行时日志
├── backend.log                    # 后端运行日志
├── frontend.log                   # 前端运行日志
├── tensorboard.log                # TensorBoard日志
├── backend/                       # 后端结构化日志
│   ├── access.log
│   ├── api.log
│   ├── algorithm.log
│   ├── task.log
│   └── error.log
├── training/                      # 训练日志
└── testing/                       # 测试日志
```

---

## 📊 文件使用状态

### 后端依赖关系
| 目录 | 使用状态 | 说明 |
|------|---------|------|
| `agents/` | ✅ 活跃使用 | `backend/services/algorithm_runner.py` 使用 |
| `training/` | ✅ 活跃使用 | `backend/services/algorithm_runner.py` 使用 |
| `environment/` | ✅ 活跃使用 | 后端和训练都使用 |
| `rewards/` | ✅ 活跃使用 | 后端和训练都使用 |
| `rllib_env/` | ✅ 活跃使用 | RLlib训练使用 |
| `rllib_matd3/` | ✅ 活跃使用 | RLlib训练使用 |

### 端口配置
- **后端API**: `http://localhost:8100`
- **前端界面**: `http://localhost:3000`
- **TensorBoard**: `http://localhost:6006`

---

## 🔄 归档操作建议

### 立即归档
```bash
# 创建归档目录
mkdir -p archived/old_logs_20251106

# 移动历史日志文件
mv logs/backend_correct.log archived/old_logs_20251106/
mv logs/backend_final.log archived/old_logs_20251106/
mv logs/backend_fixed.log archived/old_logs_20251106/
mv logs/backend_restarted.log archived/old_logs_20251106/
mv logs/backend_test.log archived/old_logs_20251106/
mv logs/frontend_test.log archived/old_logs_20251106/
```

### 删除临时文件
```bash
# 删除PID文件（如果存在）
rm -f .backend.pid .frontend.pid .tensorboard.pid
```

---

## ✅ 保留原因说明

### 必须保留的目录
1. **agents/ + training/** (项目根目录)
   - 后端API服务正在使用
   - `backend/services/algorithm_runner.py` 导入这些模块
   - 待后端迁移到RLlib后再考虑归档

2. **paper_reference/matd3_algorithm/**
   - 论文创新算法参考代码
   - 供论文写作和审稿参考
   - 永久保留

3. **rllib_env/ + rllib_matd3/**
   - RLlib框架训练的核心代码
   - 当前主要训练方式

### 可以删除的目录
- `data/` - 空目录，可删除
- `results/` - 空目录，可删除
- `archived/epymarl_backup_20251105/` - 已归档，可删除（如需空间）

---

## 📝 后续计划

### 短期（1周内）
- [x] 归档历史日志文件
- [x] 更新README.md文件结构
- [ ] 清理空目录
- [ ] 更新端口配置文档

### 中期（1个月内）
- [ ] 后端迁移到RLlib模型
- [ ] 归档 `agents/` 和 `training/` 到 archived/
- [ ] 优化前端代码结构

---

## 📞 联系信息

**归档维护**: Duan
**项目路径**: `/Users/duan/mac-miclsirr/Sensors-models/MARL-task`
**创建日期**: 2025-11-06
**版本**: v2.2

