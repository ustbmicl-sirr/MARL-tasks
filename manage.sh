#!/bin/bash
# 项目管理脚本 - 统一入口
# 作者: Duan
# 日期: 2025-10-28

set -e

PROJECT_ROOT="/Users/duan/mac-miclsirr/Sensors-models/MARL-task"
cd "$PROJECT_ROOT"

# 颜色定义
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m'

# 显示帮助
show_help() {
    cat << EOF
📚 MARL项目管理脚本

用法: ./manage.sh <命令> [选项]

命令:
  📦 项目管理
    setup          一键配置环境（自动检测并安装所有依赖）
    check          检查系统环境和依赖
    test           快速测试环境
    archive        归档旧代码 (EPyMARL/MATD3)
    clean          清理日志和临时文件

  🚀 MATD3 训练 (推荐)
    test-matd3     测试MATD3安装
    train-matd3    训练MATD3模型
    eval-matd3     评估MATD3模型
    matd3-quick    MATD3快速训练 (50次迭代)
    matd3-full     MATD3完整训练 (1000次迭代)

  🔬 RLlib 训练
    train          启动RLlib训练 (SAC/PPO/TD3)
    tensorboard    启动TensorBoard监控

  🌐 服务管理
    backend        启动后端服务 (Port 8100)
    frontend       启动前端服务 (Port 3000)
    start          启动所有服务 (后端+前端+TensorBoard)
    stop           停止所有服务

  📊 日志管理
    logs           查看日志 (training/backend/testing)

示例:
  ./manage.sh setup           # 一键配置环境（首次使用或更新依赖）
  ./manage.sh check           # 检查环境
  ./manage.sh test-matd3      # 测试MATD3
  ./manage.sh train-matd3     # 训练MATD3
  ./manage.sh matd3-quick     # 快速训练测试
  ./manage.sh start           # 启动所有服务

EOF
}

# 智能环境设置（一键完成所有配置）
setup_env() {
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BLUE}  MARL项目环境设置${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""

    # 步骤1: 检查并创建虚拟环境
    echo -e "${YELLOW}[1/3] 检查虚拟环境...${NC}"

    PYTHON_CMD="python3"
    ENV_ACTIVATION=""
    ENV_TYPE=""
    NEED_ACTIVATE_MSG=false

    # 检查是否已在虚拟环境中
    if [ ! -z "$VIRTUAL_ENV" ]; then
        echo -e "${GREEN}✓ 已在venv环境中${NC}"
        ENV_TYPE="venv"
    elif [ ! -z "$CONDA_DEFAULT_ENV" ]; then
        echo -e "${GREEN}✓ 已在Conda环境中: $CONDA_DEFAULT_ENV${NC}"
        ENV_TYPE="conda"
    else
        # 检查是否存在环境但未激活
        if [ -d "venv" ]; then
            echo -e "${YELLOW}⚠ 检测到venv环境，自动使用...${NC}"
            ENV_ACTIVATION="source venv/bin/activate"
            PYTHON_CMD="venv/bin/python3"
            ENV_TYPE="venv"
            NEED_ACTIVATE_MSG=true
        elif command -v conda &> /dev/null && conda env list | grep -q "^marl_env "; then
            echo -e "${YELLOW}⚠ 检测到Conda环境，自动使用...${NC}"
            # 尝试使用conda的python
            CONDA_PREFIX=$(conda env list | grep "^marl_env " | awk '{print $NF}')
            if [ -f "$CONDA_PREFIX/bin/python" ]; then
                PYTHON_CMD="$CONDA_PREFIX/bin/python"
            fi
            ENV_TYPE="conda"
            NEED_ACTIVATE_MSG=true
        else
            # 需要创建新环境
            echo -e "${YELLOW}未检测到虚拟环境，开始创建...${NC}"
            echo ""

            if command -v conda &> /dev/null; then
                read -p "使用Conda创建环境? (Y/n): " use_conda
                if [[ ! $use_conda =~ ^[Nn]$ ]]; then
                    # 使用Conda
                    ENV_NAME="marl_env"
                    echo -e "${YELLOW}创建Conda环境: $ENV_NAME (Python 3.9)${NC}"
                    conda create -n $ENV_NAME python=3.9 -y

                    # 获取conda环境路径
                    CONDA_PREFIX=$(conda env list | grep "^$ENV_NAME " | awk '{print $NF}')
                    PYTHON_CMD="$CONDA_PREFIX/bin/python"
                    ENV_TYPE="conda"
                    NEED_ACTIVATE_MSG=true
                    echo -e "${GREEN}✓ Conda环境创建完成${NC}"
                else
                    # 使用venv
                    echo -e "${YELLOW}创建venv环境...${NC}"
                    python3 -m venv venv
                    PYTHON_CMD="venv/bin/python3"
                    ENV_TYPE="venv"
                    NEED_ACTIVATE_MSG=true
                    echo -e "${GREEN}✓ venv环境创建完成${NC}"
                fi
            else
                # 只能使用venv
                echo -e "${YELLOW}创建venv环境...${NC}"
                python3 -m venv venv
                PYTHON_CMD="venv/bin/python3"
                ENV_TYPE="venv"
                NEED_ACTIVATE_MSG=true
                echo -e "${GREEN}✓ venv环境创建完成${NC}"
            fi
        fi
    fi

    echo ""

    # 步骤2: 安装依赖
    echo -e "${YELLOW}[2/3] 检查并安装依赖...${NC}"

    DEPS_READY=true
    MISSING_DEPS=()

    for pkg in ray torch gymnasium numpy pandas; do
        if ! $PYTHON_CMD -c "import $pkg" &> /dev/null; then
            DEPS_READY=false
            MISSING_DEPS+=($pkg)
        fi
    done

    if [ "$DEPS_READY" = true ]; then
        echo -e "${GREEN}✓ 所有依赖已安装${NC}"
    else
        echo -e "${YELLOW}⚠ 缺少依赖: ${MISSING_DEPS[*]}${NC}"
        echo ""
        echo -e "${YELLOW}开始安装依赖（这可能需要几分钟）...${NC}"
        $PYTHON_CMD -m pip install --upgrade pip -q
        $PYTHON_CMD -m pip install -r requirements.txt
        echo ""
        echo -e "${GREEN}✓ 依赖安装完成${NC}"
    fi

    echo ""

    # 步骤3: 验证环境
    echo -e "${YELLOW}[3/3] 验证环境配置...${NC}"

    ALL_OK=true
    for pkg in ray torch gymnasium; do
        if $PYTHON_CMD -c "import $pkg" &> /dev/null; then
            version=$($PYTHON_CMD -c "import $pkg; print($pkg.__version__)" 2>/dev/null)
            echo -e "${GREEN}✓${NC} $pkg: $version"
        else
            echo -e "${RED}✗${NC} $pkg: 未安装"
            ALL_OK=false
        fi
    done

    echo ""
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"

    if [ "$ALL_OK" = true ]; then
        echo -e "${GREEN}✓ 环境配置完成！${NC}"
        echo ""

        if [ "$NEED_ACTIVATE_MSG" = true ]; then
            echo -e "${YELLOW}重要: 使用训练命令前请先激活环境${NC}"
            echo ""
            if [ "$ENV_TYPE" = "conda" ]; then
                echo "  conda activate marl_env"
            else
                echo "  source venv/bin/activate"
            fi
            echo ""
            echo "激活后可以运行:"
        else
            echo "快速开始:"
        fi

        echo "  ./manage.sh test-matd3      # 测试MATD3"
        echo "  ./manage.sh train-matd3     # 训练MATD3"
        echo "  ./manage.sh train           # RLlib训练(SAC/PPO)"
    else
        echo -e "${RED}✗ 环境配置存在问题${NC}"
        echo "请检查错误信息并重试"
    fi

    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

# 检查系统
check_system() {
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BLUE}  系统环境检查${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""

    # 检查虚拟环境
    if [ ! -z "$VIRTUAL_ENV" ]; then
        echo -e "${GREEN}✓${NC} 虚拟环境: venv"
        echo -e "${GREEN}  路径: $VIRTUAL_ENV${NC}"
    elif [ ! -z "$CONDA_DEFAULT_ENV" ]; then
        echo -e "${GREEN}✓${NC} Conda环境: $CONDA_DEFAULT_ENV"
    else
        echo -e "${YELLOW}⚠${NC} 未激活虚拟环境"
        echo -e "${YELLOW}  建议: 运行 ./manage.sh setup 创建虚拟环境${NC}"
    fi
    echo ""

    # 检查Python
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 --version 2>&1)
        PYTHON_PATH=$(which python3)
        echo -e "${GREEN}✓${NC} Python: $PYTHON_VERSION"
        echo -e "  路径: $PYTHON_PATH"
    else
        echo -e "${RED}✗${NC} Python: 未安装"
    fi

    # 检查Conda
    if command -v conda &> /dev/null; then
        CONDA_VERSION=$(conda --version 2>&1)
        echo -e "${GREEN}✓${NC} Conda: $CONDA_VERSION"
    else
        echo -e "${YELLOW}⚠${NC} Conda: 未安装"
    fi

    # 检查关键依赖
    echo ""
    echo "检查Python包:"
    for pkg in ray torch gymnasium pandas numpy; do
        if python3 -c "import $pkg" &> /dev/null; then
            version=$(python3 -c "import $pkg; print($pkg.__version__)" 2>/dev/null)
            echo -e "${GREEN}✓${NC} $pkg: $version"
        else
            echo -e "${RED}✗${NC} $pkg: 未安装"
        fi
    done

    # 检查GPU
    echo ""
    if python3 -c "import torch; torch.cuda.is_available()" &> /dev/null; then
        gpu_count=$(python3 -c "import torch; print(torch.cuda.device_count())")
        echo -e "${GREEN}✓${NC} GPU: $gpu_count 个可用"
    else
        echo -e "${YELLOW}⚠${NC} GPU: 不可用 (将使用CPU)"
    fi

    echo ""
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

# 快速测试
quick_test() {
    echo -e "${YELLOW}[测试] 启动环境测试...${NC}"
    python3 rllib_env/test_env.py
    echo -e "${GREEN}✓ 环境测试完成${NC}"
}

# 归档代码
archive_code() {
    echo -e "${YELLOW}[归档] 开始归档旧代码...${NC}"

    if [ -f "archive_old_code.sh" ]; then
        bash archive_old_code.sh
    else
        echo -e "${RED}✗ archive_old_code.sh 不存在${NC}"
    fi
}

# 清理日志
clean_logs() {
    echo -e "${YELLOW}[清理] 清理日志和临时文件...${NC}"

    # 清理Python缓存
    find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    find . -type f -name "*.pyc" -delete 2>/dev/null || true

    # 清理日志 (保留最近7天)
    if [ -d "logs" ]; then
        find logs -name "*.log" -mtime +7 -delete 2>/dev/null || true
        echo -e "${GREEN}✓ 清理了7天前的日志${NC}"
    fi

    # 清理临时文件
    rm -rf .pytest_cache .mypy_cache .coverage 2>/dev/null || true

    echo -e "${GREEN}✓ 清理完成${NC}"
}

# 测试MATD3
test_matd3() {
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BLUE}  测试 MATD3 安装${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    python3 test_matd3.py
    echo ""
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

# 训练MATD3
train_matd3() {
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BLUE}  训练 MATD3 模型${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""
    echo "选择训练模式:"
    echo "  1) 快速测试 (50次迭代, 2 workers)"
    echo "  2) 标准训练 (1000次迭代, 4 workers)"
    echo "  3) GPU训练 (2000次迭代, 8 workers, 1 GPU)"
    echo "  4) 自定义参数"
    echo ""
    read -p "请选择 [1-4]: " choice

    case $choice in
        1)
            echo -e "${YELLOW}[MATD3] 快速测试训练...${NC}"
            python3 train_matd3.py --iterations 50 --num-workers 2 --log-freq 5
            ;;
        2)
            echo -e "${YELLOW}[MATD3] 标准训练...${NC}"
            python3 train_matd3.py \
                --config config/default_config.yaml \
                --iterations 1000 \
                --num-workers 4 \
                --checkpoint-freq 50 \
                --log-freq 10
            ;;
        3)
            echo -e "${YELLOW}[MATD3] GPU加速训练...${NC}"
            python3 train_matd3.py \
                --iterations 2000 \
                --num-workers 8 \
                --num-gpus 1 \
                --batch-size 512 \
                --checkpoint-freq 50
            ;;
        4)
            echo -e "${YELLOW}[MATD3] 自定义训练...${NC}"
            read -p "迭代次数 [1000]: " iters
            read -p "Worker数量 [4]: " workers
            read -p "GPU数量 [0]: " gpus

            iters=${iters:-1000}
            workers=${workers:-4}
            gpus=${gpus:-0}

            python3 train_matd3.py \
                --iterations $iters \
                --num-workers $workers \
                --num-gpus $gpus \
                --checkpoint-freq 50
            ;;
        *)
            echo -e "${RED}✗ 无效选择${NC}"
            return 1
            ;;
    esac

    echo ""
    echo -e "${GREEN}✓ 训练完成${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

# 评估MATD3
eval_matd3() {
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BLUE}  评估 MATD3 模型${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""

    # 查找最新的checkpoint
    latest_checkpoint=$(find ray_results -type d -name "checkpoint_*" 2>/dev/null | sort -V | tail -1)

    if [ -z "$latest_checkpoint" ]; then
        echo -e "${RED}✗ 未找到checkpoint文件${NC}"
        echo "请先运行训练: ./manage.sh train-matd3"
        return 1
    fi

    echo "找到checkpoint: $latest_checkpoint"
    echo ""
    read -p "评估episodes数量 [100]: " episodes
    episodes=${episodes:-100}

    echo -e "${YELLOW}[MATD3] 开始评估...${NC}"
    python3 eval_matd3.py \
        --checkpoint "$latest_checkpoint" \
        --num-episodes $episodes \
        --save-results

    echo ""
    echo -e "${GREEN}✓ 评估完成${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
}

# MATD3快速训练
matd3_quick() {
    echo -e "${YELLOW}[MATD3] 快速训练 (50次迭代)...${NC}"
    python3 train_matd3.py \
        --iterations 50 \
        --num-workers 2 \
        --log-freq 5 \
        --checkpoint-freq 25
}

# MATD3完整训练
matd3_full() {
    echo -e "${YELLOW}[MATD3] 完整训练 (1000次迭代)...${NC}"
    python3 train_matd3.py \
        --config config/default_config.yaml \
        --iterations 1000 \
        --num-workers 8 \
        --checkpoint-freq 50 \
        --log-freq 10
}

# 启动RLlib训练
start_training() {
    echo -e "${YELLOW}[训练] 启动RLlib训练...${NC}"
    echo ""
    echo "使用方法:"
    echo "  基础训练: python3 rllib_train.py --algo SAC --local"
    echo "  高级训练: python3 rllib_train_advanced.py --auto-resources"
    echo "  MATD3训练: ./manage.sh train-matd3"
    echo ""
    read -p "按回车开始基础训练，或Ctrl+C取消..."
    python3 rllib_train.py --algo SAC --num-vessels 10 --iterations 100 --local
}

# 启动TensorBoard
start_tensorboard() {
    echo -e "${YELLOW}[TensorBoard] 启动监控...${NC}"

    if [ ! -d "ray_results" ]; then
        mkdir -p ray_results
    fi

    echo "TensorBoard地址: http://localhost:6006"
    python3 -m tensorboard.main --logdir=./ray_results --port=6006
}

# 启动后端
start_backend() {
    echo -e "${YELLOW}[后端] 启动FastAPI服务...${NC}"
    echo "后端地址: http://localhost:8100"
    echo "API文档: http://localhost:8100/docs"
    python3 -m uvicorn backend.app:app --reload --port 8100
}

# 启动前端
start_frontend() {
    echo -e "${YELLOW}[前端] 启动Web服务...${NC}"
    cd frontend
    echo "前端地址: http://localhost:3000"
    python3 -m http.server 3000
}

# 启动所有服务
start_all() {
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BLUE}  启动所有服务${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo ""

    # 检查端口占用
    check_port() {
        if lsof -Pi :$1 -sTCP:LISTEN -t >/dev/null 2>&1; then
            echo -e "${YELLOW}⚠ 端口 $1 已被占用${NC}"
            return 1
        fi
        return 0
    }

    # 检查所有端口
    all_ports_free=true
    for port in 8100 3000 6006; do
        if ! check_port $port; then
            all_ports_free=false
        fi
    done

    if [ "$all_ports_free" = false ]; then
        echo ""
        read -p "是否继续启动? (y/N) " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Yy]$ ]]; then
            exit 1
        fi
    fi

    echo -e "${GREEN}启动服务...${NC}"
    echo ""

    # 启动后端
    echo -e "${YELLOW}[1/3] 启动后端 (Port 8100)${NC}"
    nohup python3 -m uvicorn backend.app:app --reload --port 8100 > logs/backend.log 2>&1 &
    BACKEND_PID=$!
    sleep 2

    # 启动前端
    echo -e "${YELLOW}[2/3] 启动前端 (Port 3000)${NC}"
    cd frontend
    nohup python3 -m http.server 3000 > ../logs/frontend.log 2>&1 &
    FRONTEND_PID=$!
    cd ..
    sleep 1

    # 启动TensorBoard
    echo -e "${YELLOW}[3/3] 启动TensorBoard (Port 6006)${NC}"
    mkdir -p ray_results
    nohup python3 -m tensorboard.main --logdir=./ray_results --port=6006 > logs/tensorboard.log 2>&1 &
    TENSORBOARD_PID=$!
    sleep 2

    # 保存PID
    echo "$BACKEND_PID" > .backend.pid
    echo "$FRONTEND_PID" > .frontend.pid
    echo "$TENSORBOARD_PID" > .tensorboard.pid

    echo ""
    echo -e "${GREEN}✓ 所有服务已启动${NC}"
    echo ""
    echo "访问地址:"
    echo "  后端API:      http://localhost:8100"
    echo "  API文档:      http://localhost:8100/docs"
    echo "  前端界面:     http://localhost:3000"
    echo "  TensorBoard:  http://localhost:6006"
    echo ""
    echo "停止服务: ./manage.sh stop"
    echo ""
}

# 停止所有服务
stop_all() {
    echo -e "${YELLOW}停止所有服务...${NC}"

    # 停止后端
    if [ -f .backend.pid ]; then
        kill $(cat .backend.pid) 2>/dev/null && echo -e "${GREEN}✓ 后端已停止${NC}" || true
        rm .backend.pid
    fi

    # 停止前端
    if [ -f .frontend.pid ]; then
        kill $(cat .frontend.pid) 2>/dev/null && echo -e "${GREEN}✓ 前端已停止${NC}" || true
        rm .frontend.pid
    fi

    # 停止TensorBoard
    if [ -f .tensorboard.pid ]; then
        kill $(cat .tensorboard.pid) 2>/dev/null && echo -e "${GREEN}✓ TensorBoard已停止${NC}" || true
        rm .tensorboard.pid
    fi

    # 强制清理端口
    for port in 8100 3000 6006; do
        if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null 2>&1; then
            lsof -ti:$port | xargs kill -9 2>/dev/null || true
        fi
    done

    echo -e "${GREEN}✓ 所有服务已停止${NC}"
}

# 查看日志
view_logs() {
    log_type=${1:-training}

    case $log_type in
        training)
            echo -e "${BLUE}查看训练日志 (最新50行):${NC}"
            if [ -d "logs/training" ]; then
                latest_log=$(ls -t logs/training/*.log 2>/dev/null | head -1)
                if [ ! -z "$latest_log" ]; then
                    tail -50 "$latest_log"
                else
                    echo "没有找到训练日志"
                fi
            else
                echo "训练日志目录不存在"
            fi
            ;;
        backend)
            echo -e "${BLUE}查看后端日志 (最新50行):${NC}"
            if [ -f "logs/backend.log" ]; then
                tail -50 logs/backend.log
            else
                echo "没有找到后端日志"
            fi
            ;;
        testing)
            echo -e "${BLUE}查看测试日志 (最新50行):${NC}"
            if [ -d "logs/testing" ]; then
                latest_log=$(ls -t logs/testing/*.log 2>/dev/null | head -1)
                if [ ! -z "$latest_log" ]; then
                    tail -50 "$latest_log"
                else
                    echo "没有找到测试日志"
                fi
            else
                echo "测试日志目录不存在"
            fi
            ;;
        *)
            echo "未知日志类型: $log_type"
            echo "支持的类型: training, backend, testing"
            ;;
    esac
}

# 主逻辑
case "${1:-help}" in
    setup)
        setup_env
        ;;
    check)
        check_system
        ;;
    test)
        quick_test
        ;;
    test-matd3)
        test_matd3
        ;;
    train-matd3)
        train_matd3
        ;;
    eval-matd3)
        eval_matd3
        ;;
    matd3-quick)
        matd3_quick
        ;;
    matd3-full)
        matd3_full
        ;;
    archive)
        archive_code
        ;;
    clean)
        clean_logs
        ;;
    train)
        start_training
        ;;
    tensorboard)
        start_tensorboard
        ;;
    backend)
        start_backend
        ;;
    frontend)
        start_frontend
        ;;
    start)
        start_all
        ;;
    stop)
        stop_all
        ;;
    logs)
        view_logs $2
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        echo -e "${RED}错误: 未知命令 '$1'${NC}"
        echo ""
        show_help
        exit 1
        ;;
esac
