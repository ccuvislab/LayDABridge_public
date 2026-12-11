#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

ENV_NAME="LayDABridge"

export PYTHONNOUSERSITE=1

echo "========================================"
echo " 開始執行 LayDABridge 環境建置管理"
echo "========================================"

# ---------------------------------------------------------
# 自動偵測與安裝 Miniconda
# ---------------------------------------------------------
echo "[資訊] 正在檢查 Conda 安裝狀態..."
if command -v conda &> /dev/null; then
    echo "[資訊] Conda 已存在於系統路徑中。"
    eval "$(conda shell.bash hook)"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    echo "[資訊] 在 $HOME/miniconda3 找到 Miniconda。"
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    echo "[資訊] 在 $HOME/anaconda3 找到 Anaconda。"
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
    echo "[資訊] 未找到 Conda。正在下載並安裝 Miniconda 至 $HOME/miniconda3..."
    
    if command -v wget &> /dev/null; then
        wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda_installer.sh
    elif command -v curl &> /dev/null; then
        curl -L https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o miniconda_installer.sh
    else
        echo "[錯誤] 找不到 wget 或 curl 工具，無法下載 Miniconda。"
        exit 1
    fi
    
    bash miniconda_installer.sh -b -p "$HOME/miniconda3"
    rm miniconda_installer.sh
    
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
    echo "[資訊] Miniconda 安裝成功。"
fi

# 檢查環境是否存在以決定執行路徑
if conda info --envs | awk '{print $1}' | grep -Fxq "$ENV_NAME"; then
    # ---------------------------------------------------------
    # 模式 A: [既有環境] (重新啟動 container 或重複執行)
    # ---------------------------------------------------------
    echo "========================================"
    echo " 啟動模式：[既有環境] - 環境名稱: $ENV_NAME"
    echo "========================================"
    
    conda activate $ENV_NAME
    
    echo "[資訊] 正在確保套件完備安裝至 Conda 環境中..."
    pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
    pip install imageio==2.35.1 omegaconf==2.3.0 opencv-python-headless==4.12.0.88 h5py==3.11.0 diffusers==0.32.1 transformers==4.46.3 gradio==3.38.0 blobfile==3.0.0 tqdm==4.66.5 lpips
    pip install --no-deps ultralytics

else
    # ---------------------------------------------------------
    # 模式 B: [首次環境建置] (全新機器)
    # ---------------------------------------------------------
    echo "========================================"
    echo " 啟動模式：[首次環境建置] - 環境名稱: $ENV_NAME"
    echo "========================================"
    
    echo "正在建立 Conda 環境 '$ENV_NAME' (Python 3.8)..."
    conda create -y -n $ENV_NAME python=3.8
    conda activate $ENV_NAME
    
    echo "----------------------------------------"
    echo " 步驟 1/4: 安裝 PyTorch 核心套件..."
    echo "----------------------------------------"
    pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
    
    echo "----------------------------------------"
    echo " 步驟 2/4: 安裝依賴套件與 Headless 版 OpenCV..."
    echo "----------------------------------------"
    # 1. 優先安裝無 GUI 依賴的 headless 版本
    pip install imageio==2.35.1 omegaconf==2.3.0 opencv-python-headless==4.12.0.88 h5py==3.11.0 diffusers==0.32.1 transformers==4.46.3 gradio==3.38.0 blobfile==3.0.0 tqdm==4.66.5 lpips
    # 2. 使用 --no-deps 安裝 ultralytics，防止其將標準 GUI 版 opencv-python 抓進來
    pip install --no-deps ultralytics
    
    echo "----------------------------------------"
    echo " 步驟 3/4: 安裝並連結 dpm_solver..."
    echo "----------------------------------------"
    if [ -d "./repositories/dpm_solver" ]; then
        pip install -e ./repositories/dpm_solver
    fi
    
    echo "----------------------------------------"
    echo " 步驟 4/4: 執行專案建置 (build develop)..."
    echo "----------------------------------------"
    if [ -f "setup.py" ]; then
        python setup.py build develop
    else
        echo "[錯誤] 找不到 setup.py。請確認您是在 LayDABridge 目錄下執行此腳本。"
        exit 1
    fi
fi

echo "========================================"
echo " 建置完成！請執行 'conda activate $ENV_NAME' 來開始使用。"
echo "========================================"