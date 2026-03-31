#!/bin/bash
set -e

echo "╔════════════════════════════════════════════════════════════╗"
echo "║  YOLOv9 Fire/Smoke Detection - TensorRT Setup Script      ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# Renkler
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Python version
PYTHON_VERSION="3.12.3"
VENV_NAME="trt-env"

# ── 1. Pyenv kontrolü ──
echo -e "${YELLOW}[1/6]${NC} Pyenv kontrolü..."
if ! command -v pyenv &> /dev/null; then
    echo -e "${RED}✗${NC} Pyenv bulunamadı!"
    echo "Pyenv kurulumu için: https://github.com/pyenv/pyenv#installation"
    exit 1
fi
echo -e "${GREEN}✓${NC} Pyenv bulundu: $(pyenv --version)"

# ── 2. Python version kontrolü ──
echo -e "${YELLOW}[2/6]${NC} Python ${PYTHON_VERSION} kontrolü..."
if ! pyenv versions | grep -q "${PYTHON_VERSION}"; then
    echo -e "${YELLOW}→${NC} Python ${PYTHON_VERSION} kuruluyor..."
    pyenv install ${PYTHON_VERSION}
else
    echo -e "${GREEN}✓${NC} Python ${PYTHON_VERSION} mevcut"
fi

# ── 3. Virtual environment oluştur ──
echo -e "${YELLOW}[3/6]${NC} Virtual environment oluşturuluyor: ${VENV_NAME}..."
if pyenv virtualenvs | grep -q "${VENV_NAME}"; then
    echo -e "${YELLOW}→${NC} ${VENV_NAME} zaten mevcut, siliniyor..."
    pyenv virtualenv-delete -f ${VENV_NAME}
fi
pyenv virtualenv ${PYTHON_VERSION} ${VENV_NAME}
echo -e "${GREEN}✓${NC} Virtual environment oluşturuldu"

# ── 4. Virtual environment'ı aktif et ──
echo -e "${YELLOW}[4/6]${NC} Virtual environment aktif ediliyor..."
export PYENV_VERSION=${VENV_NAME}
eval "$(pyenv init -)"
eval "$(pyenv virtualenv-init -)"
pyenv activate ${VENV_NAME}
echo -e "${GREEN}✓${NC} Virtual environment aktif: ${VENV_NAME}"

# ── 5. YOLOv9 repository'yi klonla ──
echo -e "${YELLOW}[5/6]${NC} YOLOv9 repository kontrolü..."
if [ ! -d "yolov9" ]; then
    echo -e "${YELLOW}→${NC} YOLOv9 klonlanıyor..."
    git clone https://github.com/WongKinYiu/yolov9.git
    echo -e "${GREEN}✓${NC} YOLOv9 klonlandı"
else
    echo -e "${GREEN}✓${NC} YOLOv9 klasörü mevcut"
fi

# Reparameterization scriptlerini kopyala
echo -e "${YELLOW}→${NC} Reparameterization scriptleri kopyalanıyor..."
cp -f reparameterize_yolov9m_fire.py yolov9/ 2>/dev/null || true
cp -f reparameterize_yolov9e_fire.py yolov9/ 2>/dev/null || true

# ── 6. Bağımlılıkları kur ──
echo -e "${YELLOW}[6/6]${NC} Python paketleri kuruluyor..."

# PyTorch (CUDA 13.0)
echo -e "${YELLOW}→${NC} PyTorch kuruluyor..."
pip install --quiet torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130

# ONNX
echo -e "${YELLOW}→${NC} ONNX paketleri kuruluyor..."
pip install --quiet onnx onnxruntime-gpu onnxscript onnxsim

# TensorRT (pip ile)
echo -e "${YELLOW}→${NC} TensorRT kuruluyor..."
pip install --quiet tensorrt

# Diğer bağımlılıklar
echo -e "${YELLOW}→${NC} Diğer paketler kuruluyor..."
pip install --quiet opencv-python numpy matplotlib pyyaml tqdm scipy

# YOLOv9 requirements
if [ -f "yolov9/requirements.txt" ]; then
    echo -e "${YELLOW}→${NC} YOLOv9 requirements kuruluyor..."
    pip install --quiet -r yolov9/requirements.txt
fi

echo -e "${GREEN}✓${NC} Tüm paketler kuruldu"

# ── Özet ──
echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║  ✓ Kurulum Tamamlandı!                                    ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""
echo -e "${GREEN}Virtual Environment:${NC} ${VENV_NAME}"
echo -e "${GREEN}Python Version:${NC} $(python --version)"
echo -e "${GREEN}PyTorch:${NC} $(python -c 'import torch; print(torch.__version__)')"
echo -e "${GREEN}CUDA Available:${NC} $(python -c 'import torch; print(torch.cuda.is_available())')"
echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║  Sonraki Adım: Model Dönüşümü                             ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""
echo "Kullanım:"
echo "  python convert_model.py --weights fire.pt --model m --nc 2"
echo ""
echo "Virtual environment'ı aktif etmek için:"
echo "  pyenv activate ${VENV_NAME}"
echo ""
