#!/bin/bash
set -e

echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║  YOLOv9 Model Conversion - Setup                          ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""

# Renkler
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

# Ayarlar
PYTHON_VERSION="3.12.3"
VENV_NAME="trt-env"

# ── 1. Pyenv kontrolü ──
echo -e "${YELLOW}[1/5]${NC} Pyenv kontrolü..."
if ! command -v pyenv &> /dev/null; then
    echo -e "${RED}✗${NC} Pyenv bulunamadı!"
    echo "  Kurulum: https://github.com/pyenv/pyenv#installation"
    exit 1
fi
echo -e "${GREEN}✓${NC} Pyenv: $(pyenv --version)"

# ── 2. Python version ──
echo -e "${YELLOW}[2/5]${NC} Python ${PYTHON_VERSION} kontrolü..."
if ! pyenv versions | grep -q "${PYTHON_VERSION}"; then
    echo -e "${YELLOW}→${NC} Python ${PYTHON_VERSION} kuruluyor..."
    pyenv install ${PYTHON_VERSION}
else
    echo -e "${GREEN}✓${NC} Python ${PYTHON_VERSION} mevcut"
fi

# ── 3. Virtual environment ──
echo -e "${YELLOW}[3/5]${NC} Virtual environment: ${VENV_NAME}..."
if pyenv virtualenvs | grep -q "${VENV_NAME}"; then
    echo -e "${YELLOW}→${NC} ${VENV_NAME} zaten mevcut, yeniden oluşturuluyor..."
    pyenv virtualenv-delete -f ${VENV_NAME}
fi
pyenv virtualenv ${PYTHON_VERSION} ${VENV_NAME}

export PYENV_VERSION=${VENV_NAME}
eval "$(pyenv init -)"
eval "$(pyenv virtualenv-init -)"
pyenv activate ${VENV_NAME}
echo -e "${GREEN}✓${NC} Virtual environment aktif: ${VENV_NAME}"

# ── 4. YOLOv9 repository ──
echo -e "${YELLOW}[4/5]${NC} YOLOv9 repository..."
if [ ! -d "yolov9" ]; then
    echo -e "${YELLOW}→${NC} Klonlanıyor..."
    git clone https://github.com/WongKinYiu/yolov9.git
    echo -e "${GREEN}✓${NC} YOLOv9 klonlandı"
else
    echo -e "${GREEN}✓${NC} yolov9/ mevcut"
fi

# ── 5. Bağımlılıklar ──
echo -e "${YELLOW}[5/5]${NC} Python paketleri kuruluyor..."

echo -e "${YELLOW}→${NC} PyTorch (CUDA 13.0)..."
pip install --quiet torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130

echo -e "${YELLOW}→${NC} ONNX..."
pip install --quiet onnx onnxruntime-gpu onnxscript onnxsim

echo -e "${YELLOW}→${NC} TensorRT..."
pip install --quiet tensorrt

echo -e "${YELLOW}→${NC} Diğer paketler..."
pip install --quiet opencv-python numpy matplotlib pyyaml tqdm scipy

if [ -f "yolov9/requirements.txt" ]; then
    echo -e "${YELLOW}→${NC} YOLOv9 requirements..."
    pip install --quiet -r yolov9/requirements.txt
fi

echo -e "${GREEN}✓${NC} Tüm paketler kuruldu"

# ── Özet ──
echo ""
echo "╔════════════════════════════════════════════════════════════╗"
echo "║  ✓ Kurulum Tamamlandı!                                    ║"
echo "╚════════════════════════════════════════════════════════════╝"
echo ""
echo -e "${GREEN}Python:${NC}    $(python --version)"
echo -e "${GREEN}PyTorch:${NC}   $(python -c 'import torch; print(torch.__version__)')"
echo -e "${GREEN}CUDA:${NC}      $(python -c 'import torch; print(torch.cuda.is_available())')"
echo -e "${GREEN}TensorRT:${NC}  $(python -c 'import tensorrt; print(tensorrt.__version__)' 2>/dev/null || echo 'N/A')"
echo ""
echo -e "Sonraki adım:"
echo -e "  ${CYAN}pyenv activate ${VENV_NAME}${NC}"
echo -e "  ${CYAN}./run.sh${NC}"
echo ""
