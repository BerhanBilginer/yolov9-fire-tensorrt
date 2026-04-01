#!/bin/bash
set -e

# ── Renkler ──
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m'

# ── Proje kökünü belirle ──
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="${PROJECT_ROOT}/scripts"
YOLOV9_DIR="${PROJECT_ROOT}/yolov9"

echo ""
echo -e "${BOLD}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BOLD}║     YOLOv9 Model Conversion Pipeline                      ║${NC}"
echo -e "${BOLD}║     Reparameterization → ONNX → TensorRT                  ║${NC}"
echo -e "${BOLD}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""

# ── Kontroller ──
if [ ! -d "${YOLOV9_DIR}" ]; then
    echo -e "${RED}✗${NC} yolov9/ klasörü bulunamadı!"
    echo -e "  Önce ${CYAN}./setup.sh${NC} çalıştırın."
    exit 1
fi

# ══════════════════════════════════════════════════════════════
# ADIM 1: Model Seçimi
# ══════════════════════════════════════════════════════════════
echo -e "${BOLD}── Model Tipi Seçin ──${NC}"
echo ""
echo "  1) YOLOv9-E  (büyük model, gelan-e.yaml)"
echo "  2) YOLOv9-M  (orta model, gelan-m.yaml)"
echo ""
read -p "Seçiminiz [1/2]: " MODEL_CHOICE

case $MODEL_CHOICE in
    1)
        MODEL_TYPE="e"
        REPARAM_SCRIPT="${SCRIPTS_DIR}/reparameterize_yolov9e.py"
        DEFAULT_IMG=640
        echo -e "${GREEN}✓${NC} YOLOv9-E seçildi"
        ;;
    2)
        MODEL_TYPE="m"
        REPARAM_SCRIPT="${SCRIPTS_DIR}/reparameterize_yolov9m.py"
        DEFAULT_IMG=1280
        echo -e "${GREEN}✓${NC} YOLOv9-M seçildi"
        ;;
    *)
        echo -e "${RED}✗${NC} Geçersiz seçim!"
        exit 1
        ;;
esac

# ══════════════════════════════════════════════════════════════
# ADIM 2: Parametreler
# ══════════════════════════════════════════════════════════════
echo ""
echo -e "${BOLD}── Parametreler ──${NC}"
echo ""

# Weights dosyası
read -p "Eğitilmiş model dosyası (.pt): " WEIGHTS_PATH
if [ ! -f "${WEIGHTS_PATH}" ]; then
    # Proje köküne göre dene
    if [ -f "${PROJECT_ROOT}/${WEIGHTS_PATH}" ]; then
        WEIGHTS_PATH="${PROJECT_ROOT}/${WEIGHTS_PATH}"
    else
        echo -e "${RED}✗${NC} Dosya bulunamadı: ${WEIGHTS_PATH}"
        exit 1
    fi
fi
echo -e "${GREEN}✓${NC} Weights: ${WEIGHTS_PATH}"

# Sınıf sayısı
read -p "Sınıf sayısı (nc): " NC
if ! [[ "$NC" =~ ^[0-9]+$ ]]; then
    echo -e "${RED}✗${NC} Geçersiz sınıf sayısı!"
    exit 1
fi
echo -e "${GREEN}✓${NC} nc=${NC}"

# Çıktı dizini
read -p "Çıktı dizini (örn: models/helmet): " OUTPUT_DIR
OUTPUT_DIR="${PROJECT_ROOT}/${OUTPUT_DIR}"
mkdir -p "${OUTPUT_DIR}/reparam_pt" "${OUTPUT_DIR}/onnx" "${OUTPUT_DIR}/trt"
echo -e "${GREEN}✓${NC} Çıktı: ${OUTPUT_DIR}"

# Görüntü boyutu
read -p "Görüntü boyutu [${DEFAULT_IMG}]: " IMG_SIZE
IMG_SIZE=${IMG_SIZE:-$DEFAULT_IMG}
echo -e "${GREEN}✓${NC} img=${IMG_SIZE}"

# FP16
read -p "FP16 precision? [y/N]: " FP16_CHOICE
FP16_FLAG=""
TRT_PRECISION="fp32"
if [[ "$FP16_CHOICE" =~ ^[Yy]$ ]]; then
    FP16_FLAG="--fp16"
    TRT_PRECISION="fp16"
fi
echo -e "${GREEN}✓${NC} Precision: ${TRT_PRECISION^^}"

# Model adı (dosya adı için)
BASENAME=$(basename "${WEIGHTS_PATH}" .pt)
REPARAM_PT="${OUTPUT_DIR}/reparam_pt/${BASENAME}_reparam.pt"
ONNX_FILE="${OUTPUT_DIR}/onnx/${BASENAME}_reparam.onnx"
TRT_ENGINE="${OUTPUT_DIR}/trt/${BASENAME}_reparam_${TRT_PRECISION}.engine"

# ══════════════════════════════════════════════════════════════
# Özet
# ══════════════════════════════════════════════════════════════
echo ""
echo -e "${BOLD}── Pipeline Özeti ──${NC}"
echo ""
echo -e "  Model:     YOLOv9-${MODEL_TYPE^^}"
echo -e "  Weights:   ${WEIGHTS_PATH}"
echo -e "  nc:        ${NC}"
echo -e "  img:       ${IMG_SIZE}"
echo -e "  Precision: ${TRT_PRECISION^^}"
echo ""
echo -e "  ${CYAN}[1]${NC} Reparam → ${REPARAM_PT}"
echo -e "  ${CYAN}[2]${NC} ONNX    → ${ONNX_FILE}"
echo -e "  ${CYAN}[3]${NC} TRT     → ${TRT_ENGINE}"
echo ""
read -p "Devam etmek istiyor musunuz? [Y/n]: " CONFIRM
if [[ "$CONFIRM" =~ ^[Nn]$ ]]; then
    echo "İptal edildi."
    exit 0
fi

# ══════════════════════════════════════════════════════════════
# ADIM 3: Reparameterization
# ══════════════════════════════════════════════════════════════
echo ""
echo -e "${BOLD}═══════════════════════════════════════════════════════${NC}"
echo -e "${YELLOW}[1/3]${NC} ${BOLD}Reparameterization${NC} (DualDDetect → DDetect)"
echo -e "${BOLD}═══════════════════════════════════════════════════════${NC}"
echo ""

python "${REPARAM_SCRIPT}" \
    --weights "${WEIGHTS_PATH}" \
    --output "${REPARAM_PT}" \
    --nc "${NC}"

if [ ! -f "${REPARAM_PT}" ]; then
    echo -e "${RED}✗${NC} Reparameterization başarısız!"
    exit 1
fi
echo -e "${GREEN}✓${NC} Reparameterization tamamlandı"

# ══════════════════════════════════════════════════════════════
# ADIM 4: ONNX Export
# ══════════════════════════════════════════════════════════════
echo ""
echo -e "${BOLD}═══════════════════════════════════════════════════════${NC}"
echo -e "${YELLOW}[2/3]${NC} ${BOLD}ONNX Export${NC}"
echo -e "${BOLD}═══════════════════════════════════════════════════════${NC}"
echo ""

# export.py yolov9/ CWD'si gerektirir
(cd "${YOLOV9_DIR}" && python export.py \
    --weights "${REPARAM_PT}" \
    --include onnx \
    --img "${IMG_SIZE}" \
    --simplify)

# export.py, ONNX dosyasını PT dosyasının yanına koyar
EXPORTED_ONNX="${REPARAM_PT%.pt}.onnx"
if [ -f "${EXPORTED_ONNX}" ]; then
    mv "${EXPORTED_ONNX}" "${ONNX_FILE}"
    echo -e "${GREEN}✓${NC} ONNX export tamamlandı: ${ONNX_FILE}"
else
    echo -e "${RED}✗${NC} ONNX dosyası bulunamadı: ${EXPORTED_ONNX}"
    exit 1
fi

# ══════════════════════════════════════════════════════════════
# ADIM 5: TensorRT Conversion
# ══════════════════════════════════════════════════════════════
echo ""
echo -e "${BOLD}═══════════════════════════════════════════════════════${NC}"
echo -e "${YELLOW}[3/3]${NC} ${BOLD}TensorRT Conversion${NC}"
echo -e "${BOLD}═══════════════════════════════════════════════════════${NC}"
echo ""

python "${SCRIPTS_DIR}/convert_trt.py" \
    --onnx "${ONNX_FILE}" \
    --output "${TRT_ENGINE}" \
    --workspace 4 \
    ${FP16_FLAG}

if [ ! -f "${TRT_ENGINE}" ]; then
    echo -e "${RED}✗${NC} TensorRT conversion başarısız!"
    exit 1
fi

# ══════════════════════════════════════════════════════════════
# Özet
# ══════════════════════════════════════════════════════════════
echo ""
echo -e "${BOLD}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BOLD}║  ✓ Pipeline Tamamlandı!                                   ║${NC}"
echo -e "${BOLD}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo -e "${GREEN}Oluşturulan dosyalar:${NC}"
echo -e "  PT:     ${REPARAM_PT}"
echo -e "  ONNX:   ${ONNX_FILE}"
echo -e "  Engine: ${TRT_ENGINE}"
echo ""

# Dosya boyutları
PT_SIZE=$(du -h "${REPARAM_PT}" | cut -f1)
ONNX_SIZE=$(du -h "${ONNX_FILE}" | cut -f1)
TRT_SIZE=$(du -h "${TRT_ENGINE}" | cut -f1)
echo -e "${BOLD}Boyutlar:${NC}"
echo -e "  PT:     ${PT_SIZE}"
echo -e "  ONNX:   ${ONNX_SIZE}"
echo -e "  Engine: ${TRT_SIZE}"
echo ""
echo -e "Test etmek için:"
echo -e "  ${CYAN}python test_all_models.py${NC}"
echo ""
