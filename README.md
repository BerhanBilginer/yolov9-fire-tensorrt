# YOLOv9 Model Conversion Pipeline — TensorRT

YOLOv9 modellerini (M ve E varyantları) reparameterize edip ONNX ve TensorRT formatlarına dönüştürme pipeline'ı.

## 🚀 Hızlı Başlangıç

### 1. Kurulum (tek sefer)

```bash
chmod +x setup.sh
./setup.sh
```

### 2. Model Dönüşümü (interaktif)

```bash
pyenv activate trt-env
chmod +x run.sh
./run.sh
```

`run.sh` sırasıyla sorar:
- Model tipi (YOLOv9-E / YOLOv9-M)
- Weights dosyası, sınıf sayısı, çıktı dizini, görüntü boyutu, FP16
- Onay sonrası **Reparameterization → ONNX → TensorRT** pipeline'ını çalıştırır

## 📁 Proje Yapısı

```
model_conversation_trt/
├── setup.sh                          # Ortam kurulumu (pyenv + deps + yolov9)
├── run.sh                            # İnteraktif dönüşüm pipeline
├── scripts/
│   ├── reparameterize_yolov9e.py     # YOLOv9-E → GELAN-E reparameterization
│   ├── reparameterize_yolov9m.py     # YOLOv9-M → GELAN-M reparameterization
│   └── convert_trt.py                # ONNX → TensorRT (Python API)
├── test_all_models.py                # PT / ONNX / TRT inference karşılaştırma
├── export_model_architectures.py     # Model mimarilerini JSON'a aktar
├── models/                           # Model dosyaları (weights, onnx, engine)
├── test/                             # Test görüntüleri
├── test_results/                     # Test çıktıları
└── yolov9/                           # YOLOv9 repo (setup.sh ile klonlanır)
```

## 🔧 Manuel Kullanım

Scriptler proje kökünden çalışır, `yolov9/` klasörüne girmeye gerek yok.

### Reparameterization

```bash
# YOLOv9-E
python scripts/reparameterize_yolov9e.py \
    --weights models/helmet/pt/e200_scratch.pt \
    --output models/helmet/reparam_pt/helmet_reparam.pt \
    --nc 4

# YOLOv9-M
python scripts/reparameterize_yolov9m.py \
    --weights models/fire/pt/fire.pt \
    --output models/fire/reparam_pt/fire_reparam.pt \
    --nc 2
```

### ONNX Export

```bash
cd yolov9
python export.py --weights ../models/helmet/reparam_pt/helmet_reparam.pt \
    --include onnx --img 1280 --simplify
```

### TensorRT Conversion

```bash
python scripts/convert_trt.py \
    --onnx models/helmet/onnx/helmet_reparam.onnx \
    --output models/helmet/trt/helmet_reparam_fp32.engine

# FP16:
python scripts/convert_trt.py \
    --onnx models/helmet/onnx/helmet_reparam.onnx \
    --output models/helmet/trt/helmet_reparam_fp16.engine \
    --fp16
```

### Test

```bash
# test_all_models.py içindeki sabitleri ayarlayıp çalıştır
python test_all_models.py
```

## 🔍 Teknik Detaylar

### Reparameterization Mapping

| Model | Backbone Offset | Head Offset | DDetect Offset | Sebep |
|-------|----------------|-------------|----------------|-------|
| **M** | +1 | +16 | +16 | gelan-m'de Silence yok |
| **E** | 0 (1:1) | +7 | +7 | Her ikisinde de Silence var |

**DualDDetect → DDetect mapping:**
- `cv2 ← cv4` (box head, main branch)
- `cv3 ← cv5` (class head, main branch)
- `dfl ← dfl2` (distribution focal loss, main branch)

### Model Mimarileri

| | GELAN-M | GELAN-E |
|---|---------|---------|
| **Layers** | 23 (0-21 + DDetect@22) | 43 (0-28 + head@29-41 + DDetect@42) |
| **Params** | ~20M | ~58M |

## 📝 Notlar

- TensorRT 10.x Python API ile dönüşüm (`trtexec` gerekmez)
- PyTorch 2.6+ uyumlu (`weights_only=False`)
- Tüm scriptler proje kökünden çalışır

## 🔗 Referanslar

- [YOLOv9 GitHub](https://github.com/WongKinYiu/yolov9)
- [Official Reparameterization Notebook](https://github.com/WongKinYiu/yolov9/blob/main/tools/reparameterization.ipynb)
