# YOLOv9 Fire/Smoke Detection - TensorRT Conversion

YOLOv9 modellerini (M ve E varyantları) fire/smoke detection için reparameterize edip ONNX ve TensorRT formatlarına dönüştürme ve test etme projesi.

## 📋 İçerik

- **Reparameterization Scripts**: YOLOv9 → GELAN dönüşümü
- **Model Export**: PT → ONNX → TensorRT
- **Inference Testing**: Tüm model formatlarını test etme
- **Architecture Export**: Model mimarilerini JSON'a aktarma

## 🚀 Kurulum

```bash
# Gerekli kütüphaneler
pip install torch torchvision
pip install onnx onnxruntime onnxscript
pip install tensorrt
pip install opencv-python numpy
```

## 📁 Proje Yapısı

```
model_conversation_trt/
├── yolov9/                          # YOLOv9 repository
│   ├── reparameterize_yolov9m_fire.py  # M modeli reparameterization
│   ├── reparameterize_yolov9e_fire.py  # E modeli reparameterization
│   ├── models/
│   │   ├── detect/
│   │   │   ├── yolov9-m.yaml
│   │   │   ├── gelan-m.yaml
│   │   │   ├── yolov9-e.yaml
│   │   │   └── gelan-e.yaml
│   └── export.py
├── test_all_models.py               # Multi-format inference tester
├── export_model_architectures.py    # Model architecture exporter
└── test_results/                    # Test sonuçları (görüntü adına göre)
```

## 🔧 Kullanım

### 1. Model Reparameterization

#### YOLOv9-M → GELAN-M
```bash
cd yolov9
python reparameterize_yolov9m_fire.py \
    --weights ../fire.pt \
    --output ../fire_reparam.pt \
    --nc 2
```

#### YOLOv9-E → GELAN-E
```bash
cd yolov9
python reparameterize_yolov9e_fire.py \
    --weights ../fire_e.pt \
    --output ../fire_e_reparam.pt \
    --nc 2
```

**Mapping Farkları:**

| Model | Backbone Offset | Head Offset | DDetect Offset |
|-------|----------------|-------------|----------------|
| **M** | +1 (Silence)   | +16         | +16            |
| **E** | 0 (1:1)        | +7          | +7             |

### 2. ONNX Export

```bash
cd yolov9
python export.py \
    --weights ../fire_reparam.pt \
    --include onnx \
    --img 1280 \
    --simplify
```

### 3. TensorRT Conversion

```bash
trtexec \
    --onnx=fire_reparam.onnx \
    --saveEngine=fire_reparam_fp32.engine \
    --fp32 \
    --verbose
```

### 4. Multi-Format Testing

```bash
# test_all_models.py içinde IMAGE_PATH'i ayarla
python test_all_models.py
```

**Özellikler:**
- PT, ONNX, TensorRT modellerini aynı görüntüde test eder
- Letterbox preprocessing (1280x1280)
- NMS post-processing
- Görüntü adına göre ayrı klasörlerde sonuç kaydeder
- Inference sürelerini karşılaştırır

### 5. Model Architecture Export

```bash
python export_model_architectures.py
```

JSON çıktıları:
- `model_architectures/pt_architecture.json`
- `model_architectures/onnx_architecture.json`
- `model_architectures/trt_architecture.json`

## 📊 Test Sonuçları

### Örnek: ada4.jpg

| Model | Inference Time | Detection | Confidence |
|-------|---------------|-----------|------------|
| **PT** | 592.9 ms | 1 fire | 0.83 |
| **ONNX** | 692.1 ms | 1 fire | 0.82 |
| **TensorRT** | **50.4 ms** | 1 fire | 0.82 |

**TensorRT ~12x hızlandırma sağlıyor!**

## 🔍 Teknik Detaylar

### Reparameterization Mantığı

**YOLOv9-M:**
- `gelan-m` Silence katmanı yok → backbone offset +1
- DualDDetect (auxiliary + main branch) → DDetect (main only)
- cv2←cv4, cv3←cv5, dfl←dfl2 (main branch)

**YOLOv9-E:**
- Her iki modelde de Silence var → backbone 1:1
- Auxiliary branch 7 katman → head offset +7
- Aynı cv mapping

### Model Mimarileri

**GELAN-M:**
- 23 layer (0-21: backbone/neck, 22: DDetect)
- ~20M parameters
- Input: 1280x1280
- Output: [1, 6, 33600]

**GELAN-E:**
- 43 layer (0-28: backbone, 29-41: head, 42: DDetect)
- Daha büyük ve daha doğru
- Input: 640x640 (default)

## 🎯 Sınıflar

```python
CLASSES = {
    0: "smoke",
    1: "fire"
}
```

## ⚙️ Konfigürasyon

`test_all_models.py`:
```python
IMAGE_PATH = "test/ada4.jpg"
IMG_SIZE = 1280
CONF_THRES = 0.5
IOU_THRES = 0.5
```

## 📝 Notlar

- TensorRT 10.x API değişiklikleri için uyumlu
- PyTorch 2.6+ için `weights_only=False` gerekli
- Letterbox preprocessing tam 1280x1280 çıktı üretir
- Her görüntü için ayrı `test_results/<image_name>/` klasörü

## 🔗 Referanslar

- [YOLOv9 GitHub](https://github.com/WongKinYiu/yolov9)
- [Official Reparameterization Notebook](https://github.com/WongKinYiu/yolov9/blob/main/tools/reparameterization.ipynb)

## 📄 Lisans

Bu proje YOLOv9 repository'sini kullanır. İlgili lisans bilgileri için YOLOv9 repo'suna bakın.
