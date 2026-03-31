# YOLOv9 Fire/Smoke Detection - TensorRT Conversion

YOLOv9 modellerini (M ve E varyantları) fire/smoke detection için reparameterize edip ONNX ve TensorRT formatlarına dönüştürme ve test etme projesi.

## 📋 İçerik

- **Otomatik Kurulum**: Tek komutla tüm environment ve bağımlılıkları kur
- **Otomatik Dönüşüm**: PT → ONNX → TensorRT pipeline'ı tek seferde çalıştır
- **Reparameterization Scripts**: YOLOv9 → GELAN dönüşümü
- **Inference Testing**: Tüm model formatlarını test etme
- **Architecture Export**: Model mimarilerini JSON'a aktarma

## 🚀 Hızlı Başlangıç (Tek Komut!)

### 1. Kurulum (Pyenv + Virtual Environment + Bağımlılıklar)

```bash
chmod +x setup.sh
./setup.sh
```

Bu script:
- ✅ Pyenv kontrolü yapar
- ✅ Python 3.12.3 kurar (yoksa)
- ✅ `trt-env` virtual environment oluşturur
- ✅ PyTorch, ONNX, TensorRT ve tüm bağımlılıkları kurar
- ✅ YOLOv9 repository'yi klonlar

### 2. Model Dönüşümü (PT → ONNX → TensorRT)

```bash
# Virtual environment'ı aktif et
pyenv activate trt-env

# YOLOv9-M için
python convert_model.py --weights fire.pt --model m --nc 2

# YOLOv9-E için
python convert_model.py --weights fire_e.pt --model e --nc 2 --img 640

# FP16 precision için
python convert_model.py --weights fire.pt --model m --nc 2 --fp16
```

Bu script **tek seferde**:
1. ✅ Reparameterization (YOLOv9 → GELAN)
2. ✅ ONNX Export
3. ✅ TensorRT Conversion

yaparak tüm model dosyalarını oluşturur!

## 📁 Proje Yapısı

```
model_conversation_trt/
├── setup.sh                         # 🔧 Otomatik kurulum scripti
├── convert_model.py                 # 🚀 Otomatik dönüşüm pipeline
├── reparameterize_yolov9m_fire.py  # M modeli reparameterization
├── reparameterize_yolov9e_fire.py  # E modeli reparameterization
├── test_all_models.py              # Multi-format inference tester
├── export_model_architectures.py   # Model architecture exporter
├── yolov9/                         # YOLOv9 repository (auto-cloned)
└── test_results/                   # Test sonuçları (görüntü adına göre)
```

## 🔧 Detaylı Kullanım

### convert_model.py Parametreleri

```bash
python convert_model.py [OPTIONS]

Zorunlu:
  --weights PATH    Eğitilmiş YOLOv9 model dosyası (.pt)
  --model {m,e}     Model tipi: m (YOLOv9-M) veya e (YOLOv9-E)

Opsiyonel:
  --nc INT          Sınıf sayısı (varsayılan: 2)
  --img INT         Görüntü boyutu (varsayılan: M için 1280, E için 640)
  --fp16            TensorRT için FP16 precision (varsayılan: FP32)
  --skip-reparam    Reparameterization adımını atla
  --skip-onnx       ONNX export adımını atla
  --skip-trt        TensorRT conversion adımını atla
```

### Manuel Dönüşüm (İsteğe Bağlı)

Eğer adımları manuel yapmak istersen:

#### 1. Reparameterization
```bash
# YOLOv9-M
python reparameterize_yolov9m_fire.py --weights fire.pt --output fire_reparam.pt --nc 2

# YOLOv9-E
python reparameterize_yolov9e_fire.py --weights fire_e.pt --output fire_e_reparam.pt --nc 2
```

#### 2. ONNX Export
```bash
cd yolov9
python export.py --weights ../fire_reparam.pt --include onnx --img 1280 --simplify
```

#### 3. TensorRT Conversion
```bash
trtexec --onnx=fire_reparam.onnx --saveEngine=fire_reparam_fp32.engine --fp32
```

### Multi-Format Testing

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

### Model Architecture Export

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

### Reparameterization Mapping

| Model | Backbone Offset | Head Offset | DDetect Offset | Sebep |
|-------|----------------|-------------|----------------|-------|
| **M** | +1 | +16 | +16 | gelan-m'de Silence yok |
| **E** | 0 (1:1) | +7 | +7 | Her ikisinde de Silence var |

**Mapping Mantığı:**
- `cv2 ← cv4` (box head, main branch)
- `cv3 ← cv5` (class head, main branch)
- `dfl ← dfl2` (distribution focal loss, main branch)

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
