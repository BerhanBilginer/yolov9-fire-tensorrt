"""
YOLOv9-M Reparameterization Script
====================================
DualDDetect (yolov9-m.yaml) → DDetect (gelan-m.yaml)

Proje kök dizininden çalışır, yolov9/ klasörüne girmeye gerek yok.

Kullanım:
    python scripts/reparameterize_yolov9m.py \
        --weights models/fire/pt/fire.pt \
        --output  models/fire/reparam_pt/fire_reparam.pt \
        --nc 2

Mapping mantığı:
    yolov9-m.yaml'da Silence katmanı idx=0'da bulunuyor.
    gelan-m.yaml'da Silence yok, bu yüzden backbone+head için +1 offset var.
    
    gelan-m layer idx  →  yolov9-m layer idx
    ──────────────────────────────────────────
    0..21 (backbone+head) →  1..22  (+1 offset, Silence kayması)
    22    (DDetect)        →  38    (DualDDetect, +16 offset)
    
    DualDDetect weight mapping (ana inference dalı):
    gelan DDetect.cv2   ←  yolov9 DualDDetect.cv4   (ana dal box head)
    gelan DDetect.cv3   ←  yolov9 DualDDetect.cv5   (ana dal cls head)  
    gelan DDetect.dfl   ←  yolov9 DualDDetect.dfl2  (ana dal dfl)
"""

import argparse
import os
import sys

# ── yolov9 modüllerini import edebilmek için sys.path ayarla ──
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
YOLOV9_DIR = os.path.join(PROJECT_ROOT, "yolov9")

if not os.path.isdir(YOLOV9_DIR):
    print(f"HATA: yolov9 klasörü bulunamadı: {YOLOV9_DIR}")
    print("  Önce setup.sh çalıştırın.")
    sys.exit(1)

sys.path.insert(0, YOLOV9_DIR)
os.chdir(YOLOV9_DIR)  # Model yaml dosyaları için CWD gerekli

import torch
from models.yolo import Model


def reparameterize(weights_path: str, output_path: str, nc: int = 2):
    device = torch.device("cpu")

    # ── 1. Boş GELAN-M modeli oluştur (inference-only mimari) ──
    cfg = "./models/detect/gelan-m.yaml"
    print(f"[1/5] GELAN-M modeli oluşturuluyor (cfg={cfg}, nc={nc}) ...")
    model = Model(cfg, ch=3, nc=nc, anchors=3)
    model = model.to(device).float()
    _ = model.eval()

    # ── 2. Eğitilmiş YOLOv9-M checkpoint'i yükle ──
    print(f"[2/5] Checkpoint yükleniyor: {weights_path}")
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)

    # 'ema' veya 'model' key'ini al
    train_model = ckpt.get("ema") or ckpt["model"]
    if hasattr(train_model, "float"):
        train_model = train_model.float()

    model.names = train_model.names
    model.nc = train_model.nc

    print(f"    Sınıflar: {train_model.names}")
    print(f"    nc={train_model.nc}, epoch={ckpt.get('epoch', '?')}")

    # ── 3. Ağırlıkları eşleştir ──
    print("[3/5] Ağırlıklar eşleştiriliyor (DualDDetect → DDetect) ...")
    src_sd = train_model.state_dict()
    dst_sd = model.state_dict()

    matched = 0
    skipped = 0
    idx = 0

    for k, v in dst_sd.items():
        # Mevcut idx'i bul
        if "model.{}.".format(idx) not in k:
            # Yeni idx'e geç
            found = False
            for try_idx in range(idx + 1, 100):
                if "model.{}.".format(try_idx) in k:
                    idx = try_idx
                    found = True
                    break
            if not found:
                skipped += 1
                continue

        # Backbone + main head katmanları (idx < 22)
        if idx < 22:
            # gelan-m idx → yolov9-m idx+1 (Silence offset)
            kr = k.replace("model.{}.".format(idx), "model.{}.".format(idx + 1))
            if kr in src_sd:
                dst_sd[k].zero_()
                dst_sd[k].add_(src_sd[kr])
                matched += 1
            else:
                print(f"    UYARI: {kr} kaynak modelde bulunamadı (hedef: {k})")
                skipped += 1

        # Detection head (idx >= 22): DDetect ← DualDDetect ana dal
        elif "model.{}.cv2.".format(idx) in k:
            # DDetect.cv2 ← DualDDetect.cv4 (ana inference box head)
            kr = k.replace(
                "model.{}.cv2.".format(idx),
                "model.{}.cv4.".format(idx + 16),
            )
            if kr in src_sd:
                dst_sd[k].zero_()
                dst_sd[k].add_(src_sd[kr])
                matched += 1
            else:
                print(f"    UYARI: {kr} kaynak modelde bulunamadı (hedef: {k})")
                skipped += 1

        elif "model.{}.cv3.".format(idx) in k:
            # DDetect.cv3 ← DualDDetect.cv5 (ana inference cls head)
            kr = k.replace(
                "model.{}.cv3.".format(idx),
                "model.{}.cv5.".format(idx + 16),
            )
            if kr in src_sd:
                dst_sd[k].zero_()
                dst_sd[k].add_(src_sd[kr])
                matched += 1
            else:
                print(f"    UYARI: {kr} kaynak modelde bulunamadı (hedef: {k})")
                skipped += 1

        elif "model.{}.dfl.".format(idx) in k:
            # DDetect.dfl ← DualDDetect.dfl2 (ana inference dfl)
            kr = k.replace(
                "model.{}.dfl.".format(idx),
                "model.{}.dfl2.".format(idx + 16),
            )
            if kr in src_sd:
                dst_sd[k].zero_()
                dst_sd[k].add_(src_sd[kr])
                matched += 1
            else:
                print(f"    UYARI: {kr} kaynak modelde bulunamadı (hedef: {k})")
                skipped += 1

        else:
            skipped += 1

    print(f"    Eşleşen: {matched} | Atlanan: {skipped}")

    if matched == 0:
        print("HATA: Hiçbir ağırlık eşleşmedi! Model config'i kontrol edin.")
        sys.exit(1)

    # ── 4. Kaydet ──
    # output_path'i proje köküne göre çözümle
    if not os.path.isabs(output_path):
        output_path = os.path.join(PROJECT_ROOT, output_path)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    print(f"[4/5] Reparameterize model kaydediliyor: {output_path}")
    _ = model.eval()
    m_ckpt = {
        "model": model.half(),
        "optimizer": None,
        "best_fitness": None,
        "ema": None,
        "updates": None,
        "opt": None,
        "git": None,
        "date": None,
        "epoch": -1,
    }
    torch.save(m_ckpt, output_path)

    # ── 5. Doğrulama ──
    print("[5/5] Doğrulama ...")
    check = torch.load(output_path, map_location="cpu", weights_only=False)
    check_model = check["model"].float().eval()

    # Detection head tipini kontrol et
    last_layer = list(check_model.model.children())[-1]
    head_type = type(last_layer).__name__

    print(f"    Detection head: {head_type}")
    print(f"    Beklenen: DDetect")

    if head_type == "DDetect":
        print("    ✅ Reparameterization BAŞARILI!")
    elif head_type == "DualDDetect":
        print("    ❌ HATA: Hâlâ DualDDetect! Config'i kontrol edin.")
        sys.exit(1)
    else:
        print(f"    ⚠️  Beklenmeyen head tipi: {head_type}")

    # Dummy inference
    dummy = torch.randn(1, 3, 1280, 1280)
    with torch.no_grad():
        out = check_model(dummy)
    if isinstance(out, (tuple, list)):
        shape = out[0].shape
    else:
        shape = out.shape
    print(f"    Output shape: {shape}")
    print(f"    Beklenen: [1, {nc + 4}, N]  (N = anchor sayısı)")

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLOv9-M → GELAN-M reparameterization"
    )
    parser.add_argument(
        "--weights", type=str, required=True,
        help="Eğitilmiş yolov9-m .pt dosyası (DualDDetect)",
    )
    parser.add_argument(
        "--output", type=str, required=True,
        help="Çıktı dosyası (.pt)",
    )
    parser.add_argument(
        "--nc", type=int, required=True,
        help="Sınıf sayısı",
    )
    args = parser.parse_args()
    reparameterize(args.weights, args.output, args.nc)
