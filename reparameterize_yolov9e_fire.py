"""
YOLOv9-E Fire/Smoke Model — Reparameterization Script
=====================================================
DualDDetect (yolov9-e.yaml) → DDetect (gelan-e.yaml)

Kullanım:
    Bu scripti yolov9 repo kök dizininde çalıştır:
    
    cd /path/to/yolov9
    python reparameterize_yolov9e_fire.py \
        --weights ./runs/train/fire_e/weights/best.pt \
        --output  ./fire_e_reparam.pt \
        --nc 2

Mapping mantığı:
    yolov9-e.yaml ve gelan-e.yaml'da Silence katmanı idx=0'da bulunuyor.
    Bu yüzden backbone katmanları 1:1 eşleşir (offset yok).
    
    yolov9-e head'de auxiliary branch (29-35) + main branch (36-48) var.
    gelan-e head'de sadece main branch (29-41) var.
    Bu yüzden head katmanları için +7 offset gerekir (auxiliary branch boyutu).
    
    gelan-e layer idx  →  yolov9-e layer idx
    ──────────────────────────────────────────
    0..28  (backbone)    →  0..28   (offset yok, 1:1)
    29..41 (main head)   →  36..48  (+7 offset, auxiliary branch kayması)
    42     (DDetect)     →  49      (DualDDetect, +7 offset)
    
    DualDDetect weight mapping (ana inference dalı):
    gelan DDetect.cv2   ←  yolov9 DualDDetect.cv4   (ana dal box head)
    gelan DDetect.cv3   ←  yolov9 DualDDetect.cv5   (ana dal cls head)  
    gelan DDetect.dfl   ←  yolov9 DualDDetect.dfl2  (ana dal dfl)
"""

import argparse
import sys
import torch

# yolov9 repo'nun path'inde olmalıyız
try:
    from models.yolo import Model
except ImportError:
    print("HATA: Bu scripti yolov9 repo kök dizininde çalıştırın!")
    print("  cd /path/to/yolov9 && python reparameterize_yolov9e_fire.py ...")
    sys.exit(1)


# ── Sabitler (E modeli) ──
BACKBONE_END = 29       # gelan-e backbone: idx 0..28
HEAD_END = 42           # gelan-e head: idx 29..41, DDetect: idx 42
HEAD_OFFSET = 7         # auxiliary branch boyutu (yolov9-e: 29-35)
BACKBONE_OFFSET = 0     # her iki modelde de Silence var → offset yok


def reparameterize(weights_path: str, output_path: str, nc: int = 2):
    device = torch.device("cpu")

    # ── 1. Boş GELAN-E modeli oluştur (inference-only mimari) ──
    cfg = "./models/detect/gelan-e.yaml"
    print(f"[1/5] GELAN-E modeli oluşturuluyor (cfg={cfg}, nc={nc}) ...")
    model = Model(cfg, ch=3, nc=nc, anchors=3)
    model = model.to(device).float()
    _ = model.eval()

    # ── 2. Eğitilmiş YOLOv9-E checkpoint'i yükle ──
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

        # ── Backbone katmanları (idx < 29): 1:1 eşleşme ──
        if idx < BACKBONE_END:
            kr = k.replace(
                "model.{}.".format(idx),
                "model.{}.".format(idx + BACKBONE_OFFSET),
            )
            if kr in src_sd:
                dst_sd[k].zero_()
                dst_sd[k].add_(src_sd[kr])
                matched += 1
            else:
                print(f"    UYARI: {kr} kaynak modelde bulunamadı (hedef: {k})")
                skipped += 1

        # ── Head katmanları (29 <= idx < 42): +7 offset ──
        elif idx < HEAD_END:
            kr = k.replace(
                "model.{}.".format(idx),
                "model.{}.".format(idx + HEAD_OFFSET),
            )
            if kr in src_sd:
                dst_sd[k].zero_()
                dst_sd[k].add_(src_sd[kr])
                matched += 1
            else:
                print(f"    UYARI: {kr} kaynak modelde bulunamadı (hedef: {k})")
                skipped += 1

        # ── Detection head (idx >= 42): DDetect ← DualDDetect ana dal ──
        elif "model.{}.cv2.".format(idx) in k:
            # DDetect.cv2 ← DualDDetect.cv4 (ana inference box head)
            kr = k.replace(
                "model.{}.cv2.".format(idx),
                "model.{}.cv4.".format(idx + HEAD_OFFSET),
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
                "model.{}.cv5.".format(idx + HEAD_OFFSET),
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
                "model.{}.dfl2.".format(idx + HEAD_OFFSET),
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
    dummy = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        out = check_model(dummy)
    if isinstance(out, (tuple, list)):
        shape = out[0].shape
    else:
        shape = out.shape
    print(f"    Output shape: {shape}")
    print(f"    Beklenen: [1, {nc + 4}, N]  (N = anchor sayısı)")
    print()
    print("Sonraki adım:")
    print(f"  python export.py --weights {output_path} --include onnx --img 640 --simplify")

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="YOLOv9-E → GELAN-E reparameterization (fire/smoke)"
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Eğitilmiş yolov9-e .pt dosyası (DualDDetect)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./fire_e_reparam.pt",
        help="Çıktı dosyası (DDetect, varsayılan: ./fire_e_reparam.pt)",
    )
    parser.add_argument(
        "--nc",
        type=int,
        default=2,
        help="Sınıf sayısı (varsayılan: 2 → smoke, fire)",
    )
    args = parser.parse_args()
    reparameterize(args.weights, args.output, args.nc)
