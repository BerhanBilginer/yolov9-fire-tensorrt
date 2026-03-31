#!/usr/bin/env python3
"""
YOLOv9 Fire/Smoke Detection - Automated Model Conversion Pipeline
================================================================
PT → ONNX → TensorRT dönüşümünü tek seferde yapar.

Kullanım:
    python convert_model.py --weights fire.pt --model m --nc 2
    python convert_model.py --weights fire_e.pt --model e --nc 2 --img 640
"""

import argparse
import os
import sys
import subprocess
import time
from pathlib import Path


class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    END = '\033[0m'
    BOLD = '\033[1m'


def print_header(text):
    print(f"\n{Colors.HEADER}{'═' * 60}{Colors.END}")
    print(f"{Colors.HEADER}{text:^60}{Colors.END}")
    print(f"{Colors.HEADER}{'═' * 60}{Colors.END}\n")


def print_step(step, total, text):
    print(f"{Colors.YELLOW}[{step}/{total}]{Colors.END} {text}")


def print_success(text):
    print(f"{Colors.GREEN}✓{Colors.END} {text}")


def print_error(text):
    print(f"{Colors.RED}✗{Colors.END} {text}")


def print_info(text):
    print(f"{Colors.CYAN}→{Colors.END} {text}")


def run_command(cmd, cwd=None, description=""):
    """Komutu çalıştır ve çıktıyı göster."""
    if description:
        print_info(description)
    
    print(f"{Colors.CYAN}$ {' '.join(cmd)}{Colors.END}")
    
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True
        )
        if result.stdout:
            print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print_error(f"Komut başarısız: {e}")
        if e.stderr:
            print(e.stderr)
        return False


def check_file(filepath, description=""):
    """Dosya varlığını kontrol et."""
    if os.path.exists(filepath):
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        print_success(f"{description or filepath} ({size_mb:.2f} MB)")
        return True
    else:
        print_error(f"{description or filepath} bulunamadı!")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="YOLOv9 Fire/Smoke Model - Otomatik Dönüşüm Pipeline"
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Eğitilmiş YOLOv9 model dosyası (.pt)"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["m", "e"],
        required=True,
        help="Model tipi: m (YOLOv9-M) veya e (YOLOv9-E)"
    )
    parser.add_argument(
        "--nc",
        type=int,
        default=2,
        help="Sınıf sayısı (varsayılan: 2)"
    )
    parser.add_argument(
        "--img",
        type=int,
        default=None,
        help="Görüntü boyutu (varsayılan: M için 1280, E için 640)"
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="TensorRT için FP16 precision kullan (varsayılan: FP32)"
    )
    parser.add_argument(
        "--skip-reparam",
        action="store_true",
        help="Reparameterization adımını atla (zaten yapılmışsa)"
    )
    parser.add_argument(
        "--skip-onnx",
        action="store_true",
        help="ONNX export adımını atla (zaten yapılmışsa)"
    )
    parser.add_argument(
        "--skip-trt",
        action="store_true",
        help="TensorRT conversion adımını atla"
    )
    
    args = parser.parse_args()
    
    # Varsayılan görüntü boyutu
    if args.img is None:
        args.img = 1280 if args.model == "m" else 640
    
    # Dosya isimleri
    base_name = Path(args.weights).stem
    reparam_pt = f"{base_name}_reparam.pt"
    onnx_file = f"{base_name}_reparam.onnx"
    precision = "fp16" if args.fp16 else "fp32"
    trt_engine = f"{base_name}_reparam_{precision}.engine"
    
    # Başlangıç
    print_header("YOLOv9 Fire/Smoke Detection - Model Dönüşümü")
    print(f"{Colors.BOLD}Model:{Colors.END} YOLOv9-{args.model.upper()}")
    print(f"{Colors.BOLD}Weights:{Colors.END} {args.weights}")
    print(f"{Colors.BOLD}Classes:{Colors.END} {args.nc}")
    print(f"{Colors.BOLD}Image Size:{Colors.END} {args.img}")
    print(f"{Colors.BOLD}Precision:{Colors.END} {precision.upper()}")
    
    # Kontroller
    print_header("Ön Kontroller")
    
    if not check_file(args.weights, "Kaynak model"):
        sys.exit(1)
    
    if not os.path.exists("yolov9"):
        print_error("yolov9 klasörü bulunamadı!")
        print_info("Lütfen önce setup.sh scriptini çalıştırın")
        sys.exit(1)
    
    # Reparameterization script kontrolü
    reparam_script = f"reparameterize_yolov9{args.model}_fire.py"
    if not check_file(reparam_script, f"Reparameterization script ({args.model.upper()})"):
        print_error(f"{reparam_script} bulunamadı!")
        sys.exit(1)
    
    total_steps = 3
    current_step = 0
    
    # ── ADIM 1: Reparameterization ──
    if not args.skip_reparam:
        current_step += 1
        print_header(f"Adım {current_step}/{total_steps}: Reparameterization (YOLOv9 → GELAN)")
        
        print_info(f"YOLOv9-{args.model.upper()} → GELAN-{args.model.upper()} dönüşümü...")
        
        cmd = [
            "python",
            reparam_script,
            "--weights", args.weights,
            "--output", reparam_pt,
            "--nc", str(args.nc)
        ]
        
        if not run_command(cmd, cwd=".", description="Reparameterization başlatılıyor..."):
            sys.exit(1)
        
        if not check_file(reparam_pt, "Reparameterized model"):
            sys.exit(1)
    else:
        print_info(f"Reparameterization atlandı (--skip-reparam)")
        if not check_file(reparam_pt):
            print_error(f"{reparam_pt} bulunamadı! --skip-reparam kullanmayın.")
            sys.exit(1)
    
    # ── ADIM 2: ONNX Export ──
    if not args.skip_onnx:
        current_step += 1
        print_header(f"Adım {current_step}/{total_steps}: ONNX Export")
        
        print_info(f"PT → ONNX dönüşümü (img={args.img})...")
        
        cmd = [
            "python", "export.py",
            "--weights", f"../{reparam_pt}",
            "--include", "onnx",
            "--img", str(args.img),
            "--simplify"
        ]
        
        if not run_command(cmd, cwd="yolov9", description="ONNX export başlatılıyor..."):
            sys.exit(1)
        
        if not check_file(onnx_file, "ONNX model"):
            sys.exit(1)
    else:
        print_info(f"ONNX export atlandı (--skip-onnx)")
        if not check_file(onnx_file):
            print_error(f"{onnx_file} bulunamadı! --skip-onnx kullanmayın.")
            sys.exit(1)
    
    # ── ADIM 3: TensorRT Conversion ──
    if not args.skip_trt:
        current_step += 1
        print_header(f"Adım {current_step}/{total_steps}: TensorRT Conversion")
        
        print_info(f"ONNX → TensorRT ({precision.upper()})...")
        
        cmd = [
            "trtexec",
            f"--onnx={onnx_file}",
            f"--saveEngine={trt_engine}",
            "--verbose"
        ]
        
        if args.fp16:
            cmd.append("--fp16")
        else:
            cmd.append("--fp32")
        
        if not run_command(cmd, cwd=".", description="TensorRT conversion başlatılıyor..."):
            print_error("TensorRT conversion başarısız!")
            print_info("trtexec kurulu değilse: https://docs.nvidia.com/deeplearning/tensorrt/install-guide/index.html")
            sys.exit(1)
        
        if not check_file(trt_engine, "TensorRT engine"):
            sys.exit(1)
    else:
        print_info(f"TensorRT conversion atlandı (--skip-trt)")
    
    # ── Özet ──
    print_header("✓ Dönüşüm Tamamlandı!")
    
    print(f"\n{Colors.BOLD}Oluşturulan Dosyalar:{Colors.END}")
    if not args.skip_reparam:
        print(f"  • {Colors.GREEN}{reparam_pt}{Colors.END} - Reparameterized PT model")
    if not args.skip_onnx:
        print(f"  • {Colors.GREEN}{onnx_file}{Colors.END} - ONNX model")
    if not args.skip_trt:
        print(f"  • {Colors.GREEN}{trt_engine}{Colors.END} - TensorRT engine")
    
    print(f"\n{Colors.BOLD}Sonraki Adım: Test{Colors.END}")
    print(f"  python test_all_models.py")
    print(f"  # IMAGE_PATH'i test_all_models.py içinde ayarlayın")
    print()


if __name__ == "__main__":
    main()
