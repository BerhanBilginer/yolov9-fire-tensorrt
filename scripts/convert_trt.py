"""
ONNX → TensorRT Engine Conversion
===================================
TensorRT Python API kullanarak ONNX modelini TensorRT engine'e dönüştürür.

Kullanım:
    python scripts/convert_trt.py \
        --onnx models/helmet/onnx/helmet_reparam.onnx \
        --output models/helmet/trt/helmet_reparam_fp32.engine \
        --workspace 4
"""

import argparse
import os
import sys

try:
    import tensorrt as trt
except ImportError:
    print("HATA: tensorrt paketi bulunamadı!")
    print("  pip install tensorrt")
    sys.exit(1)


def convert_onnx_to_trt(onnx_path: str, output_path: str, workspace_gb: int = 4, fp16: bool = False):
    if not os.path.isfile(onnx_path):
        print(f"HATA: ONNX dosyası bulunamadı: {onnx_path}")
        sys.exit(1)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    print(f"[1/3] ONNX model yükleniyor: {onnx_path}")
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"  HATA: {parser.get_error(i)}")
            sys.exit(1)

    print(f"[2/3] TensorRT engine oluşturuluyor (workspace={workspace_gb}GB, {'FP16' if fp16 else 'FP32'})...")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)

    if fp16:
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            print("  FP16 modu aktif")
        else:
            print("  UYARI: Platform FP16 desteklemiyor, FP32 ile devam ediliyor")

    engine = builder.build_serialized_network(network, config)
    if engine is None:
        print("HATA: TensorRT engine oluşturulamadı!")
        sys.exit(1)

    print(f"[3/3] Engine kaydediliyor: {output_path}")
    with open(output_path, "wb") as f:
        f.write(engine)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  ✅ TensorRT engine oluşturuldu ({size_mb:.1f} MB)")

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ONNX → TensorRT Engine Conversion")
    parser.add_argument("--onnx", type=str, required=True, help="ONNX model dosyası")
    parser.add_argument("--output", type=str, required=True, help="Çıktı engine dosyası (.engine)")
    parser.add_argument("--workspace", type=int, default=4, help="Workspace boyutu GB (varsayılan: 4)")
    parser.add_argument("--fp16", action="store_true", help="FP16 precision kullan")
    args = parser.parse_args()

    convert_onnx_to_trt(args.onnx, args.output, args.workspace, args.fp16)
