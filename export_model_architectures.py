"""
Model iskeletlerini (architecture) JSON dosyalarına yazdırır.
PT, ONNX ve TensorRT modellerinin katman yapılarını çıkarır.
"""

import os
import sys
import json
import torch
import onnx
import tensorrt as trt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLOV9_DIR = os.path.join(BASE_DIR, "yolov9")
sys.path.insert(0, YOLOV9_DIR)

PT_WEIGHTS = os.path.join(BASE_DIR, "fire_reparam.pt")
ONNX_WEIGHTS = os.path.join(BASE_DIR, "fire_reparam.onnx")
TRT_ENGINE = os.path.join(BASE_DIR, "fire_reparam_fp32.engine")
OUTPUT_DIR = os.path.join(BASE_DIR, "model_architectures")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  1) PyTorch Model Architecture
# ═══════════════════════════════════════════════════════════════════════════════

def export_pt_architecture(weights_path):
    """PT modelinin iskeletini JSON'a yaz."""
    print("\n" + "="*60)
    print("  PyTorch Model Architecture")
    print("="*60)
    
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    model = ckpt.get("ema") or ckpt["model"]
    model = model.float().eval()
    
    architecture = {
        "model_type": "PyTorch",
        "source_file": os.path.basename(weights_path),
        "num_classes": getattr(model, "nc", None),
        "class_names": getattr(model, "names", None),
        "layers": []
    }
    
    # Model katmanlarını topla
    for idx, module in enumerate(model.model):
        layer_info = {
            "index": idx,
            "type": type(module).__name__,
            "module": str(module.__class__.__module__),
        }
        
        # Parametreleri say
        num_params = sum(p.numel() for p in module.parameters())
        layer_info["num_parameters"] = num_params
        
        # Eğer 'f' (from) özelliği varsa
        if hasattr(module, "f"):
            layer_info["from"] = module.f
        
        # Eğer 'i', 'type' gibi özellikler varsa
        if hasattr(module, "i"):
            layer_info["layer_id"] = module.i
        if hasattr(module, "type"):
            layer_info["layer_type"] = module.type
        
        # Bazı modüllerin özel özellikleri
        if hasattr(module, "stride"):
            layer_info["stride"] = str(module.stride)
        if hasattr(module, "anchors"):
            layer_info["anchors"] = str(module.anchors)
        if hasattr(module, "nl"):
            layer_info["num_layers"] = module.nl
        
        architecture["layers"].append(layer_info)
    
    # State dict bilgisi
    state_dict = model.state_dict()
    architecture["total_parameters"] = sum(p.numel() for p in model.parameters())
    architecture["state_dict_keys"] = len(state_dict)
    
    # İlk 10 state dict anahtarı
    architecture["sample_state_dict_keys"] = list(state_dict.keys())[:10]
    
    output_path = os.path.join(OUTPUT_DIR, "pt_architecture.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(architecture, f, indent=2, ensure_ascii=False)
    
    print(f"  Katman sayısı: {len(architecture['layers'])}")
    print(f"  Toplam parametre: {architecture['total_parameters']:,}")
    print(f"  Kaydedildi: {output_path}")
    
    return architecture


# ═══════════════════════════════════════════════════════════════════════════════
#  2) ONNX Model Architecture
# ═══════════════════════════════════════════════════════════════════════════════

def export_onnx_architecture(onnx_path):
    """ONNX modelinin iskeletini JSON'a yaz."""
    print("\n" + "="*60)
    print("  ONNX Model Architecture")
    print("="*60)
    
    model = onnx.load(onnx_path)
    graph = model.graph
    
    architecture = {
        "model_type": "ONNX",
        "source_file": os.path.basename(onnx_path),
        "ir_version": model.ir_version,
        "opset_version": model.opset_import[0].version if model.opset_import else None,
        "producer_name": model.producer_name,
        "producer_version": model.producer_version,
        "inputs": [],
        "outputs": [],
        "nodes": [],
        "initializers": []
    }
    
    # Input tensors
    for inp in graph.input:
        input_info = {
            "name": inp.name,
            "type": inp.type.tensor_type.elem_type,
            "shape": [dim.dim_value if dim.dim_value > 0 else dim.dim_param 
                     for dim in inp.type.tensor_type.shape.dim]
        }
        architecture["inputs"].append(input_info)
    
    # Output tensors
    for out in graph.output:
        output_info = {
            "name": out.name,
            "type": out.type.tensor_type.elem_type,
            "shape": [dim.dim_value if dim.dim_value > 0 else dim.dim_param 
                     for dim in out.type.tensor_type.shape.dim]
        }
        architecture["outputs"].append(output_info)
    
    # Nodes (operators)
    for idx, node in enumerate(graph.node):
        node_info = {
            "index": idx,
            "op_type": node.op_type,
            "name": node.name,
            "inputs": list(node.input),
            "outputs": list(node.output),
            "attributes": {}
        }
        
        # Attributes
        for attr in node.attribute:
            attr_name = attr.name
            if attr.HasField("f"):
                node_info["attributes"][attr_name] = attr.f
            elif attr.HasField("i"):
                node_info["attributes"][attr_name] = attr.i
            elif attr.HasField("s"):
                node_info["attributes"][attr_name] = attr.s.decode("utf-8")
            elif attr.ints:
                node_info["attributes"][attr_name] = list(attr.ints)
            elif attr.floats:
                node_info["attributes"][attr_name] = list(attr.floats)
        
        architecture["nodes"].append(node_info)
    
    # Initializers (weights)
    for init in graph.initializer:
        init_info = {
            "name": init.name,
            "data_type": init.data_type,
            "dims": list(init.dims),
            "size": int(sum(init.dims)) if init.dims else 0
        }
        architecture["initializers"].append(init_info)
    
    architecture["num_nodes"] = len(architecture["nodes"])
    architecture["num_initializers"] = len(architecture["initializers"])
    
    output_path = os.path.join(OUTPUT_DIR, "onnx_architecture.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(architecture, f, indent=2, ensure_ascii=False)
    
    print(f"  Node sayısı: {architecture['num_nodes']}")
    print(f"  Initializer sayısı: {architecture['num_initializers']}")
    print(f"  Kaydedildi: {output_path}")
    
    return architecture


# ═══════════════════════════════════════════════════════════════════════════════
#  3) TensorRT Engine Architecture
# ═══════════════════════════════════════════════════════════════════════════════

def export_trt_architecture(engine_path):
    """TensorRT engine iskeletini JSON'a yaz."""
    print("\n" + "="*60)
    print("  TensorRT Engine Architecture")
    print("="*60)
    
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, "rb") as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    
    architecture = {
        "model_type": "TensorRT",
        "source_file": os.path.basename(engine_path),
        "num_io_tensors": engine.num_io_tensors,
        "num_layers": engine.num_layers,
        "tensors": []
    }
    
    # Tensor bilgileri
    for i in range(engine.num_io_tensors):
        tensor_name = engine.get_tensor_name(i)
        tensor_info = {
            "index": i,
            "name": tensor_name,
            "shape": list(engine.get_tensor_shape(tensor_name)),
            "dtype": str(engine.get_tensor_dtype(tensor_name)),
            "mode": str(engine.get_tensor_mode(tensor_name)),
        }
        
        # Format bilgisi
        try:
            tensor_info["format"] = str(engine.get_tensor_format(tensor_name))
        except:
            tensor_info["format"] = "N/A"
        
        # Vectorized dim
        try:
            tensor_info["vectorized_dim"] = engine.get_tensor_vectorized_dim(tensor_name)
        except:
            pass
        
        # Components per element
        try:
            tensor_info["components_per_element"] = engine.get_tensor_components_per_element(tensor_name)
        except:
            pass
        
        architecture["tensors"].append(tensor_info)
    
    output_path = os.path.join(OUTPUT_DIR, "trt_architecture.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(architecture, f, indent=2, ensure_ascii=False)
    
    print(f"  Layer sayısı: {architecture['num_layers']}")
    print(f"  IO Tensor sayısı: {architecture['num_io_tensors']}")
    print(f"  Kaydedildi: {output_path}")
    
    return architecture


# ═══════════════════════════════════════════════════════════════════════════════
#  Ana çalıştırma
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n" + "#"*60)
    print("  Model Architecture Exporter")
    print("#"*60)
    
    results = {}
    
    # 1) PyTorch
    if os.path.exists(PT_WEIGHTS):
        results["PT"] = export_pt_architecture(PT_WEIGHTS)
    else:
        print(f"\nUYARI: {PT_WEIGHTS} bulunamadı")
    
    # 2) ONNX
    if os.path.exists(ONNX_WEIGHTS):
        results["ONNX"] = export_onnx_architecture(ONNX_WEIGHTS)
    else:
        print(f"\nUYARI: {ONNX_WEIGHTS} bulunamadı")
    
    # 3) TensorRT
    if os.path.exists(TRT_ENGINE):
        results["TRT"] = export_trt_architecture(TRT_ENGINE)
    else:
        print(f"\nUYARI: {TRT_ENGINE} bulunamadı")
    
    # Özet
    print("\n" + "="*60)
    print("  ÖZET")
    print("="*60)
    print(f"  Çıktı dizini: {OUTPUT_DIR}/")
    for name in results:
        print(f"    {name}_architecture.json")
    print()


if __name__ == "__main__":
    main()
