"""
Üç model formatını (PT, ONNX, TensorRT) aynı görüntü üzerinde test eder.
Sonuçları yan yana karşılaştırma için kaydeder.
"""

import os
import sys
import time
import ctypes
import numpy as np
import cv2

# ── Sabitler ──
IMAGE_PATH = "test/helmet/img10.jpg"
PT_WEIGHTS = "models/helmet/reparam_pt/helmet_reparam.pt"
ONNX_WEIGHTS = "models/helmet/onnx/helmet_reparam.onnx"
TRT_ENGINE = "models/helmet/trt/helmet_reparam_fp32.engine"
IMG_SIZE = 1280
CONF_THRES = 0.25
IOU_THRES = 0.45
CLASSES = {1: "helmet", 3: "no_helmet"}
COLORS = {1: (200, 200, 0), 3: (0, 0, 255)}  # BGR: helmet=cyan-ish, no_helmet=red

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLOV9_DIR = os.path.join(BASE_DIR, "yolov9")


# ═══════════════════════════════════════════════════════════════════════════════
#  Ortak yardımcı fonksiyonlar
# ═══════════════════════════════════════════════════════════════════════════════

def letterbox(img, new_shape=1280, color=(114, 114, 114)):
    """Görüntüyü letterbox ile yeniden boyutlandır (tam kare çıktı)."""
    shape = img.shape[:2]  # h, w
    r = min(new_shape / shape[0], new_shape / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = (new_shape - new_unpad[0]) / 2.0
    dh = (new_shape - new_unpad[1]) / 2.0
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=color)
    return img, r, (dw, dh)


def preprocess(img_bgr, img_size=1280):
    """BGR görüntüyü model girdisine dönüştür: (1,3,H,W) float32, 0-1."""
    img_lb, ratio, (dw, dh) = letterbox(img_bgr, img_size)
    img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
    blob = img_rgb.astype(np.float32) / 255.0
    blob = blob.transpose(2, 0, 1)[np.newaxis, ...]  # (1,3,H,W)
    return blob, ratio, (dw, dh)


def xywh2xyxy(x):
    """(cx, cy, w, h) → (x1, y1, x2, y2)"""
    y = np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def nms_numpy(boxes, scores, iou_thres):
    """Pure-numpy NMS."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-16)
        inds = np.where(iou <= iou_thres)[0]
        order = order[inds + 1]
    return np.array(keep)


def postprocess(output, conf_thres, iou_thres, ratio, dw, dh, orig_shape):
    """
    YOLOv9 raw çıktısını işler.
    output shape: (1, 6, 33600) → transpose → (33600, 6)
    İlk 4: bbox (cx, cy, w, h), sonraki nc: sınıf skorları
    """
    # (1, 6, N) → (N, 6)
    if output.shape[1] < output.shape[2]:
        output = output.transpose(0, 2, 1)
    preds = output[0]  # (N, 6)

    # Sınıf skorları
    num_classes = preds.shape[1] - 4
    boxes = preds[:, :4]
    class_scores = preds[:, 4:]

    # Her kutu için en yüksek sınıf skoru
    max_scores = class_scores.max(axis=1)
    max_cls = class_scores.argmax(axis=1)

    # Confidence filtresi
    mask = max_scores > conf_thres
    boxes = boxes[mask]
    max_scores = max_scores[mask]
    max_cls = max_cls[mask]

    if len(boxes) == 0:
        return []

    # xywh → xyxy
    boxes_xyxy = xywh2xyxy(boxes)

    # Sınıf bazlı NMS
    detections = []
    for cls_id in np.unique(max_cls):
        cls_mask = max_cls == cls_id
        cls_boxes = boxes_xyxy[cls_mask]
        cls_scores = max_scores[cls_mask]
        keep = nms_numpy(cls_boxes, cls_scores, iou_thres)
        for k in keep:
            detections.append({
                "bbox": cls_boxes[k],
                "score": cls_scores[k],
                "class": int(cls_id),
            })

    # Koordinatları orijinal görüntü boyutuna geri ölçekle
    oh, ow = orig_shape[:2]
    for det in detections:
        b = det["bbox"]
        b[0] = (b[0] - dw) / ratio
        b[1] = (b[1] - dh) / ratio
        b[2] = (b[2] - dw) / ratio
        b[3] = (b[3] - dh) / ratio
        b[0] = np.clip(b[0], 0, ow)
        b[1] = np.clip(b[1], 0, oh)
        b[2] = np.clip(b[2], 0, ow)
        b[3] = np.clip(b[3], 0, oh)

    return detections


def draw_detections(img, detections, title=""):
    """Tespit edilen kutuları görüntüye çiz."""
    vis = img.copy()
    for det in detections:
        x1, y1, x2, y2 = det["bbox"].astype(int)
        cls_id = det["class"]
        score = det["score"]
        color = COLORS.get(cls_id, (0, 255, 0))
        label = f"{CLASSES.get(cls_id, cls_id)} {score:.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)
        cv2.putText(vis, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if title:
        cv2.putText(vis, title, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    return vis


def print_detections(detections, model_name):
    """Tespitleri yazdır."""
    print(f"\n{'='*60}")
    print(f"  {model_name}")
    print(f"{'='*60}")
    if not detections:
        print("  Tespit yok (conf > {:.1f})".format(CONF_THRES))
    for i, det in enumerate(detections):
        cls_name = CLASSES.get(det['class'], det['class'])
        x1, y1, x2, y2 = det['bbox'].astype(int)
        print(f"  [{i}] {cls_name}: {det['score']:.4f}  "
              f"bbox=({x1},{y1},{x2},{y2})")


# ═══════════════════════════════════════════════════════════════════════════════
#  1) PyTorch (.pt) — yolov9/detect.py kullanarak
# ═══════════════════════════════════════════════════════════════════════════════

def test_pt(image_path, weights_path, output_dir):
    """PT modelini yolov9/detect.py ile çalıştır, sonucu oku."""
    print("\n" + "#" * 60)
    print("  TEST: PyTorch (.pt)")
    print("#" * 60)

    out_dir = os.path.join(output_dir, "pt_result")

    sys.path.insert(0, YOLOV9_DIR)
    old_cwd = os.getcwd()
    os.chdir(YOLOV9_DIR)

    try:
        from detect import run as detect_run
        t0 = time.time()
        detect_run(
            weights=weights_path,
            source=image_path,
            imgsz=[IMG_SIZE, IMG_SIZE],
            conf_thres=CONF_THRES,
            iou_thres=IOU_THRES,
            project=out_dir,
            name="",
            exist_ok=True,
            save_txt=True,
            save_conf=True,
        )
        t1 = time.time()
        print(f"  PT toplam süre: {(t1-t0)*1000:.1f} ms")
    finally:
        os.chdir(old_cwd)

    # Sonuçları oku
    basename = os.path.splitext(os.path.basename(image_path))[0]
    txt_path = os.path.join(out_dir, "labels", f"{basename}.txt")
    img_path = os.path.join(out_dir, os.path.basename(image_path))

    detections = []
    orig = cv2.imread(image_path)
    oh, ow = orig.shape[:2]
    if os.path.exists(txt_path):
        with open(txt_path) as f:
            for line in f:
                parts = line.strip().split()
                cls_id = int(parts[0])
                cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                conf = float(parts[5]) if len(parts) > 5 else 1.0
                x1 = (cx - w / 2) * ow
                y1 = (cy - h / 2) * oh
                x2 = (cx + w / 2) * ow
                y2 = (cy + h / 2) * oh
                detections.append({
                    "bbox": np.array([x1, y1, x2, y2]),
                    "score": conf,
                    "class": cls_id,
                })

    print_detections(detections, "PyTorch (.pt)")

    # Annotated görüntüyü kaydet
    if os.path.exists(img_path):
        import shutil
        dst = os.path.join(output_dir, "result_pt.png")
        shutil.copy2(img_path, dst)
        print(f"  Kaydedildi: {dst}")

    return detections


# ═══════════════════════════════════════════════════════════════════════════════
#  2) ONNX Runtime
# ═══════════════════════════════════════════════════════════════════════════════

def test_onnx(image_path, onnx_path, output_dir):
    """ONNX Runtime ile inference."""
    print("\n" + "#" * 60)
    print("  TEST: ONNX Runtime")
    print("#" * 60)

    import onnxruntime as ort

    orig = cv2.imread(image_path)
    blob, ratio, (dw, dh) = preprocess(orig, IMG_SIZE)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name

    # Warmup
    sess.run(None, {input_name: blob})

    t0 = time.time()
    outputs = sess.run(None, {input_name: blob})
    t1 = time.time()
    print(f"  ONNX inference süresi: {(t1-t0)*1000:.1f} ms")

    output = outputs[0]  # (1, 6, 33600)
    detections = postprocess(output, CONF_THRES, IOU_THRES, ratio, dw, dh, orig.shape)
    print_detections(detections, "ONNX Runtime")

    vis = draw_detections(orig, detections, "ONNX")
    dst = os.path.join(output_dir, "result_onnx.png")
    cv2.imwrite(dst, vis)
    print(f"  Kaydedildi: {dst}")

    return detections


# ═══════════════════════════════════════════════════════════════════════════════
#  3) TensorRT
# ═══════════════════════════════════════════════════════════════════════════════

def test_trt(image_path, engine_path, output_dir):
    """TensorRT engine ile inference."""
    print("\n" + "#" * 60)
    print("  TEST: TensorRT (.engine)")
    print("#" * 60)

    import tensorrt as trt

    # cudart'ı yükle
    cudart_path = os.path.join(
        os.path.dirname(os.path.abspath(trt.__file__)),
        "..", "cuda_runtime", "lib", "libcudart.so.12"
    )
    if not os.path.exists(cudart_path):
        # fallback
        import glob
        candidates = glob.glob(
            os.path.join(sys.prefix, "lib/python*/site-packages/nvidia/cuda_runtime/lib/libcudart.so*")
        ) + glob.glob(
            os.path.join(os.path.dirname(os.path.abspath(trt.__file__)), "..", "cu*/lib/libcudart.so*")
        )
        cudart_path = candidates[0] if candidates else None

    if cudart_path and os.path.exists(cudart_path):
        cudart = ctypes.CDLL(cudart_path)
    else:
        raise RuntimeError("libcudart bulunamadı!")

    # CUDA fonksiyonları
    cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cudart.cudaMalloc.restype = ctypes.c_int
    cudart.cudaFree.argtypes = [ctypes.c_void_p]
    cudart.cudaFree.restype = ctypes.c_int
    cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_size_t, ctypes.c_int]
    cudart.cudaMemcpy.restype = ctypes.c_int
    cudart.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    cudart.cudaStreamCreate.restype = ctypes.c_int
    cudart.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    cudart.cudaStreamSynchronize.restype = ctypes.c_int
    cudart.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    cudart.cudaStreamDestroy.restype = ctypes.c_int

    MEMCPY_HOST_TO_DEVICE = 1
    MEMCPY_DEVICE_TO_HOST = 2

    # Engine yükle
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, "rb") as f:
        engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())

    context = engine.create_execution_context()

    # Stream oluştur
    stream = ctypes.c_void_p()
    cudart.cudaStreamCreate(ctypes.byref(stream))

    # Input/Output bilgileri
    input_name = engine.get_tensor_name(0)
    output_name = engine.get_tensor_name(1)
    input_shape = engine.get_tensor_shape(input_name)
    output_shape = engine.get_tensor_shape(output_name)

    print(f"  Input:  {input_name} {list(input_shape)}")
    print(f"  Output: {output_name} {list(output_shape)}")

    # Preprocessing
    orig = cv2.imread(image_path)
    blob, ratio, (dw, dh) = preprocess(orig, IMG_SIZE)
    input_data = np.ascontiguousarray(blob)

    # Output buffer
    output_size = int(np.prod(output_shape))
    output_data = np.empty(output_size, dtype=np.float32)

    # GPU bellek ayır
    d_input = ctypes.c_void_p()
    d_output = ctypes.c_void_p()
    input_nbytes = input_data.nbytes
    output_nbytes = output_data.nbytes

    cudart.cudaMalloc(ctypes.byref(d_input), input_nbytes)
    cudart.cudaMalloc(ctypes.byref(d_output), output_nbytes)

    # Input'u GPU'ya kopyala
    cudart.cudaMemcpy(d_input, input_data.ctypes.data, input_nbytes, MEMCPY_HOST_TO_DEVICE)

    # Tensor adreslerini ayarla
    context.set_tensor_address(input_name, d_input.value)
    context.set_tensor_address(output_name, d_output.value)

    # Warmup
    context.execute_async_v3(stream.value)
    cudart.cudaStreamSynchronize(stream)

    # Inference
    t0 = time.time()
    context.execute_async_v3(stream.value)
    cudart.cudaStreamSynchronize(stream)
    t1 = time.time()
    print(f"  TRT inference süresi: {(t1-t0)*1000:.1f} ms")

    # Output'u CPU'ya kopyala
    cudart.cudaMemcpy(output_data.ctypes.data, d_output, output_nbytes, MEMCPY_DEVICE_TO_HOST)
    output = output_data.reshape(output_shape)

    # Temizlik
    cudart.cudaFree(d_input)
    cudart.cudaFree(d_output)
    cudart.cudaStreamDestroy(stream)

    # Postprocess
    detections = postprocess(output, CONF_THRES, IOU_THRES, ratio, dw, dh, orig.shape)
    print_detections(detections, "TensorRT (.engine)")

    vis = draw_detections(orig, detections, "TensorRT")
    dst = os.path.join(output_dir, "result_trt.png")
    cv2.imwrite(dst, vis)
    print(f"  Kaydedildi: {dst}")

    return detections


# ═══════════════════════════════════════════════════════════════════════════════
#  Ana çalıştırma
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    image_path = os.path.join(BASE_DIR, IMAGE_PATH)
    assert os.path.exists(image_path), f"Görüntü bulunamadı: {image_path}"

    # Görüntü adına göre output klasörü oluştur
    image_basename = os.path.splitext(os.path.basename(IMAGE_PATH))[0]
    output_dir = os.path.join(BASE_DIR, "test_results", image_basename)
    os.makedirs(output_dir, exist_ok=True)

    results = {}

    # 1) PT
    pt_path = os.path.join(BASE_DIR, PT_WEIGHTS)
    if os.path.exists(pt_path):
        results["PT"] = test_pt(image_path, pt_path, output_dir)
    else:
        print(f"UYARI: {pt_path} bulunamadı, PT testi atlanıyor.")

    # 2) ONNX
    onnx_path = os.path.join(BASE_DIR, ONNX_WEIGHTS)
    if os.path.exists(onnx_path):
        results["ONNX"] = test_onnx(image_path, onnx_path, output_dir)
    else:
        print(f"UYARI: {onnx_path} bulunamadı, ONNX testi atlanıyor.")

    # 3) TRT
    trt_path = os.path.join(BASE_DIR, TRT_ENGINE)
    if os.path.exists(trt_path):
        results["TRT"] = test_trt(image_path, trt_path, output_dir)
    else:
        print(f"UYARI: {trt_path} bulunamadı, TRT testi atlanıyor.")

    # Özet
    print("\n" + "=" * 60)
    print("  ÖZET KARŞILAŞTIRMA")
    print("=" * 60)
    print(f"  Görüntü: {IMAGE_PATH}")
    print(f"  Conf: {CONF_THRES}, IoU: {IOU_THRES}, ImgSize: {IMG_SIZE}")
    print()
    for name, dets in results.items():
        det_str = ", ".join(
            f"{CLASSES.get(d['class'], '?')}({d['score']:.2f})" for d in dets
        ) if dets else "Tespit yok"
        print(f"  {name:8s}: {len(dets)} tespit → {det_str}")

    print(f"\nSonuçlar: {output_dir}/")


if __name__ == "__main__":
    main()
