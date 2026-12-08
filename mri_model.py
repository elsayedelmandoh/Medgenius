"""Brain MRI slice classification.

Model: Purino/mobilenetv2-brain-mri-tumor-256 (torchvision MobileNetV2 fine-tuned on a four-class
brain MRI dataset: glioma, meningioma, no_tumor, pituitary). Its model card reports 96.4% accuracy
on its own held-out split. The checkpoint is bundled next to this file as ONNX for CPU inference;
it was exported from the published safetensors weights and reproduces them to ~1e-6.
"""

import os

import numpy as np
from PIL import Image, ImageOps

MODEL_ID = "Purino/mobilenetv2-brain-mri-tumor-256"
MODEL_URL = f"https://huggingface.co/{MODEL_ID}"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "medgenius_mri_mobilenetv2.onnx")

CONFIG = {
    "classes": ["glioma", "meningioma", "no_tumor", "pituitary"],
    "image_size": 256,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def load():
    """Open the ONNX session. Returns (session, config)."""
    import onnxruntime as ort

    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    return session, CONFIG


def preprocess(image, cfg):
    """Letterbox to 256x256 on black, then the ImageNet normalisation from the model config."""
    size = cfg["image_size"]
    im = ImageOps.exif_transpose(image).convert("RGB")
    im = ImageOps.contain(im, (size, size), method=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    array = (array - np.array(cfg["mean"], dtype=np.float32)) / np.array(cfg["std"], dtype=np.float32)
    return np.transpose(array, (2, 0, 1))[None, ...]


def classify(session, cfg, image):
    """Return every class with its probability, highest first."""
    logits = session.run(None, {"pixel_values": preprocess(image, cfg)})[0][0]
    exp = np.exp(logits - logits.max())
    probs = exp / exp.sum()
    pairs = [(cfg["classes"][i], float(p)) for i, p in enumerate(probs)]
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs
