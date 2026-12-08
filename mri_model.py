"""Brain MRI slice classification with a public model loaded from the Hugging Face Hub.

Model: Purino/mobilenetv2-brain-mri-tumor-256 (torchvision MobileNetV2 fine-tuned on a
four-class brain MRI dataset: glioma, meningioma, no_tumor, pituitary). Its own card reports
96.4% accuracy on its held-out split. The weights are fetched at runtime, not vendored here.
"""

import json

MODEL_ID = "Purino/mobilenetv2-brain-mri-tumor-256"
MODEL_URL = f"https://huggingface.co/{MODEL_ID}"
CLASSES_NOTE = "glioma, meningioma, no tumor, pituitary"


def load():
    """Download the checkpoint and build the torchvision model the card describes."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from torchvision import models

    cfg = json.load(open(hf_hub_download(MODEL_ID, "config.json")))
    weights = hf_hub_download(MODEL_ID, "model.safetensors")

    model = models.mobilenet_v2(weights=None, dropout=cfg["drop_rate"])
    model.classifier[1] = torch.nn.Linear(model.last_channel, len(cfg["classes"]))
    model.load_state_dict(load_file(weights))
    model.eval()
    return model, cfg


def preprocess(image, cfg):
    """Letterbox to 256x256 on black, then the ImageNet normalisation from the model config."""
    from PIL import Image, ImageOps
    from torchvision import transforms as T

    size = cfg["image_size"]
    im = ImageOps.exif_transpose(image).convert("RGB")
    im = ImageOps.contain(im, (size, size), method=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    return T.Compose([T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])(canvas).unsqueeze(0)


def classify(model, cfg, image):
    """Return every class with its probability, highest first."""
    import torch

    with torch.inference_mode():
        probs = model(preprocess(image, cfg)).softmax(1)[0]
    pairs = [(cfg["classes"][i], float(p)) for i, p in enumerate(probs)]
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs
