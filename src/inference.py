"""Single-image inference utilities for CNN checkpoints, CNN ensemble, and Qwen2.5-VL."""
import time
import json
from pathlib import Path
from PIL import Image
import torch

from src.data.preprocessing import build_transforms
from src.models.pretrained_models import load_model_from_checkpoint


def load_class_names(class_mapping_path):
    mapping = json.loads(Path(class_mapping_path).read_text(encoding="utf-8"))
    return [mapping[str(i)] for i in range(len(mapping))]


@torch.inference_mode()
def predict_image_cnn(
    image_path,
    model_name,
    checkpoint_path,
    config,
    class_names,
    device=None,
    top_k=5,
    image_size=224,
):
    """Predict the flower class for a single image using a saved CNN checkpoint."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_pretrained = model_name.lower() != "custom_cnn"
    _, eval_tf = build_transforms(
        image_size=int(config.get("image_size", image_size)),
        pretrained=is_pretrained,
        augmentation=False,
    )
    model = load_model_from_checkpoint(
        model_name=model_name,
        config=config,
        checkpoint_path=checkpoint_path,
        device=device,
        num_classes=len(class_names),
    )
    image = Image.open(image_path).convert("RGB")
    tensor = eval_tf(image).unsqueeze(0).to(device)

    start = time.perf_counter()
    output = model(tensor)
    if isinstance(output, tuple):
        output = output[0]
    probs = torch.softmax(output, dim=1)[0].cpu()
    elapsed = time.perf_counter() - start

    top_probs, top_ids = torch.topk(probs, k=min(top_k, len(class_names)))
    predictions = [
        {
            "class_id": int(cid),
            "class_name": class_names[int(cid)],
            "probability": float(prob),
        }
        for prob, cid in zip(top_probs.tolist(), top_ids.tolist())
    ]
    return {
        "model": model_name,
        "image_path": str(image_path),
        "predicted_id": predictions[0]["class_id"],
        "predicted_name": predictions[0]["class_name"],
        "confidence": predictions[0]["probability"],
        "top_k": predictions,
        "inference_seconds": elapsed,
    }


@torch.inference_mode()
def predict_image_ensemble(
    image_path,
    ensemble_config_path,
    class_names,
    device=None,
    top_k=5,
    image_size=224,
):
    """Predict the flower class for a single image using the frozen CNN ensemble."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.loads(Path(ensemble_config_path).read_text(encoding="utf-8"))
    members = cfg["config"]["members"] if "config" in cfg else cfg["members"]

    image = Image.open(image_path).convert("RGB")
    member_probs = []
    total_elapsed = 0.0

    for member in members:
        name = member["name"]
        m_cfg = member["config"]
        ckpt = member["path"]
        is_pretrained = name.lower() != "custom_cnn"
        _, eval_tf = build_transforms(
            image_size=int(m_cfg.get("image_size", image_size)),
            pretrained=is_pretrained,
            augmentation=False,
        )
        model = load_model_from_checkpoint(
            name, m_cfg, ckpt, device, num_classes=len(class_names)
        )
        tensor = eval_tf(image).unsqueeze(0).to(device)
        start = time.perf_counter()
        out = model(tensor)
        if isinstance(out, tuple):
            out = out[0]
        member_probs.append(torch.softmax(out, dim=1)[0].cpu())
        total_elapsed += time.perf_counter() - start
        del model

    avg_probs = torch.stack(member_probs).mean(0)
    top_probs, top_ids = torch.topk(avg_probs, k=min(top_k, len(class_names)))
    predictions = [
        {
            "class_id": int(cid),
            "class_name": class_names[int(cid)],
            "probability": float(prob),
        }
        for prob, cid in zip(top_probs.tolist(), top_ids.tolist())
    ]
    return {
        "model": "cnn_ensemble",
        "members": [m["name"] for m in members],
        "image_path": str(image_path),
        "predicted_id": predictions[0]["class_id"],
        "predicted_name": predictions[0]["class_name"],
        "confidence": predictions[0]["probability"],
        "top_k": predictions,
        "inference_seconds": total_elapsed,
    }


def predict_image_qwen(image_path, class_names, qwen_model=None, strategy="constrained", model_id=None):
    """Predict the flower class for a single image using Qwen2.5-VL zero-shot."""
    from src.models.qwen_vl import QwenZeroShot, DEFAULT_MODEL_ID

    qwen = qwen_model or QwenZeroShot(class_names, model_id=model_id or DEFAULT_MODEL_ID)
    pred_id, raw_answer, elapsed, parse_method = qwen.predict_one(image_path, strategy=strategy)
    return {
        "model": qwen.model_id,
        "strategy": strategy,
        "image_path": str(image_path),
        "predicted_id": pred_id,
        "predicted_name": class_names[pred_id] if pred_id is not None else "INVALID",
        "parse_method": parse_method,
        "raw_answer": raw_answer,
        "inference_seconds": elapsed,
    }
