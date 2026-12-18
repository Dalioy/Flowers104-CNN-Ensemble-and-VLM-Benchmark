"""Qwen2.5-VL zero-shot label selection. Requires a compatible Transformers install."""
import re
import time
import torch
from PIL import Image

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


def _normalize_text(text):
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_qwen_prediction(answer, class_names):
    """Parse a Qwen-VL text output fairly into a numeric class ID (0..len-1).

    Accepts:
      1. Numeric IDs (e.g. '42', '42: daffodil', 'Class 42')
      2. Exact or contained class names (case-insensitive, longest match first)

    Returns (pred_id_or_None, parse_method) where parse_method is 'id', 'name', or 'invalid'.
    """
    if not answer:
        return None, "invalid"

    raw = answer.strip()

    # 1. Exact integer match first
    if re.fullmatch(r"\d{1,3}", raw):
        val = int(raw)
        if 0 <= val < len(class_names):
            return val, "id"

    # 2. Standalone numeric ID near the start or clearly isolated
    match = re.search(r"(?<!\d)(\d{1,3})(?!\d)", raw)
    if match:
        val = int(match.group(1))
        if 0 <= val < len(class_names):
            return val, "id"

    # 3. Match by class name (case-insensitive; longest name first to avoid partial collisions)
    norm_answer = _normalize_text(raw)
    name_pairs = sorted(
        ((idx, _normalize_text(name)) for idx, name in enumerate(class_names)),
        key=lambda x: len(x[1]),
        reverse=True,
    )
    # Exact match
    for idx, norm_name in name_pairs:
        if norm_answer == norm_name:
            return idx, "name"
    # Substring word-boundary match
    for idx, norm_name in name_pairs:
        if norm_name and re.search(r"\b" + re.escape(norm_name) + r"\b", norm_answer):
            return idx, "name"

    return None, "invalid"


class QwenZeroShot:
    def __init__(self, class_names, model_id=DEFAULT_MODEL_ID, device=None):
        self.class_names = list(class_names)
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

            self.processor = AutoProcessor.from_pretrained(model_id)
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map="auto" if self.device == "cuda" else None,
            )
            if self.device != "cuda":
                self.model.to(self.device)
        except Exception as exc:
            raise RuntimeError(
                f"Qwen-VL could not be loaded ({model_id}): {type(exc).__name__}: {exc}"
            ) from exc

    def prompt(self, strategy="constrained"):
        allowed = "\n".join(f"{i}: {name}" for i, name in enumerate(self.class_names))
        if strategy == "basic":
            return (
                "Identify the flower in this image. Choose the closest class from this list:\n"
                + allowed
            )
        return (
            "Classify the flower. Return exactly one numeric class ID from 0 to "
            f"{len(self.class_names) - 1} (or exact class name from the list), "
            "with no explanation. Do not return any value outside this list.\n"
            + allowed
        )

    @torch.inference_mode()
    def predict_one(self, image_path, strategy="constrained"):
        image = Image.open(image_path).convert("RGB")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": self.prompt(strategy)},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text], images=[image], padding=True, return_tensors="pt"
        ).to(self.model.device)
        start = time.perf_counter()
        output = self.model.generate(**inputs, max_new_tokens=32, do_sample=False)
        elapsed = time.perf_counter() - start
        generated = output[:, inputs.input_ids.shape[1] :]
        answer = self.processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        pred, parse_method = parse_qwen_prediction(answer, self.class_names)
        return pred, answer, elapsed, parse_method
