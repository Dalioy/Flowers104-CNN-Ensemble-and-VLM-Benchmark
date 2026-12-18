import os, random, json, hashlib, logging, platform
from pathlib import Path
import numpy as np
import torch
from configs.config import save_json_atomic

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_logger(path):
    logger = logging.getLogger("flower_project")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        sh = logging.StreamHandler(); sh.setFormatter(fmt); logger.addHandler(sh)
        fh = logging.FileHandler(path, encoding="utf-8"); fh.setFormatter(fmt); logger.addHandler(fh)
    return logger

def config_hash(config):
    raw = json.dumps(config, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:12]

def hardware_info():
    return {"python": platform.python_version(), "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}

def atomic_json(path, obj): save_json_atomic(path, obj)
