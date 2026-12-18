from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import json
import shutil
import numpy as np
from sklearn.model_selection import train_test_split
from src.utils import IMAGE_EXTENSIONS


def copy_dataset_to_local(src_data_dir, dst_local_dir="/content/flower_data_local"):
    """Copy Drive dataset to local Colab disk once for much faster I/O."""
    src = Path(src_data_dir)
    dst = Path(dst_local_dir)
    if not src.exists():
        raise FileNotFoundError(f"Source data directory not found: {src}")
    marker = dst / ".copy_complete"
    if marker.exists():
        return str(dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    marker.write_text("ok", encoding="utf-8")
    return str(dst)


def has_numeric_class_dirs(directory, expected=104):
    directory = Path(directory)
    if not directory.exists():
        return False
    dirs = [p for p in directory.iterdir() if p.is_dir() and p.name.isdigit()]
    ids = sorted(int(p.name) for p in dirs)
    return ids == list(range(expected))


def numeric_class_dirs(directory, expected=104):
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Dataset directory not found: {directory}")
    dirs = [p for p in directory.iterdir() if p.is_dir() and p.name.isdigit()]
    dirs.sort(key=lambda p: int(p.name))
    ids = [int(p.name) for p in dirs]
    if ids != list(range(expected)):
        raise ValueError(
            f"Expected numeric class folders 0..{expected - 1}; found {ids[:15]} (count={len(ids)})."
        )
    return dirs


def collect_image_records(directory, expected=104, check_images=True, allow_unlabeled=False):
    """Collect image records. If allow_unlabeled=True and numeric class folders are
    absent (e.g. standard Kaggle test set), load flat images with label=-1."""
    directory = Path(directory)
    records, corrupt = [], []

    if has_numeric_class_dirs(directory, expected):
        for class_dir in numeric_class_dirs(directory, expected):
            label = int(class_dir.name)
            for path in sorted(class_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    if check_images:
                        try:
                            with Image.open(path) as im:
                                im.verify()
                        except Exception as exc:
                            corrupt.append({"path": str(path), "error": str(exc)})
                            continue
                    records.append({"path": str(path), "label": label})
        return records, corrupt

    if not allow_unlabeled:
        # Raises the descriptive error from numeric_class_dirs
        numeric_class_dirs(directory, expected)

    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            if check_images:
                try:
                    with Image.open(path) as im:
                        im.verify()
                except Exception as exc:
                    corrupt.append({"path": str(path), "error": str(exc)})
                    continue
            records.append({"path": str(path), "label": -1})
    return records, corrupt


def create_or_load_split(
    train_dir, split_path, seed=42, val_fraction=0.2, num_classes=104, cached_records=None, corrupt_records=None
):
    split_path = Path(split_path)
    if split_path.exists():
        data = json.loads(split_path.read_text(encoding="utf-8"))
        # Remap paths to the active train_dir if user switched between Drive and local copy
        train_dir_path = Path(train_dir)

        def _remap(items):
            out = []
            for r in items:
                p = Path(r["path"])
                if not p.exists():
                    # Try rebuilding relative path "<label>/<filename>"
                    candidate = train_dir_path / str(r["label"]) / p.name
                    if candidate.exists():
                        p = candidate
                out.append({"path": str(p), "label": int(r["label"])})
            return out

        return _remap(data["train"]), _remap(data["validation"])

    if cached_records is not None:
        records = cached_records
        corrupt = corrupt_records or []
    else:
        records, corrupt = collect_image_records(train_dir, num_classes, check_images=True)

    if not records:
        raise RuntimeError(f"No readable images found in {train_dir}")

    paths = np.array([r["path"] for r in records])
    labels = np.array([r["label"] for r in records])
    try:
        tr, va = train_test_split(
            np.arange(len(paths)), test_size=val_fraction, random_state=seed, stratify=labels
        )
    except ValueError:
        tr, va = train_test_split(
            np.arange(len(paths)), test_size=val_fraction, random_state=seed
        )
    payload = {
        "seed": seed,
        "validation_fraction": val_fraction,
        "train": [{"path": str(paths[i]), "label": int(labels[i])} for i in tr],
        "validation": [{"path": str(paths[i]), "label": int(labels[i])} for i in va],
        "corrupt_images_excluded_from_split": corrupt,
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = split_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(split_path)
    return payload["train"], payload["validation"]


def stratified_sample_records(records, sample_size, seed=42):
    """Return a reproducible stratified subset of records for fast evaluation (e.g. Qwen prompt tuning)."""
    if not sample_size or sample_size <= 0 or sample_size >= len(records):
        return list(records)
    labels = np.array([int(r["label"]) for r in records])
    indices = np.arange(len(records))
    try:
        _, chosen = train_test_split(
            indices, test_size=sample_size, random_state=seed, stratify=labels
        )
    except ValueError:
        rng = np.random.default_rng(seed)
        chosen = rng.choice(indices, size=sample_size, replace=False)
    chosen = sorted(chosen.tolist())
    return [records[i] for i in chosen]


class FlowerDataset(Dataset):
    def __init__(self, records, transform=None):
        self.records, self.transform = records, transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        rec = self.records[index]
        with Image.open(rec["path"]) as im:
            image = im.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, int(rec["label"]), rec["path"]


def inspect_dataset(root, num_classes=104):
    """Inspect train and test splits once (verifying images & collecting metadata).
    Returns (summary_dict, split_records_dict, split_corrupt_dict) so callers don't re-verify."""
    root = Path(root)
    summary = {"splits": {}, "corrupt_images": [], "class_counts": {}, "image_metadata": {}}
    split_records = {}
    split_corrupt = {}
    for split in ["train", "test"]:
        allow_unlabeled = split == "test"
        labeled = has_numeric_class_dirs(root / split, num_classes)
        records, corrupt = collect_image_records(
            root / split, num_classes, check_images=True, allow_unlabeled=allow_unlabeled
        )
        split_records[split] = records
        split_corrupt[split] = corrupt
        counts = {str(i): 0 for i in range(num_classes)} if labeled else {}
        formats, dimensions, modes = {}, {}, {}
        for r in records:
            if labeled:
                counts[str(r["label"])] += 1
            try:
                with Image.open(r["path"]) as im:
                    fmt = str(im.format or "unknown").upper()
                    dim = f"{im.width}x{im.height}"
                    formats[fmt] = formats.get(fmt, 0) + 1
                    dimensions[dim] = dimensions.get(dim, 0) + 1
                    modes[im.mode] = modes.get(im.mode, 0) + 1
            except Exception:
                pass
        summary["splits"][split] = {
            "readable_images": len(records),
            "corrupt_images": len(corrupt),
            "has_labels": labeled,
        }
        summary["class_counts"][split] = counts
        summary["image_metadata"][split] = {
            "formats": formats,
            "dimensions": dimensions,
            "color_modes": modes,
        }
        summary["corrupt_images"].extend(corrupt)
    return summary, split_records, split_corrupt
