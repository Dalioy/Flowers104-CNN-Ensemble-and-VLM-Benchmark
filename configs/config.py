from dataclasses import dataclass, asdict
from pathlib import Path
import json


@dataclass
class ProjectConfig:
    project_root: str
    num_classes: int = 104
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 2
    seed: int = 42
    validation_fraction: float = 0.20
    epochs: int = 12
    patience: int = 4
    mixed_precision: bool = True
    run_if_needed: bool = True
    force_retrain: bool = False
    # Optional fast local copy on Colab (e.g. "/content/flower_data_local")
    local_data_dir: str = ""
    # Stratified sample size for Qwen prompt comparison on validation (0 = full val)
    qwen_val_sample_size: int = 500

    @property
    def root(self):
        return Path(self.project_root)

    @property
    def data_dir(self):
        if self.local_data_dir and Path(self.local_data_dir).exists():
            return Path(self.local_data_dir)
        return self.root / "data"

    @property
    def drive_data_dir(self):
        return self.root / "data"

    @property
    def train_dir(self):
        return self.data_dir / "train"

    @property
    def test_dir(self):
        return self.data_dir / "test"

    @property
    def checkpoints_dir(self):
        return self.root / "checkpoints"

    @property
    def logs_dir(self):
        return self.root / "logs"

    @property
    def results_dir(self):
        return self.root / "results"

    def ensure_dirs(self):
        for p in [
            self.drive_data_dir / "train",
            self.drive_data_dir / "test",
            self.checkpoints_dir,
            self.logs_dir,
            self.results_dir / "figures",
            self.results_dir / "metrics",
            self.results_dir / "predictions",
            self.results_dir / "reports",
        ]:
            p.mkdir(parents=True, exist_ok=True)

    def to_dict(self):
        return asdict(self)


def save_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)
