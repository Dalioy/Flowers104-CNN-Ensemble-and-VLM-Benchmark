import time
import torch
import torch.nn as nn
from pathlib import Path
from src.training.checkpoint import save_checkpoint, load_checkpoint
from configs.config import save_json_atomic


def unpack_logits(output):
    if isinstance(output, tuple):
        return output[0], list(output[1:])
    if hasattr(output, "logits"):
        return output.logits, []
    return output, []


def set_train_mode_preserving_frozen_bn(model, training: bool):
    """Put model in train/eval mode, while keeping BatchNorm layers whose parameters
    are completely frozen in .eval() mode so pretrained running mean/var don't drift."""
    model.train(training)
    if training:
        for module in model.modules():
            if isinstance(module, (nn.modules.batchnorm._BatchNorm,)):
                params = list(module.parameters(recurse=False))
                if params and all(not p.requires_grad for p in params):
                    module.eval()


class Trainer:
    def __init__(
        self,
        model,
        optimizer,
        device,
        experiment_dir,
        scheduler=None,
        mixed_precision=True,
        patience=4,
        logger=None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.scheduler = scheduler
        self.mixed_precision = mixed_precision
        self.patience = patience
        self.exp_dir = Path(experiment_dir)
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        self.logger = logger
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=(mixed_precision and device.type == "cuda")
        )

    def _epoch(self, loader, criterion, training):
        set_train_mode_preserving_frozen_bn(self.model, training)
        total_loss = 0.0
        correct = 0
        count = 0
        start = time.perf_counter()
        for images, labels, _ in loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            if training:
                self.optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(training):
                with torch.autocast(
                    device_type=self.device.type, enabled=(self.scaler.is_enabled())
                ):
                    output = self.model(images)
                    logits, aux = unpack_logits(output)
                    loss = criterion(logits, labels)
                    if training and aux:
                        loss = loss + 0.3 * sum(criterion(a, labels) for a in aux)
                if training:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
            total_loss += float(loss.detach()) * labels.size(0)
            correct += int((logits.argmax(1) == labels).sum())
            count += labels.size(0)
        return {
            "loss": total_loss / max(count, 1),
            "accuracy": correct / max(count, 1),
            "seconds": time.perf_counter() - start,
        }

    def fit(self, train_loader, val_loader, epochs, config, resume=True):
        criterion = nn.CrossEntropyLoss()
        latest = self.exp_dir / "latest.pt"
        best = self.exp_dir / "best.pt"
        history = []
        start_epoch = 0
        best_metric = -1.0
        stale = 0
        if resume and latest.exists():
            state = load_checkpoint(
                latest, self.model, self.optimizer, self.scheduler, self.device
            )
            start_epoch = state["epoch"] + 1
            best_metric = state["best_metric"]
            history = state["history"]
        for epoch in range(start_epoch, epochs):
            tr = self._epoch(train_loader, criterion, True)
            va = self._epoch(val_loader, criterion, False)
            current_lr = self.optimizer.param_groups[0]["lr"]
            row = {
                "epoch": epoch + 1,
                "lr": current_lr,
                "train_loss": tr["loss"],
                "train_accuracy": tr["accuracy"],
                "val_loss": va["loss"],
                "val_accuracy": va["accuracy"],
                "train_seconds": tr["seconds"],
                "validation_seconds": va["seconds"],
            }
            history.append(row)
            if self.scheduler:
                self.scheduler.step(va["loss"])
            if va["accuracy"] > best_metric:
                best_metric = va["accuracy"]
                stale = 0
                save_checkpoint(
                    best, self.model, self.optimizer, self.scheduler, epoch, best_metric, history, config
                )
            else:
                stale += 1
            save_checkpoint(
                latest, self.model, self.optimizer, self.scheduler, epoch, best_metric, history, config
            )
            save_json_atomic(self.exp_dir / "history.json", history)
            if self.logger:
                self.logger.info("%s", row)
            if stale >= self.patience:
                break
        return history

    def load_best(self):
        return load_checkpoint(self.exp_dir / "best.pt", self.model, map_location=self.device)
