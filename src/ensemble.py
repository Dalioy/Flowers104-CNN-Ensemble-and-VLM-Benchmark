import time
import torch
from src.models.pretrained_models import load_model_from_checkpoint


@torch.inference_mode()
def predict_probabilities(model, loader, device):
    model.eval()
    probs = []
    labels = []
    paths = []
    start = time.perf_counter()
    for x, y, p in loader:
        x = x.to(device)
        out = model(x)
        if isinstance(out, tuple):
            out = out[0]
        probs.append(torch.softmax(out, dim=1).cpu())
        labels.extend(y.tolist())
        paths.extend(p)
    elapsed = time.perf_counter() - start
    return torch.cat(probs), labels, paths, elapsed


def average_probabilities(probability_tensors):
    if not probability_tensors:
        raise ValueError("No model probabilities supplied.")
    return torch.stack(probability_tensors).mean(0)


def load_ensemble_member(model_name, config, checkpoint_path, device, num_classes=104):
    """Safely load a CNN ensemble member matching training architecture."""
    return load_model_from_checkpoint(
        model_name=model_name,
        config=config,
        checkpoint_path=checkpoint_path,
        device=device,
        num_classes=num_classes,
    )


def evaluate_ensemble(members, loader_factory, device, num_classes=104):
    """Evaluate a list of ensemble members on their OWN matching normalization loaders.

    loader_factory(pretrained: bool) -> DataLoader
    Returns (ensemble_probs, y_true, paths, total_inference_seconds).
    """
    member_probs = []
    labels = None
    paths = None
    total_seconds = 0.0

    for member in members:
        name = member["name"]
        cfg = member["config"]
        ckpt = member["path"]
        is_pretrained = name != "custom_cnn"
        loader = loader_factory(is_pretrained)
        model = load_ensemble_member(name, cfg, ckpt, device, num_classes=num_classes)
        probs, ys, ps, elapsed = predict_probabilities(model, loader, device)
        member_probs.append(probs)
        total_seconds += elapsed
        labels = ys
        paths = ps
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ensemble_probs = average_probabilities(member_probs)
    return ensemble_probs, labels, paths, total_seconds
