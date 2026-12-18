from pathlib import Path
import torch, random, numpy as np

def save_checkpoint(path, model, optimizer, scheduler, epoch, best_metric, history, config):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict() if scheduler else None, "epoch": epoch,
             "best_metric": best_metric, "history": history, "config": config,
             "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
             "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    tmp = path.with_suffix(path.suffix+".tmp"); torch.save(state, tmp); tmp.replace(path)

def load_checkpoint(path, model, optimizer=None, scheduler=None, map_location="cpu"):
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None: optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler") is not None: scheduler.load_state_dict(state["scheduler"])
    try:
        random.setstate(state["python_rng"]); np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None: torch.cuda.set_rng_state_all(state["cuda_rng"])
    except Exception: pass
    return state
