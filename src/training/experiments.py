from pathlib import Path
import json, datetime
from configs.config import save_json_atomic
from src.utils import config_hash

class ExperimentRegistry:
    def __init__(self, path):
        self.path=Path(path); self.path.parent.mkdir(parents=True,exist_ok=True)
        if not self.path.exists(): save_json_atomic(self.path,{})
    def read(self): return json.loads(self.path.read_text())
    def update(self, experiment_id, **fields):
        data=self.read(); item=data.get(experiment_id,{})
        item.update(fields); item["updated_at"]=datetime.datetime.now().isoformat()
        data[experiment_id]=item; save_json_atomic(self.path,data)
    def identify(self, config): return config_hash(config)
    def should_skip(self, experiment_id, force=False):
        if force: return False
        item=self.read().get(experiment_id,{})
        return item.get("status")=="Completed" and Path(item.get("best_checkpoint","")).exists()
