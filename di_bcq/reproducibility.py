"""Run manifest: everything needed to repeat a run or check which settings produced a table."""
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path


def versions():
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("torch", "numpy", "pandas", "sklearn", "scipy", "matplotlib"):
        try:
            out[name] = __import__(name).__version__
        except ImportError:
            out[name] = None
    try:
        import torch
        out["cuda"] = torch.version.cuda
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return out


def write_manifest(lab, argv, prepared_folder=None, provenance=None):
    """Writes `<out>/reproducibility/manifest.json` and appends this command to its history."""
    from .experiments import provenance as git_state
    folder = Path(lab.out) / "reproducibility"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "manifest.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    if old.get("fingerprint") not in (None, lab.fingerprint):
        old = {"previous_fingerprint": old.get("fingerprint"), "previous_commands": old.get("commands", [])}
    meta = {}
    if prepared_folder and (Path(prepared_folder) / "meta.json").exists():
        meta = json.loads((Path(prepared_folder) / "meta.json").read_text())
    manifest = {
        **old, "fingerprint": lab.fingerprint, "code": provenance or git_state(), "environment": versions(),
        "data": meta, "reward_scale": lab.scale, "seeds": list(lab.cfg.seeds), "debug": lab.debug,
        "train_config": asdict(lab.cfg), "baseline_config": asdict(lab.base),
        "commands": old.get("commands", []) + [{"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                                 "argv": [sys.executable, "-m", "di_bcq", *argv]}]}
    path.write_text(json.dumps(manifest, indent=1, default=str))
    return path
