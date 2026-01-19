# utils/io.py

from pathlib import Path
import pickle
from datetime import datetime
from typing import Any


def save_pickle(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def make_run_output_dir(base_dir: str = "./output") -> Path:
    """
    Create a timestamped output directory:
        output/YYYYMMDD_HHMM/
    and return its Path.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M")
    run_dir = Path(base_dir) / ts
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
