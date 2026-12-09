"""Project paths and config loading."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"

for _p in (RAW, INTERIM, PROCESSED, MODELS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)


@lru_cache
def load_config(name: str) -> dict:
    with open(CONFIGS / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
