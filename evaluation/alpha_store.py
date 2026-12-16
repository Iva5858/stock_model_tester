"""Storage interface for strategy-suite results.

The research harness writes and reads through ``AlphaResultsStore`` only,
never raw paths, so the file backend can later be swapped for SQLite
without touching strategy code (same rule as ``ResultsStore``).

Layout of ``FileAlphaResultsStore``::

    results/alpha/<suite_id>/
        suite.json                    # protocol, per-config summaries, trials
        configs/<label>/returns.parquet   # daily net/gross/turnover/costs/exposure
        configs/<label>/metrics.json
        configs/<label>/<extra>.parquet   # e.g. ML monthly IC, final weights
"""
from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA_VERSION = 3


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj.date())
    return obj


def safe_label(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.=,-]+", "_", label)


class AlphaResultsStore(ABC):
    @abstractmethod
    def save_config(self, suite_id: str, label: str, frame: pd.DataFrame, metrics: dict,
                    extras: dict[str, pd.DataFrame | pd.Series] | None = None) -> None: ...

    @abstractmethod
    def save_suite(self, suite_id: str, summary: dict) -> None: ...

    @abstractmethod
    def load_suite(self, suite_id: str | None = None) -> dict: ...

    @abstractmethod
    def load_returns(self, suite_id: str, label: str) -> pd.DataFrame: ...

    @abstractmethod
    def load_extra(self, suite_id: str, label: str, name: str) -> pd.DataFrame | None: ...

    @abstractmethod
    def list_suites(self) -> list[str]: ...


class FileAlphaResultsStore(AlphaResultsStore):
    def __init__(self, root: str | Path = "results/alpha"):
        self.root = Path(root)

    def _cfg_dir(self, suite_id: str, label: str) -> Path:
        return self.root / suite_id / "configs" / safe_label(label)

    def save_config(self, suite_id, label, frame, metrics, extras=None):
        d = self._cfg_dir(suite_id, label)
        d.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(d / "returns.parquet")
        (d / "metrics.json").write_text(json.dumps(
            _jsonable({"schema_version": SCHEMA_VERSION, "label": label, **metrics}), indent=2))
        for name, obj in (extras or {}).items():
            df = obj.to_frame() if isinstance(obj, pd.Series) else obj
            df.columns = [str(c) for c in df.columns]
            df.to_parquet(d / f"{name}.parquet")

    def save_suite(self, suite_id, summary):
        d = self.root / suite_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "suite.json").write_text(json.dumps(
            _jsonable({"schema_version": SCHEMA_VERSION, "suite_id": suite_id, **summary}), indent=2))

    def list_suites(self):
        if not self.root.exists():
            return []
        return sorted(p.name for p in self.root.iterdir() if (p / "suite.json").exists())

    def load_suite(self, suite_id=None):
        suites = self.list_suites()
        if not suites:
            raise FileNotFoundError(f"No suites under {self.root}; run `python run.py alpha sweep` first")
        suite_id = suite_id or suites[-1]
        return json.loads((self.root / suite_id / "suite.json").read_text())

    def load_returns(self, suite_id, label):
        return pd.read_parquet(self._cfg_dir(suite_id, label) / "returns.parquet")

    def load_extra(self, suite_id, label, name):
        p = self._cfg_dir(suite_id, label) / f"{name}.parquet"
        return pd.read_parquet(p) if p.exists() else None
