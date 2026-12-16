"""Full pipeline smoke test using synthetic in-memory data."""
import json
import os
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))


from tests.synthetic import make_synthetic_csv as _make_synthetic_csv  # noqa: E402


def _make_config(model_name: str, csv_path: str) -> dict:
    return {
        "experiment": {"name": f"smoke_{model_name}"},
        "data": {"loader": "csv", "csv_path": csv_path},
        "features": {
            "target": "next_return",
            "lags": [1, 2, 3],
            "rolling_windows": [5],
            "technical_indicators": False,
        },
        "model": {"name": model_name, "params": {}},
        "evaluation": {
            "test_size": 0.2,
            "metrics": ["rmse", "mae", "r2"],
        },
        "seed": 0,
    }


@pytest.mark.parametrize("model_name", ["NaiveLastValue", "RollingMean", "XGBoost", "RandomForest"])
def test_full_pipeline_smoke(model_name, tmp_path):
    csv_file = tmp_path / "synthetic.csv"
    _make_synthetic_csv(csv_file)

    config = _make_config(model_name, str(csv_file))
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.dump(config))

    original_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        from experiments.runner import run_experiment
        results_dir = run_experiment(str(config_file))
    finally:
        os.chdir(original_cwd)

    assert results_dir.exists(), f"Results dir not created: {results_dir}"
    assert (results_dir / "metrics.json").exists()
    assert (results_dir / "predictions.csv").exists()
    assert (results_dir / "config_snapshot.yaml").exists()

    metrics = json.loads((results_dir / "metrics.json").read_text())
    assert "rmse" in metrics
    assert isinstance(metrics["rmse"], float)
    assert metrics["rmse"] >= 0
