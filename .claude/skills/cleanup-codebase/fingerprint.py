"""Behaviour fingerprint for /cleanup-codebase: hashes of every registered
strategy's targets, the engine's returns and the risk overlay's events on a
fixed synthetic panel. Offline and deterministic: identical output before and
after a cleanup means no behaviour changed.

    .venv/bin/python .claude/skills/cleanup-codebase/fingerprint.py > before.json
"""
import hashlib
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from strategy.engine import EngineConfig, run_backtest  # noqa: E402
from strategy.library import get_strategy, list_strategies  # noqa: E402
from test_strategies import SMALL, make_panel  # noqa: E402
from trading.core.risk import RiskLimits, RiskManager  # noqa: E402


def h(obj) -> str:
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        obj = obj.round(10).fillna(-999.0)
        data = pd.util.hash_pandas_object(obj, index=True).values.tobytes()
    else:
        data = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(data).hexdigest()[:16]


def main():
    panel = make_panel()
    rets = panel.returns("cc")
    out = {}
    for name, cls in sorted(list_strategies().items()):
        strat = cls(**SMALL.get(name, {}))
        inputs = {"execution_lag": 1, **cls.example_inputs(panel)}
        sig = strat.generate(panel, inputs)
        res = run_backtest(sig.targets, panel.returns(sig.session), panel.rf_daily, EngineConfig(),
                           session=sig.session)
        out[name] = {"targets": h(sig.targets), "returns": h(res.returns)}
    tg = pd.DataFrame(np.nan, index=rets.index, columns=rets.columns)
    tg.iloc[::21] = 1.0 / rets.shape[1]
    rm = RiskManager(RiskLimits(max_position_weight=1.0))
    res = run_backtest(tg, rets, panel.rf_daily, EngineConfig(), risk=rm, prices=panel.close)
    events = sorted(rm.events_frame().to_dict("records"), key=lambda e: (e["bar"], e["kind"], str(e["asset"])))
    out["__risk_overlay__"] = {"returns": h(res.returns), "events": h(events)}
    print(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
