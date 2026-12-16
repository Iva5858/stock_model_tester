"""Jordan's Discord bot: parsing STRATEGIES.md, the /strategies answer and who may ask."""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from trading.deploy.discord_bot import (allowed, plain_verdict, strategies_text, strategy_status,  # noqa: E402
                                        strategy_what)

ROOT = Path(__file__).resolve().parents[1]

MD = """# Active strategies

| Item | Rule |
|---|---|
| Holdout | 2018 on |

## Summary

| Strategy | Category | Universe | Rebalance | Dev Sharpe | Holdout Sharpe | Holdout max DD | Status |
|---|---|---|---|---:|---:|---:|---|
| `rd_intensity` | Long-only stock | sp500_pit | monthly | 1.21 [v9] | 0.81 | −35% | **PASS (fragile), paper trading (simulated).** Alpha t = 2.4 |
| `oil_timing` | SPY timing | SPY | monthly | 0.28 [v10] | 0.55 | −34% | **Near-miss.** Sharpe 0.04 below SPY |

Text after the table.

### `rd_intensity` — pass (fragile), paper trading
- **What:** Buys the S&P members that spend the most on **R&D**.
- **How it trades:** monthly.

### `oil_timing`
- **How it trades:** no What line here.

| Strategy | Category | Holdout | Status |
|---|---|---|---|
| `other_table` | x | y | not the summary |
"""


def test_strategy_status_reads_only_the_summary_table_and_strips_bold():
    st = strategy_status(MD)
    assert set(st) == {"rd_intensity", "oil_timing"}
    assert st["rd_intensity"] == "PASS (fragile), paper trading (simulated). Alpha t = 2.4"


def test_strategy_what_takes_the_what_line_of_each_section():
    assert strategy_what(MD) == {"rd_intensity": "Buys the S&P members that spend the most on R&D."}


def test_plain_verdicts():
    assert plain_verdict("PASS (fragile), paper trading").startswith("✅") and "fragile" in plain_verdict("PASS (fragile)")
    assert plain_verdict("Near-miss, paper trading (shadow only). Sharpe 0.02 below SPY").startswith("🟡")
    assert plain_verdict("Failed (alpha t −0.4)").startswith("❌")
    assert plain_verdict("Paper trading (simulated). Forward test only").startswith("🧪")
    assert plain_verdict("Benchmark") == "Benchmark"


def test_the_real_strategies_doc_covers_every_deployed_account():
    md = (ROOT / "docs/STRATEGIES.md").read_text()
    st, what = strategy_status(md), strategy_what(md)
    for p in (ROOT / "trading/deploy/accounts").glob("*.yaml"):
        name = yaml.safe_load(p.read_text())["strategy"]["name"]
        assert name in st, f"{p.name}: strategy {name} has no row in the STRATEGIES.md summary table"
        assert what.get(name), f"{p.name}: strategy {name} has no '- **What:**' line in STRATEGIES.md"


def _account(tmp_path, account, strategy, broker="sim", mode="paper"):
    cfg = yaml.safe_load((ROOT / "trading/deploy/accounts/rd_intensity_sim.yaml").read_text())
    cfg["account_name"] = account
    cfg["strategy"]["name"] = strategy
    cfg["broker"]["name"] = broker
    cfg["broker"]["mode"] = mode
    cfg["broker"]["sim_state_file"] = str(tmp_path / "state" / account / "sim_broker.json")
    cfg["state_dir"] = str(tmp_path / "state")
    (tmp_path / "accounts").mkdir(exist_ok=True)
    (tmp_path / "accounts" / f"{account}.yaml").write_text(yaml.safe_dump(cfg))


def test_strategies_text_lists_accounts_with_status_and_flags_missing_docs(tmp_path):
    md = tmp_path / "STRATEGIES.md"
    md.write_text(MD)
    _account(tmp_path, "rd_intensity_sim", "rd_intensity")
    _account(tmp_path, "mystery_sim", "mystery")
    text = strategies_text(tmp_path / "accounts", md)
    assert "(2 accounts, all paper)" in text
    assert "**rd_intensity_sim**: ✅ passed" in text
    assert "Buys the S&P members that spend the most on R&D." in text
    assert "**mystery_sim**: ⚠️ not in STRATEGIES.md" in text
    assert "no closes yet" in text


def test_only_the_owner_in_the_configured_channel_gets_an_answer():
    assert allowed(1, 9, owner_id=1, only_channel=None)
    assert allowed(1, 9, owner_id=1, only_channel=9)
    assert not allowed(2, 9, owner_id=1, only_channel=None)
    assert not allowed(1, 8, owner_id=1, only_channel=9)
