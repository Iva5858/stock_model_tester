"""Jordan as a read-only Discord bot: answers slash commands in the trading channel.

    /strategies   every account that is running: what its strategy does and its verdict
                  in plain words (both from docs/STRATEGIES.md), and its P&L since start vs SPY
    /status       the scoreboard (each account since its start, against SPY)

The webhook in ``notify.py`` still posts the alerts and digests; this process only
answers. It opens an outgoing connection to Discord (no port, no public URL) and
runs as the launchd job ``com.stockpredicting.discord``.

Settings in ``trading/deploy/.secrets.env``:
    DISCORD_BOT_TOKEN    the bot's token (Discord Developer Portal -> Bot)
    DISCORD_OWNER_ID     your Discord user id; nobody else gets an answer (required)
    DISCORD_GUILD_ID     your server id, so the commands appear at once (optional;
                         without it Discord can take up to an hour to show them)
    DISCORD_CHANNEL_ID   answer only in this channel (optional)

Read-only by design: no command places, changes or cancels anything.
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import re
from pathlib import Path

from trading.core.config import TradingConfig
from trading.deploy import scoreboard as sb
from trading.deploy.notify import chunks

log = logging.getLogger(__name__)

STRATEGIES_MD = Path("docs/STRATEGIES.md")
DISCORD_LIMIT = 2000


def strategy_status(md_text: str) -> dict[str, str]:
    """Strategy name -> its Status cell, from the summary table of STRATEGIES.md
    (the first table whose header starts with ``| Strategy | Category |``)."""
    out: dict[str, str] = {}
    cols: list[str] | None = None
    for line in md_text.splitlines():
        if not line.startswith("|"):
            if cols is not None and out:
                break                     # end of the summary table
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cols is None:
            if cells[:2] == ["Strategy", "Category"] and "Status" in cells:
                cols = cells
            continue
        if set("".join(cells)) <= set("-: "):
            continue                      # the |---| row
        name = cells[0].strip("`")
        status = cells[cols.index("Status")] if len(cells) == len(cols) else ""
        out[name] = re.sub(r"\*\*(.+?)\*\*", r"\1", status).strip()
    return out


def strategy_what(md_text: str) -> dict[str, str]:
    """Strategy name -> the plain-English "What:" line of its ``### `name` `` section."""
    out: dict[str, str] = {}
    name = None
    for line in md_text.splitlines():
        m = re.match(r"^### `([^`]+)`", line)
        if m:
            name = m.group(1)
            continue
        if line.startswith("#"):
            name = None
        elif name and name not in out and line.startswith("- **What:**"):
            out[name] = re.sub(r"\*\*(.+?)\*\*", r"\1", line[len("- **What:**"):]).strip()
    return out


def plain_verdict(status: str) -> str:
    """The summary-table status cell in a few plain words."""
    s = status.lower()
    if s.startswith("pass"):
        return "✅ passed its test on unseen 2018–2026 data" + (", but the result is fragile" if "fragile" in s else "")
    if s.startswith("near-miss"):
        return "🟡 just missed its test on unseen 2018–2026 data; now trading paper money"
    if s.startswith("failed"):
        return "❌ failed its test; kept running as a comparison"
    if "forward test only" in s or "no backtest" in s:
        return "🧪 can't be backtested, so it is judged on paper trading from now on"
    return status


def _accounts(accounts_dir: Path) -> list[TradingConfig]:
    return [TradingConfig.load(str(p)) for p in sorted(Path(accounts_dir).glob("*.yaml"))]


def strategies_text(accounts_dir: Path, md_path: Path = STRATEGIES_MD, today: dt.date | None = None) -> str:
    """The /strategies answer: running accounts grouped by broker, each with its
    strategy, the status line from STRATEGIES.md and its return since start."""
    cfgs = _accounts(accounts_dir)
    md = md_path.read_text() if md_path.exists() else ""
    status, what = strategy_status(md), strategy_what(md)
    state_dir = cfgs[0].state_dir if cfgs else "trading/state"
    perf = {r["account"]: r for r in sb.scoreboard(state_dir, [c.account_name for c in cfgs])}
    live = [c for c in cfgs if c.broker.mode == "live"]
    head = (f"📋 **Strategies running · {today or dt.date.today()}** ({len(cfgs)} accounts, "
            + (f"⚠️ {len(live)} with REAL MONEY)" if live else "all paper)"))
    lines = [head]
    groups = (("Alpaca paper", lambda c: c.broker.name == "alpaca"),
              ("Simulated (no broker)", lambda c: c.broker.name != "alpaca"))
    for title, pick in groups:
        members = [c for c in cfgs if pick(c)]
        if not members:
            continue
        lines.append(f"\n**{title}**")
        for c in members:
            name = c.strategy.name
            st = plain_verdict(status[name]) if status.get(name) else "⚠️ not in STRATEGIES.md"
            p = perf.get(c.account_name) or {}
            since = sb.since_start_text(p) or ("1 close so far" if p.get("days") == 1 else "no closes yet")
            extra = (" 🪦 retired" if p.get("retired") else "") + (" 💵 LIVE" if c.broker.mode == "live" else "")
            lines.append(f"• **{c.account_name}**{extra}: {st}\n  {what.get(name, '(no description)')} _({since})_")
    lines.append("\n_Descriptions and verdicts come from docs/STRATEGIES.md on the deployed branch. All accounts trade paper money only._")
    return "\n".join(lines)


def status_text(accounts_dir: Path, today: dt.date | None = None) -> str:
    """The /status answer: the scoreboard in its Discord format."""
    cfgs = _accounts(accounts_dir)
    if not cfgs:
        return "No account files."
    rows = sb.scoreboard(cfgs[0].state_dir, [c.account_name for c in cfgs])
    return sb.format_discord(rows, today).replace("Weekly scoreboard", "Scoreboard", 1)


def allowed(user_id: int, channel_id: int | None, owner_id: int, only_channel: int | None) -> bool:
    """Only the owner, and only in the configured channel when one is set."""
    return user_id == owner_id and (only_channel is None or channel_id == only_channel)


def _env_int(name: str) -> int | None:
    v = os.environ.get(name, "").strip()
    return int(v) if v.isdigit() else None


def run_bot(accounts_dir: Path) -> None:
    """Connect and answer until stopped. Needs DISCORD_BOT_TOKEN and DISCORD_OWNER_ID."""
    import asyncio

    import discord
    from discord import app_commands

    token = os.environ.get("DISCORD_BOT_TOKEN", "").strip()
    owner = _env_int("DISCORD_OWNER_ID")
    if not token or owner is None:
        raise SystemExit("DISCORD_BOT_TOKEN and DISCORD_OWNER_ID must be set in trading/deploy/.secrets.env")
    guild_id, channel_id = _env_int("DISCORD_GUILD_ID"), _env_int("DISCORD_CHANNEL_ID")

    class Jordan(discord.Client):
        def __init__(self):
            super().__init__(intents=discord.Intents.default())   # slash commands need no privileged intent
            self.tree = app_commands.CommandTree(self)

        async def setup_hook(self):
            if guild_id:
                guild = discord.Object(id=guild_id)
                self.tree.copy_global_to(guild=guild)
                synced = await self.tree.sync(guild=guild)
                log.info("slash commands registered in server %s: %s", guild_id, [c.name for c in synced])
            else:
                synced = await self.tree.sync()
                log.info("slash commands registered globally (can take up to an hour to appear): %s",
                         [c.name for c in synced])

    client = Jordan()

    async def answer(interaction: discord.Interaction, make_text) -> None:
        ok = allowed(interaction.user.id, interaction.channel_id, owner, channel_id)
        log.info("/%s from user %s in channel %s: %s", interaction.command.name if interaction.command else "?",
                 interaction.user.id, interaction.channel_id, "answering" if ok else "refused (not the owner)")
        if not ok:
            await interaction.response.send_message("Sorry, I only answer my owner here.", ephemeral=True)
            return
        await interaction.response.defer(thinking=True)
        try:
            text = await asyncio.to_thread(make_text)
        except Exception as e:                      # report, never crash the bot
            log.exception("command failed")
            text = f"⚠️ Could not build the answer: {type(e).__name__}: {e}"
        for part in chunks(text, DISCORD_LIMIT - 50):
            await interaction.followup.send(part)

    @client.tree.command(name="strategies", description="Which strategies are running, their status and P&L")
    async def strategies_cmd(interaction: discord.Interaction):
        await answer(interaction, lambda: strategies_text(accounts_dir))

    @client.tree.command(name="status", description="Scoreboard: each account since its start vs SPY")
    async def status_cmd(interaction: discord.Interaction):
        await answer(interaction, lambda: status_text(accounts_dir))

    @client.event
    async def on_ready():
        log.info("Discord bot connected as %s; servers: %s", client.user,
                 [f"{g.name} ({g.id})" for g in client.guilds])

    client.run(token, log_handler=None)
