"""Frozen agreement exit experiment. No delivery, order or promotion interface."""
from __future__ import annotations

import math
from dataclasses import replace

from entry_policy import allowed_entry, finite_real
from live_safety import close_time, completed_minutes
from signal_core import check_portfolio_risk_gate, replay_open_signal_bars

KEY = "__paper_agreement_v1__"
LIQUID_KEY = "__paper_top5_v1__"
BOOKS = (KEY, LIQUID_KEY)
LIMIT = 500  # freeze the cohort rather than evict losses or open observations
FIRST = 0.90


def liquid_candidates(candidates, data, symbols, now):
    """Same Sunday ranking as the archive test. Never rank a partial market scan."""
    if not candidates or len(symbols) < 5:
        return []
    from universe_review import rank_weeks, sunday
    boundary = sunday(int(now) * 1_000_000_000)
    frames = {s:data.get((s, "1h")) for s in symbols}
    if any(df is None or df.empty for df in frames.values()):
        return []
    ranked = rank_weeks(frames, [boundary])[boundary]
    if len(ranked) < 5:
        return []
    return [{**r, "liquidity_week": boundary, "liquidity_rank": ranked.index(r["sym"])+1}
            for r in candidates if r["sym"] in ranked[:5]]


def pending(book):
    """Incremental minutes only. Never change the source ledger's observations."""
    return {r["sym"]: max(r["sent_at"], r.get("last_checked_ts", 0) - 120)
            for r in book.get("rows", []) if r["status"] == "OPEN"}


def summary(rows, now):
    """Use filled outcomes and compound actual reserved fractions in exit order."""
    equity = peak = 1.0
    worst = daily = gain = loss = 0.0
    wins = filled = 0
    closed = [r for r in rows if r["status"] not in ("OPEN", "UNFILLED")]
    for r in sorted(closed, key=lambda x: (x["resolved_at"], x["sym"])):
        net = r["r"]
        if not r["filled"] or not finite_real(net):
            raise ValueError("Invalid paper outcome")
        filled += 1
        wins += int(net > 0)
        gain += max(net, 0)
        loss += max(-net, 0)
        if r["resolved_at"] // 86400 == now // 86400:
            daily += net
        equity *= 1 + net * r["risk_pct"] / 100
        peak = max(peak, equity)
        worst = max(worst, 100 * (1 - equity / peak))
    return dict(fills=filled, wins=wins, win_pct=round(100*wins/filled, 2) if filled else None,
                unfilled=sum(r["status"] == "UNFILLED" for r in rows),
                open=sum(r["status"] == "OPEN" for r in rows),
                profit_factor=round(gain/loss, 3) if loss else None,
                avg_r=round((gain-loss)/filled, 4) if filled else None,
                return_pct=round(100*(equity-1), 3), max_dd_pct=round(worst, 3),
                daily_r=daily, dd_pct=100 * (1 - equity / peak))


def _eligible(candidates, now, delay):
    by_symbol = {}
    for r in candidates:
        light, ridge = r["model_preds"].get("lgbm"), r["model_preds"].get("ridge_refit")
        if not allowed_entry(light) or not allowed_entry(ridge):
            continue
        close = close_time(r["bar_ts"], r["tf"])
        if not 0 <= now - close <= delay:
            continue
        side = 1 if r["dir"] == "LONG" else -1
        entry, sl = r["entry"], r["sl"]
        if (r["dir"] not in ("LONG", "SHORT") or not all(finite_real(r[k]) for k in
                ("entry", "sl", "tp2", "funding_rate_8h", "funding_z"))
                or min(entry, sl, r["tp2"]) <= 0 or side*(entry-sl) <= 0
                or side*(r["tp2"]-entry) <= FIRST * abs(entry-sl)):
            continue
        keep = ("sym", "tf", "dir", "entry", "sl", "tp2", "expiry_s", "fill_window_s",
                "funding_rate_8h", "score")
        row = {k:r[k] for k in keep}
        if "liquidity_rank" in r:
            row.update(liquidity_rank=r["liquidity_rank"], liquidity_week=r["liquidity_week"])
        row.update(status="OPEN", limit_entry=True, filled=False, sent_at=math.ceil(now / 60) * 60,
                   tp1=entry + side * FIRST * abs(entry-sl), decision=close,
                   light=light, ridge=ridge, edge=min(light, ridge))
        by_symbol.setdefault(row["sym"], []).append(row)
    choices = []
    for group in by_symbol.values():
        if len(group) > 1 and len({r["dir"] for r in group}) == 1:
            winner = next(r for r in group if r["tf"] == "1h")
            winner["tf"] = "1h+4h"
        else:
            winner = max(group, key=lambda r: (r["edge"], r["score"]))
        choices.append(winner)
    return sorted(choices, key=lambda r: (-r["edge"], -r["score"], r["sym"]))


def advance(book, candidates, frames, now, identity, cfg, delay, *, observed_at=None):
    """Advance a separate ledger. Halt admissions on a data gap or a model change."""
    rows = [dict(r) for r in book.get("rows", [])]
    gap = False
    for r in rows:
        if r["status"] != "OPEN":
            continue
        # Do not include a candle after the last complete minute of the horizon.
        end = min(now, r["sent_at"] + r["expiry_s"])
        if int(end // 60) * 60 <= max(r["sent_at"], r.get("last_checked_ts", 0) + 60):
            continue
        frame = completed_minutes(r, frames.get(r["sym"]), end)
        if frame is None:
            gap = True
            continue
        replay_open_signal_bars(r, frame, end, expiry_seconds=r["expiry_s"] - 1e-6,
                                tp1_r=FIRST, tp2_r=2.5, tp1_weight=.5)
    stats = summary(rows, now)
    frozen = book.get("identity", identity)
    if not gap and identity and frozen == identity:
        half = replace(cfg, risk_per_trade_pct=.0025, risk_per_trade_4h_pct=.00125)
        seen = {(r["sym"], r["decision"]) for r in rows}
        active = [r for r in rows if r["status"] == "OPEN"]
        for row in _eligible(candidates, max(now, observed_at or now), delay):
            if len(rows) >= LIMIT:
                break
            if (row["sym"], row["decision"]) in seen or any(r["sym"] == row["sym"] for r in active):
                continue
            ok, _, risk = check_portfolio_risk_gate(
                row["dir"], [r["dir"] for r in active], stats["daily_r"], stats["dd_pct"],
                cfg=half, timeframe=row["tf"], open_pre_tp1_risks=[r["risk_pct"]/100 for r in active])
            if ok:
                row["risk_pct"] = risk * 100
                active.append(row)
                rows.append(row)
    if not rows:
        return {}
    return dict(identity=frozen, rows=rows, gap=gap, model_changed=identity != frozen,
                stats=summary(rows, now))
