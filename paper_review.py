"""Frozen agreement exit experiment. No delivery, order or promotion interface."""
from __future__ import annotations

import math
from dataclasses import replace

import chart_read
from entry_policy import MIN_ENTRY_R, allowed_entry, finite_real
from live_safety import close_time, completed_minutes
from signal_core import MAX_ALERTS_PER_SCAN, check_portfolio_risk_gate, replay_open_signal_bars

KEY = "__paper_agreement_v1__"
LIQUID_KEY = "__paper_top5_v1__"
CONTROL = "__paper_champion_15_v1__"
XGB = "__paper_xgb_12_v1__"
MATCH = (CONTROL, XGB)
LEGACY_MATCHES = (
    ("__paper_mae_12_v1__", "__paper_xgb_vs_mae_12_v1__"),
    ("__paper_context_control_v1__", "__paper_context_rank_v1__"),
)
MAE_MATCH = ("__paper_mae_12_v2__", "__paper_xgb_vs_mae_12_v2__")
CONTEXT_MATCH = ("__paper_context_control_v2__", "__paper_context_rank_v2__")
BOOKS = (*LEGACY_MATCHES[0], *LEGACY_MATCHES[1], *CONTEXT_MATCH, KEY, LIQUID_KEY, *MATCH, *MAE_MATCH, chart_read.BOOK)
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


def _eligible(candidates, now, delay, first=FIRST, slot=None, *, context_rank=False):
    by_symbol = {}
    for r in candidates:
        preds = r.get("model_preds", {})
        light, ridge = preds.get("lgbm"), preds.get("ridge_refit")
        if slot == chart_read.BOOK:
            # Rank this isolated rule study by relative volume, never predicted R.
            edge = None
            if not finite_real(r.get("strength")) or r["strength"] < 1:
                continue
        elif slot:
            edge = preds.get(slot)
        else:
            edge = min(light, ridge) if allowed_entry(light) and allowed_entry(ridge) else None
        if slot != chart_read.BOOK and not allowed_entry(edge):
            continue
        close = close_time(r["bar_ts"], r["tf"])
        if not 0 <= now - close <= delay:
            continue
        side = 1 if r["dir"] == "LONG" else -1
        entry, sl = r["entry"], r["sl"]
        if (r["dir"] not in ("LONG", "SHORT") or not all(finite_real(r[k]) for k in
                ("entry", "sl", "tp2", "funding_rate_8h", "funding_z"))
                or min(entry, sl, r["tp2"]) <= 0 or side*(entry-sl) <= 0
                or side*(r["tp2"]-entry) <= first * abs(entry-sl)):
            continue
        keep = ("sym", "tf", "dir", "entry", "sl", "tp2", "expiry_s", "fill_window_s",
                "funding_rate_8h", "score")
        row = {k:r[k] for k in keep}
        if slot == chart_read.BOOK:
            row.update(strength=r["strength"], level=r["level"])
        if context_rank:
            row["confirmations"] = r["confirmations"]
        if "liquidity_rank" in r:
            row.update(liquidity_rank=r["liquidity_rank"], liquidity_week=r["liquidity_week"])
        row.update(status="OPEN", limit_entry=True, filled=False, sent_at=math.ceil(now / 60) * 60,
                   tp1=entry + side * first * abs(entry-sl), decision=close,
                   edge=edge)
        if slot:
            row["full_minutes_only"] = True
        else:
            row.update(light=light, ridge=ridge)
        by_symbol.setdefault(row["sym"], []).append(row)
    rank = "strength" if slot == chart_read.BOOK else "edge"
    def sort_key(row):
        if context_rank:
            from decision_review import priority
            return (*priority(row["edge"], row["confirmations"]), row["score"])
        return row[rank], row["score"]

    choices = []
    for group in by_symbol.values():
        if len(group) > 1 and len({r["dir"] for r in group}) == 1:
            winner = next(r for r in group if r["tf"] == "1h")
            winner["tf"] = "1h+4h"
        else:
            winner = max(group, key=sort_key)
        choices.append(winner)
    return sorted(choices, key=lambda r: (*(-v for v in sort_key(r)), r["sym"]))


def advance(book, candidates, frames, now, identity, cfg, delay, *, observed_at=None, first=FIRST, slot=None, context_rank=False):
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
        replay_open_signal_bars(r, frame, end, expiry_seconds=r["expiry_s"],
                                tp1_r=first, tp2_r=2.5, tp1_weight=.5)
    stats = summary(rows, now)
    frozen = book.get("identity", identity)
    if not gap and identity and frozen == identity:
        risk_cfg = cfg if slot else replace(cfg, risk_per_trade_pct=.0025, risk_per_trade_4h_pct=.00125)
        seen = {(r["sym"], r["decision"]) for r in rows}
        active = [r for r in rows if r["status"] == "OPEN"]
        admitted = 0
        for row in _eligible(candidates, max(now, observed_at or now), delay, first, slot, context_rank=context_rank):
            if slot and admitted >= MAX_ALERTS_PER_SCAN:
                break
            if len(rows) >= LIMIT:
                break
            if (row["sym"], row["decision"]) in seen or any(r["sym"] == row["sym"] for r in active):
                continue
            ok, _, risk = check_portfolio_risk_gate(
                row["dir"], [r["dir"] for r in active], stats["daily_r"], stats["dd_pct"],
                cfg=risk_cfg, timeframe=row["tf"], open_pre_tp1_risks=[r["risk_pct"]/100 for r in active])
            if ok:
                row["risk_pct"] = risk * 100
                admitted += 1
                active.append(row)
                rows.append(row)
    if not rows:
        return {}
    return dict(identity=frozen, rows=rows, gap=gap, model_changed=identity != frozen,
                stats=summary(rows, now))


def paired_books(state, candidates, frames, now, fingerprints, slot, threshold, cfg, delay, observed_at, *, match=MATCH):
    """Same observed opportunities, separate exposure, targets and completed-minute exits."""
    is_context = match in (CONTEXT_MATCH, LEGACY_MATCHES[1])
    if match not in (MATCH, MAE_MATCH, CONTEXT_MATCH, *LEGACY_MATCHES) or (match != MATCH) != (slot == "mae"):
        raise ValueError("Unexpected paper policy pair")
    control, rival = match
    ids = [slot, fingerprints.get(slot), fingerprints.get("xgb"), threshold]
    frozen = next((state[k]["identity"] for k in match if state.get(k)), ids)
    aligned = all(state[k].get("identity") == frozen for k in match if state.get(k))
    valid = (aligned and frozen == ids and all(ids[:3]) and slot != "xgb"
             and finite_real(threshold) and threshold >= MIN_ENTRY_R)
    common = []
    if valid and all(len(state.get(k, {}).get("rows", [])) < LIMIT for k in match):
        for r in candidates:
            preds = r.get("model_preds", {})
            fp = r.get("model_fingerprints", {})
            if (r.get("grade") not in ("A+", "A", "B+", "B") or r.get("rule_vetoed")
                    or not finite_real(r.get("score")) or not 70 <= r["score"] <= 100
                    or not all(fp.get(k) == fingerprints[k] and finite_real(preds.get(k))
                               for k in (slot, "xgb"))):
                continue
            if is_context and (type(r.get("confirmations")) is not int or not -1 <= r["confirmations"] <= 4):
                continue
            if match != MATCH:
                from production_policy import mae_pass
                if preds["mae"] != preds["xgb"] or (r.get("setup") in ("Volume Breakout", "Breakout Retest")
                                                    and not finite_real(r.get("mae_r"))):
                    continue
                expected = preds["mae"] >= threshold and mae_pass(r.get("setup"), r.get("mae_r"))
                if (r.get("model_gates") or {}).get("mae") is not expected:
                    continue
            common.append(r)

    def replay(ideas):
        out = {}
        for key, name, first in ((control, slot, 1.5 if match == MATCH else 1.2),
                                 (rival, slot if is_context else "xgb", 1.2)):
            eligible = [r for r in ideas if r["model_preds"][name] >= (threshold if key == control or is_context else MIN_ENTRY_R)
                        and (name != "mae" or r["model_gates"]["mae"])]
            book = advance(state.get(key, {}), eligible, frames, now, ids if valid else None,
                           cfg, delay, observed_at=observed_at, first=first, slot=name,
                           context_rank=is_context and key == rival)
            if book:
                out[key] = book
        return out

    result = replay(common)
    if common and any(b["gap"] for b in result.values()):
        # Do not start new positions on either side with incomplete coverage.
        result = replay([])
    return result
