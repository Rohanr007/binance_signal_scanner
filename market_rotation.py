"""Archive-only comparison. No production model, Telegram or order access."""
from collections import Counter

import numpy as np
import pandas as pd

from entry_policy import MIN_ENTRY_R
from market_benchmark import summarize
from market_signals import HORIZON, TF_H, entry_action, event_id, spot_exit, telegram_card


def confirmed(rows):
    """Both independent forecasts must clear the floor at the same close."""
    valid = rows[np.isfinite(rows.edge) & (rows.edge >= MIN_ENTRY_R)]
    valid = valid[valid.tf.isin(["1h","4h"]) & (
        ((valid.market == "spot") & (valid.side == 1)) |
        ((valid.market == "futures") & valid.side.isin([-1,1])))]
    identity = ["market", "symbol", "decision", "side"]
    valid = valid[valid.groupby(identity).tf.transform("nunique") == 2]
    return valid.sort_values("edge", ascending=False, kind="stable").drop_duplicates(identity)


def replay(candidates, *, futures=True, spot=True):
    """One shared slot. An unavailable futures book gives no directional evidence."""
    chosen = []
    counts = Counter()
    busy_until = None
    book = candidates[candidates.market.isin(
        (["futures"] if futures else []) + (["spot"] if spot else []))]
    book = book.sort_values(["decision", "market", "edge", "symbol"],
                            ascending=[True, True, False, True])
    for ts, group in book.groupby("decision", sort=False):
        if busy_until is not None and ts < busy_until:
            continue
        shorts = set(group.loc[group.side == -1, "symbol"])
        longs = set(group.loc[(group.market == "futures") & (group.side == 1), "symbol"])
        for row in group.itertuples():
            if row.market == "spot" and row.symbol in shorts:
                continue
            if row.market == "futures" and row.symbol in shorts & longs:
                continue
            action = entry_action(row.market, row.side, row.edge)
            if not action:
                continue
            if row.end <= ts:
                raise ValueError("noncausal exit")
            key = event_id(row.market, row.symbol, action, row.tf, str(ts))
            telegram_card(row.market, row.symbol, action, row.tf, price=row.entry,
                          stop=row.stop, edge=row.edge)
            counts[action] += 1
            if row.market == "spot":
                exit_action = spot_exit(open_signal=True, stop_hit=row.reason == "protective_stop",
                                        expired=row.reason == "time_exit")
                if exit_action != "SELL":
                    raise ValueError("missing protective exit")
                event_id("spot", row.symbol, exit_action, row.tf, str(row.end), position_id=key)
                telegram_card("spot", row.symbol, exit_action, row.tf, price=row.exit_px,
                              position_id=key, reason=row.reason)
                counts[exit_action] += 1
            chosen.append(row)
            busy_until = row.end
            break
    return {**summarize(chosen), "events":dict(counts)}


def compare(spot, futures):
    """Intersect holdouts. Trim the full horizon to avoid favoring early stops."""
    start = max(spot.decision.min(), futures.decision.min())
    end = min(spot.decision.max(), futures.decision.max()) - pd.Timedelta(hours=HORIZON*max(TF_H.values()))
    if pd.isna(start) or pd.isna(end) or start >= end:
        return {"status":"insufficient_overlap", "promotion_allowed":False}
    both = pd.concat([spot, futures], ignore_index=True)
    signals = confirmed(both[both.decision.between(start,end)])
    return {"status":"observed_holdout_only", "promotion_allowed":False,
            "start":str(start), "end":str(end),
            "futures_only":replay(signals, spot=False),
            "futures_off":replay(signals, futures=False),
            "rotation":replay(signals)}
