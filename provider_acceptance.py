"""Offline, research-only acceptance gate. No provider calls or production imports.

Input must be normalized to UTC integer seconds, native base-asset volume and
explicit exchange/contract identity. Authorization, archive provenance and unit
mapping must be established outside this checker; unknown is never a pass.
Run this module directly for synthetic regression tests.
"""
import math
import unittest
from dataclasses import dataclass


@dataclass(frozen=True)
class Identity:
    venue: str
    contract: str
    market_type: str
    quote: str
    volume_unit: str


def finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("non-numeric value")
    if not math.isfinite(value):
        raise ValueError("non-finite value")
    return value


def checked_bars(rows, step, now):
    bars = {}
    for row in rows:
        if len(row) != 6:
            raise ValueError("invalid candle schema")
        t, o, h, l, c, v = map(finite, row)
        if type(t) is not int or t % step or t + step > now:
            raise ValueError("misaligned or unfinished bar")
        if t in bars or not (0 < l <= o <= h and l <= c <= h and v >= 0):
            raise ValueError("duplicate or invalid OHLCV")
        bars[t] = (o, h, l, c, v)
    times = sorted(bars)
    if len(times) < 24 or any(b-a != step for a,b in zip(times,times[1:])):
        raise ValueError("insufficient or gapped history")
    return bars


def assess_candles(identity, archive_identity, live, archive, step, now,
                   *, authorized=False, archive_verified=False):
    if authorized is not True or archive_verified is not True:
        raise ValueError("authorization or independent archive unverified")
    if (identity != archive_identity or identity.market_type != "linear_perpetual"
            or not all((identity.venue, identity.contract, identity.quote))
            or identity.volume_unit != "base_asset"):
        raise ValueError("incompatible contract or volume units")
    if type(step) is not int or step not in (3600, 14400) or type(now) is not int:
        raise ValueError("invalid interval or time")
    a,b = checked_bars(live,step,now), checked_bars(archive,step,now)
    if max(a) != now//step*step-step:
        raise ValueError("stale closed candle")
    overlap = sorted(a.keys() & b.keys())
    if len(overlap)<24:
        raise ValueError("insufficient independent archive overlap")
    if any(not math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-9)
           for t in overlap for x,y in zip(a[t],b[t])):
        raise ValueError("native archive mismatch")
    return {"status":"pass", "overlap":len(overlap),
            "interval_seconds":step, "latest_closed_open":max(a)}


def assess_snapshot(identity, expected, values, now, funding_interval_seconds):
    """Values map field to (normalized value, source observation UTC seconds).
    Funding is a signed decimal per documented interval, OI in base asset,
    and mark in quote units; caller must establish semantics before calling.
    """
    if identity != expected or identity.market_type != "linear_perpetual":
        raise ValueError("wrong instrument")
    if type(now) is not int or type(funding_interval_seconds) is not int or not (
            3600 <= funding_interval_seconds <= 86400):
        raise ValueError("invalid timestamp or funding interval")
    limits = {"mark":120, "open_interest":600,
              "funding":funding_interval_seconds+600}
    if set(values) != set(limits):
        raise ValueError("missing or unexpected field")
    ages = {}
    for field, limit in limits.items():
        value,t = values[field]
        finite(value)
        if type(t) is not int or not 0 <= now-t <= limit:
            raise ValueError("missing, future or stale timestamp")
        if field == "mark" and value <= 0 or field == "open_interest" and value < 0:
            raise ValueError("invalid market observation")
        ages[field] = now-t
    return {"status":"pass","ages_seconds":ages}


class SyntheticTests(unittest.TestCase):
    def setUp(self):
        self.i = Identity("example","BTCUSDT","linear_perpetual","USDT","base_asset")
        self.step = 3600
        self.now = 3600*100
        self.rows = [(t*self.step,100,110,90,105,12) for t in range(70,100)]

    def check(self, a=None, b=None, archive_identity=None, **flags):
        return assess_candles(self.i,archive_identity or self.i,
            self.rows if a is None else a,self.rows if b is None else b,
            self.step,self.now, **({"authorized":True,"archive_verified":True}|flags))

    def test_exact_parity(self):
        self.assertEqual(self.check()["overlap"],30)

    def test_four_hour_parity(self):
        self.step=14400
        self.now=14400*100
        self.rows=[(t*self.step,100,110,90,105,12) for t in range(70,100)]
        self.assertEqual(self.check()["overlap"],30)

    def test_missing_authorization(self):
        with self.assertRaises(ValueError): self.check(authorized=False)

    def test_unverified_archive(self):
        with self.assertRaises(ValueError): self.check(archive_verified=False)

    def test_wrong_contract(self):
        with self.assertRaises(ValueError):
            self.check(archive_identity=Identity("other","BTCUSDT","linear_perpetual","USDT","base_asset"))

    def test_stale(self):
        with self.assertRaises(ValueError): self.check(a=self.rows[:-1])

    def test_gap(self):
        with self.assertRaises(ValueError): self.check(a=self.rows[:10]+self.rows[11:])

    def test_duplicate(self):
        with self.assertRaises(ValueError): self.check(a=self.rows+[self.rows[-1]])

    def test_unfinished(self):
        with self.assertRaises(ValueError): self.check(a=self.rows+[(self.now,100,110,90,105,12)])

    def test_mismatch(self):
        with self.assertRaises(ValueError): self.check(b=self.rows[:-1]+[(99*self.step,100,110,90,104,12)])

    def test_nonfinite(self):
        with self.assertRaises(ValueError): self.check(a=self.rows[:-1]+[(99*self.step,100,110,90,float("nan"),12)])

    def test_short_overlap(self):
        b=[(t*self.step,100,110,90,105,12) for t in range(45,74)]
        with self.assertRaises(ValueError): self.check(b=b)

    def test_snapshot(self):
        v={"mark":(100,self.now-5),"open_interest":(10,self.now-5),
           "funding":(-.001,self.now-500)}
        self.assertEqual(assess_snapshot(self.i,self.i,v,self.now,28800)["status"],"pass")
        for field,replacement in [("mark",(100,self.now-121)),
                ("open_interest",(-1,self.now-5)),("funding",(float("inf"),self.now)),
                ("funding",(0,self.now+1))]:
            with self.assertRaises(ValueError):
                assess_snapshot(self.i,self.i,v|{field:replacement},self.now,28800)
        with self.assertRaises(ValueError):
            assess_snapshot(self.i,self.i,{"mark":v["mark"]},self.now,28800)


if __name__ == "__main__":
    unittest.main()
