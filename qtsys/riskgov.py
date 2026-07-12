"""riskgov.py — the adaptive risk governor: "high calculated risk", bounded.

Scales position sizing UP only when the live book has PROVEN edge with a clean
drawdown and streak, and cuts hard the moment drawdown, a losing streak, or a
volatility spike appears. Every scalar is deterministic and clamped to
[0.25, 1.5]; the edge bonus is the ONLY thing that can lift size above 1.0 and
it is fenced so it can never fire during a drawdown or a losing streak
(anti-martingale — asserted in the self-test).

On top of the size scalar it ENFORCES two hard governors against the persisted
equity curve (not the client-side fiction the UI used to show):
  * weekly loss ≤ −6%  → gate new entries until the next ISO week,
  * drawdown ≤ −12% from the all-time peak → kill switch (operator resume).

State in riskgov.db (gitignored, like every *.db). The daily-loss breaker,
gateway pretrade checks, and the 60-paper-day live lock are untouched — this
sits on top of them, never weakening them.

Run:  python -m qtsys.riskgov        (synthetic drawdown/weekly/edge self-test)
"""
from __future__ import annotations

import datetime
import json
import math
import os
import sqlite3
import time

HERE = os.path.dirname(__file__)

MULT_LO, MULT_HI = 0.25, 1.5      # same hard band as learning (invariant 6)
WEEKLY_GATE = -0.06               # weekly loss that gates new entries
MAX_DRAWDOWN = -0.12              # drawdown from peak that halts the book
EDGE_MIN_TRADES = 30              # proven-edge precondition for any size bonus
CURVE_KEEP_DAYS = 90


def _default_db(name: str) -> str:
    return os.path.join(HERE, name)


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


def _iso_week(ts: float | None = None) -> str:
    d = datetime.date.fromtimestamp(ts if ts is not None else time.time())
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


class RiskGovernor:
    def __init__(self, db_path: str | None = None, journal_db: str | None = None,
                 log=None, notify=None):
        self.db = sqlite3.connect(db_path or _default_db("riskgov.db"),
                                  check_same_thread=False)
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS equity_curve(ts REAL PRIMARY KEY, equity REAL);
        CREATE TABLE IF NOT EXISTS gov_log(ts REAL, multiplier REAL,
          components TEXT, reasons TEXT);
        CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);""")
        self.db.commit()
        self.journal_db = journal_db or _default_db("journal.db")
        self.log = log or (lambda *a, **k: None)
        self.notify = notify or (lambda *a, **k: None)

    # ------------------------------------------------------------ kv helpers
    def _get(self, k, d=None):
        r = self.db.execute("SELECT v FROM kv WHERE k=?", (k,)).fetchone()
        return r[0] if r else d

    def _set(self, k, v):
        self.db.execute("INSERT OR REPLACE INTO kv VALUES (?,?)", (k, str(v)))
        self.db.commit()

    # --------------------------------------------------------- equity curve
    def record_equity(self, equity: float, min_interval_s: float = 60) -> bool:
        """Throttled append of the real account equity; prunes to ~90 days.
        Returns True if a point was written."""
        if not equity or equity <= 0:
            return False
        now = time.time()
        last = self.db.execute("SELECT MAX(ts) FROM equity_curve").fetchone()[0]
        if last is not None and now - last < min_interval_s:
            return False
        self.db.execute("INSERT OR REPLACE INTO equity_curve VALUES (?,?)",
                        (now, float(equity)))
        self.db.execute("DELETE FROM equity_curve WHERE ts < ?",
                        (now - CURVE_KEEP_DAYS * 86400,))
        self.db.commit()
        return True

    def _curve(self) -> list[tuple]:
        return self.db.execute(
            "SELECT ts, equity FROM equity_curve ORDER BY ts").fetchall()

    # ------------------------------------------------------ journal-derived
    def _recent_results(self, n: int = 10) -> list[bool]:
        """Win/loss booleans for the last n closed trades (oldest→newest)."""
        try:
            import pandas as pd
            jdb = sqlite3.connect(self.journal_db)
            df = pd.read_sql("SELECT ts, net_ret FROM trades ORDER BY ts DESC "
                             f"LIMIT {int(n)}", jdb)
            jdb.close()
            rets = pd.to_numeric(df.get("net_ret"), errors="coerce").dropna()
            return [bool(r > 0) for r in rets.tolist()][::-1]
        except Exception:
            return []

    def _expectancy(self, n: int = 30) -> tuple[float, float, int]:
        """(mean, standard-error, count) of the last n closed-trade returns."""
        try:
            import pandas as pd
            jdb = sqlite3.connect(self.journal_db)
            df = pd.read_sql("SELECT ts, net_ret FROM trades ORDER BY ts DESC "
                             f"LIMIT {int(n)}", jdb)
            jdb.close()
            rets = pd.to_numeric(df.get("net_ret"), errors="coerce").dropna().tolist()
        except Exception:
            rets = []
        k = len(rets)
        if not k:
            return 0.0, 0.0, 0
        mean = sum(rets) / k
        se = 0.0
        if k > 1:
            var = sum((r - mean) ** 2 for r in rets) / (k - 1)
            se = math.sqrt(var / k)
        return mean, se, k

    # ------------------------------------------------------------ vol regime
    def _vix(self) -> float | None:
        try:
            from .data import load_real
            v = load_real("VIX")
            return float(v["close"].iloc[-1])
        except Exception:
            return None

    def _book_vol_spike(self) -> bool:
        """Realized book vol (10d) above 1.5× its own 60d median — a regime
        shift in the account's own P&L, independent of the index."""
        curve = self._curve()
        if len(curve) < 30:
            return False
        eq = [e for _, e in curve]
        rets = [(eq[i] / eq[i - 1] - 1) for i in range(1, len(eq)) if eq[i - 1]]
        if len(rets) < 30:
            return False

        def _std(xs):
            if len(xs) < 2:
                return 0.0
            m = sum(xs) / len(xs)
            return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

        recent = _std(rets[-10:])
        window = [_std(rets[i - 10:i]) for i in range(10, len(rets) + 1)]
        window = [w for w in window if w > 0]
        if len(window) < 5 or recent <= 0:
            return False
        window.sort()
        median = window[len(window) // 2]
        return median > 0 and recent > 1.5 * median

    def _vol_scalar(self) -> tuple[float, str, str]:
        vix = self._vix()
        if vix is not None and vix > 32:
            return 0.6, "HIGH", f"VIX {vix:.0f} > 32 — half-plus risk cut"
        if (vix is not None and vix > 25) or self._book_vol_spike():
            why = (f"VIX {vix:.0f} > 25" if vix is not None and vix > 25
                   else "book realized vol > 1.5× its 60d median")
            return 0.75, "ELEVATED", f"{why} — risk trimmed"
        return 1.0, "NORMAL", ""

    # --------------------------------------------------------------- snapshot
    def snapshot(self) -> dict:
        curve = self._curve()
        equity = curve[-1][1] if curve else 0.0
        peak = max((e for _, e in curve), default=equity) or equity
        drawdown = (equity / peak - 1.0) if peak else 0.0
        # week change vs the first point at least 7 days old
        now = time.time()
        wk_ref = next((e for ts, e in curve if ts >= now - 7 * 86400), None)
        if wk_ref is None and curve:
            wk_ref = curve[0][1]
        week_change = (equity / wk_ref - 1.0) if wk_ref else 0.0
        # 30d daily Sharpe from the curve's daily returns
        eq = [e for _, e in curve]
        rets = [(eq[i] / eq[i - 1] - 1) for i in range(1, len(eq)) if eq[i - 1]]
        rets = rets[-30:]
        sharpe = 0.0
        if len(rets) >= 5:
            m = sum(rets) / len(rets)
            sd = math.sqrt(sum((r - m) ** 2 for r in rets) / (len(rets) - 1)) \
                if len(rets) > 1 else 0.0
            sharpe = (m / sd * math.sqrt(252)) if sd else 0.0
        exp, _se, _n = self._expectancy(30)
        from .sizing import streak_mult
        streak = streak_mult(self._recent_results(10))
        _vs, regime, _why = self._vol_scalar()
        return {"equity": round(equity, 2), "peak": round(peak, 2),
                "drawdown": round(drawdown, 4), "week_change": round(week_change, 4),
                "daily_sharpe_30d": round(sharpe, 3),
                "trade_expectancy_30": round(exp, 5),
                "streak_mult": streak, "vol_regime": regime}

    # -------------------------------------------------------------- multiplier
    def multiplier(self) -> dict:
        from .sizing import throttle_mult, streak_mult
        snap = self.snapshot()
        dd_throttle = throttle_mult(snap["drawdown"])
        streak = streak_mult(self._recent_results(10))
        vol_scalar, regime, vol_why = self._vol_scalar()
        # EDGE BONUS — the only lever above 1.0. Fenced: it can fire ONLY with a
        # proven positive live edge AND a perfectly clean drawdown and streak, so
        # it can never add size into weakness (anti-martingale).
        exp, se, n = self._expectancy(30)
        edge_bonus, edge_why = 1.0, ""
        clean = dd_throttle >= 1.0 and streak >= 1.0
        if clean and n >= EDGE_MIN_TRADES and exp > 0 and se > 0:
            z = exp / se
            if z > 0:
                edge_bonus = _clamp(1.0 + 0.1 * z, 1.0, MULT_HI)
                edge_why = (f"proven edge: {n} trades, expectancy {exp:+.3f} "
                            f"(z {z:.1f}) with clean dd/streak")
        value = _clamp(dd_throttle * streak * vol_scalar * edge_bonus,
                       MULT_LO, MULT_HI)
        # a weekly gate floors the multiplier as well as blocking entries
        if self.entry_blocked():
            value = min(value, MULT_LO)
        reasons = []
        if dd_throttle < 1.0:
            reasons.append(f"drawdown throttle ×{dd_throttle:g} "
                           f"(dd {snap['drawdown']:.1%})")
        if streak < 1.0:
            reasons.append("losing-streak brake ×0.5")
        if vol_why:
            reasons.append(vol_why)
        if edge_why:
            reasons.append(edge_why)
        if not reasons:
            reasons.append("normal regime — neutral sizing")
        components = {"dd_throttle": dd_throttle, "streak": streak,
                      "vol_scalar": vol_scalar, "edge_bonus": round(edge_bonus, 3),
                      "vol_regime": regime}
        self._maybe_log(value, components, reasons)
        return {"value": round(value, 3), "components": components,
                "reasons": reasons}

    def _maybe_log(self, value: float, components: dict, reasons: list) -> None:
        last = self._get("last_mult")
        prev = float(last) if last is not None else None
        if prev is None or abs(value - prev) > 0.05:
            self.db.execute("INSERT INTO gov_log VALUES (?,?,?,?)",
                            (time.time(), value, json.dumps(components),
                             json.dumps(reasons)))
            self._set("last_mult", value)
            if prev is not None:
                self.log("RiskGovernor",
                         f"size multiplier {prev:.2f}→{value:.2f}: "
                         f"{'; '.join(reasons)}", "warn")
                self.notify("QTSYS · risk sizing",
                            f"multiplier {prev:.2f}→{value:.2f} — "
                            f"{reasons[0]}", "normal")

    def gov_log(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute("SELECT ts,multiplier,components,reasons FROM "
                               "gov_log ORDER BY ts DESC LIMIT ?",
                               (limit,)).fetchall()
        out = []
        for ts, m, comp, rs in rows:
            try:
                comp = json.loads(comp) if comp else {}
                rs = json.loads(rs) if rs else []
            except Exception:
                comp, rs = {}, []
            out.append({"ts": ts, "multiplier": m, "components": comp,
                        "reasons": rs})
        return out

    # -------------------------------------------------------------- enforce
    def entry_blocked(self) -> str | None:
        """Reason string if the weekly-loss gate is active for THIS ISO week."""
        gate = self._get("weekly_gate")
        if gate and gate == _iso_week():
            return f"weekly-loss gate active ({gate}) — new entries blocked"
        return None

    def enforce(self, gw=None) -> dict:
        """Apply the two hard governors against the persisted curve. Idempotent
        and safe to call every tick."""
        snap = self.snapshot()
        actions = []
        # weekly loss gate — set once per ISO week, auto-expires next week
        if snap["week_change"] <= WEEKLY_GATE and self._get("weekly_gate") != _iso_week():
            self._set("weekly_gate", _iso_week())
            actions.append("weekly_gate")
            self.log("RiskGovernor", f"weekly loss {snap['week_change']:.1%} ≤ "
                     f"{WEEKLY_GATE:.0%} — entries gated until next week", "warn")
            self.notify("QTSYS · weekly loss gate",
                        f"week {snap['week_change']:.1%} hit the {WEEKLY_GATE:.0%} "
                        "limit — new entries blocked until next ISO week", "high")
        # max drawdown halt — hands off to the existing kill switch
        if snap["drawdown"] <= MAX_DRAWDOWN and gw is not None \
                and not getattr(gw, "halted", False):
            gw.halt(f"max-drawdown governor: {snap['drawdown']:.1%} ≤ "
                    f"{MAX_DRAWDOWN:.0%} from peak {snap['peak']:,.0f} — resume "
                    "required from the terminal", kind="max_drawdown")
            actions.append("max_drawdown_halt")
            self.notify("QTSYS · max-drawdown halt",
                        f"drawdown {snap['drawdown']:.1%} hit the {MAX_DRAWDOWN:.0%} "
                        "governor — trading halted, operator resume required",
                        "urgent")
        return {"actions": actions, "snapshot": snap}


# ------------------------------------------------------------------ self-test
class _FakeGW:
    def __init__(self):
        self.halted = False
        self.halt_reason = ""
        self.halt_kind = ""

    def halt(self, reason, kind=""):
        self.halted, self.halt_reason, self.halt_kind = True, reason, kind


def _selftest():
    import tempfile
    lpath = tempfile.mktemp(suffix=".db")
    jpath = tempfile.mktemp(suffix=".db")
    # empty journal so streak/expectancy default cleanly
    from .journal import Journal
    Journal(jpath)
    rg = RiskGovernor(lpath, journal_db=jpath)

    # empty curve -> neutral multiplier 1.0 (no behavior change on fresh install)
    assert rg.multiplier()["value"] == 1.0, rg.multiplier()
    assert rg.snapshot()["drawdown"] == 0.0

    # bounds: whatever happens, the multiplier stays inside [0.25, 1.5]
    for v in rg.multiplier()["components"].values():
        pass
    assert MULT_LO <= rg.multiplier()["value"] <= MULT_HI

    # synthetic 13% DRAWDOWN -> max-drawdown governor halts a fake gateway.
    # write points bypassing the 60s throttle (explicit ts).
    import time as _t
    base = _t.time() - 5 * 86400
    pts = [(base + i * 3600, e) for i, e in enumerate(
        [100_000, 101_000, 102_000, 100_000, 95_000, 88_740])]  # -13% off peak
    for ts, e in pts:
        rg.db.execute("INSERT OR REPLACE INTO equity_curve VALUES (?,?)", (ts, e))
    rg.db.commit()
    snap = rg.snapshot()
    assert snap["drawdown"] <= -0.12, snap
    gw = _FakeGW()
    res = rg.enforce(gw)
    assert gw.halted and gw.halt_kind == "max_drawdown", (gw.halted, gw.halt_kind)
    assert "max_drawdown_halt" in res["actions"]

    # WEEKLY -6% gate: a curve that falls 6% inside the last week sets the gate
    # and blocks entries; multiplier is floored.
    lpath2 = tempfile.mktemp(suffix=".db")
    rg2 = RiskGovernor(lpath2, journal_db=jpath)
    now = _t.time()
    wk = [(now - 6 * 86400, 100_000), (now - 3 * 86400, 97_000),
          (now - 60, 93_000)]                       # -7% on the week
    for ts, e in wk:
        rg2.db.execute("INSERT OR REPLACE INTO equity_curve VALUES (?,?)", (ts, e))
    rg2.db.commit()
    assert rg2.snapshot()["week_change"] <= WEEKLY_GATE, rg2.snapshot()
    rg2.enforce(None)
    assert rg2.entry_blocked(), "weekly gate should block entries"
    assert rg2.multiplier()["value"] <= MULT_LO, "gate floors the multiplier"

    # EDGE BONUS anti-martingale: with 40 WINNERS but the book in a real
    # drawdown, the bonus must NOT fire (edge_bonus == 1.0). Then, with a clean
    # curve, the same wins DO lift the multiplier above 1.0.
    jwin = tempfile.mktemp(suffix=".db")
    jj = Journal(jwin)
    for i in range(40):
        jj.log(setup_id="w", asset="X", side="LONG", regime_trend="AUTO",
               net_ret=0.03 + (0.01 if i % 2 else -0.01), exit_reason="target",
               loss_within_plan="True")
    # (a) in drawdown -> bonus fenced off
    rg3 = RiskGovernor(tempfile.mktemp(suffix=".db"), journal_db=jwin)
    for i, e in enumerate([100_000, 105_000, 90_000]):     # -14% drawdown
        rg3.db.execute("INSERT OR REPLACE INTO equity_curve VALUES (?,?)",
                       (base + i * 3600, e))
    rg3.db.commit()
    m3 = rg3.multiplier()
    assert m3["components"]["edge_bonus"] == 1.0, \
        f"edge bonus must not fire in a drawdown: {m3}"
    assert m3["value"] <= 1.0, m3
    # (b) clean, rising curve -> proven edge lifts the multiplier above 1.0
    rg4 = RiskGovernor(tempfile.mktemp(suffix=".db"), journal_db=jwin)
    for i, e in enumerate([100_000, 100_500, 101_000, 101_500, 102_000, 102_500]):
        rg4.db.execute("INSERT OR REPLACE INTO equity_curve VALUES (?,?)",
                       (base + i * 3600, e))
    rg4.db.commit()
    m4 = rg4.multiplier()
    assert m4["components"]["edge_bonus"] > 1.0, f"clean proven edge should lift: {m4}"
    assert 1.0 < m4["value"] <= MULT_HI, m4

    for p in (lpath, lpath2, jpath, jwin,
              lpath + "-wal", lpath + "-shm", lpath2 + "-wal", lpath2 + "-shm"):
        try:
            os.remove(p)
        except OSError:
            pass
    print("riskgov self-test ✓  empty→1.0 neutral, 13% drawdown→halt, weekly "
          "−6%→gate+floor, edge bonus fenced (no lift in drawdown, lifts only on "
          "a clean proven edge), multiplier bounded [0.25,1.5]")


if __name__ == "__main__":
    _selftest()
