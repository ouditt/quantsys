"""learning.py — the system learns from its OWN live outcomes.

Deterministic statistics, never LLM training: per-strategy and per-agent
scorecards built from the live trade journal + managed-position excursions,
blended with the certified backtest prior, feeding a BOUNDED size multiplier
and promote/demote/exit-tune decisions back into the daily plan.

The two rules that keep this honest:
  * Anti-martingale — the multiplier is a monotone-increasing function of the
    proven live edge, clamped to [0.25, 1.5]. A losing run lowers the edge, so
    it can only ever CUT size, never raise it. Asserted in the self-test.
  * Evidence-gated — below LIVE_MIN (30) live trades the backtest prior
    dominates (shrinkage k=30) and the multiplier is exactly 1.0, so an empty
    learning.db reproduces the pre-learning sizing byte-for-byte.

State in learning.db (gitignored, like every other *.db). Every promote /
demote / restore / exit-tune is appended to `decisions` for a full audit trail.

Run:  python -m qtsys.learning        (synthetic drift/promote/streak self-test)
"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import time

HERE = os.path.dirname(__file__)

# --- bounds (clamped at BOTH producer here and consumer in tradeplan.draft) ---
MULT_LO, MULT_HI = 0.25, 1.5      # invariant 6: anti-martingale size clamp
LIVE_MIN = 30                     # trades before live evidence can move sizing
PRIOR_K = 30                      # shrinkage weight of the backtest prior
EXIT_MIN = 20                     # closed trades before exit params may be tuned
ATR_STOP_LO, ATR_STOP_HI = 1.0, 2.5
R_MULT_LO, R_MULT_HI = 1.5, 3.0
_DRIFT_SE = 1.0                   # ±1 SE band for promote/demote


def _default_db(name: str) -> str:
    return os.path.join(HERE, name)


# ------------------------------------------------------------------- store
class LearningStore:
    """learning.db — the auditable decision + tuning history."""

    def __init__(self, db_path: str | None = None):
        self.db = sqlite3.connect(db_path or _default_db("learning.db"),
                                  check_same_thread=False)
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS decisions(
          ts REAL, strategy TEXT, action TEXT, reason TEXT, detail TEXT);
        CREATE TABLE IF NOT EXISTS exit_params(
          strategy TEXT PRIMARY KEY, atr_stop REAL, r_multiple REAL,
          updated_ts REAL, reason TEXT);
        CREATE TABLE IF NOT EXISTS agent_scores(
          ts REAL, agent TEXT, flag TEXT, n_flagged INTEGER,
          exp_flagged REAL, exp_unflagged REAL, verdict TEXT);""")
        self.db.commit()

    # -- decisions ---------------------------------------------------------
    def log_decision(self, strategy: str, action: str, reason: str,
                     detail: dict | None = None) -> None:
        self.db.execute(
            "INSERT INTO decisions VALUES (?,?,?,?,?)",
            (time.time(), strategy, action, reason,
             json.dumps(detail or {}, default=str)))
        self.db.commit()

    def decisions(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute(
            "SELECT ts,strategy,action,reason,detail FROM decisions "
            "ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        out = []
        for ts, strat, act, reason, detail in rows:
            try:
                d = json.loads(detail) if detail else {}
            except Exception:
                d = {}
            out.append({"ts": ts, "strategy": strat, "action": act,
                        "reason": reason, "detail": d})
        return out

    def last_action(self, strategy: str) -> str | None:
        r = self.db.execute(
            "SELECT action FROM decisions WHERE strategy=? ORDER BY ts DESC "
            "LIMIT 1", (strategy,)).fetchone()
        return r[0] if r else None

    # -- exit params -------------------------------------------------------
    def set_exit_params(self, strategy: str, atr_stop: float, r_multiple: float,
                        reason: str = "") -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO exit_params VALUES (?,?,?,?,?)",
            (strategy, float(atr_stop), float(r_multiple), time.time(), reason))
        self.db.commit()

    def exit_params(self) -> dict:
        rows = self.db.execute(
            "SELECT strategy,atr_stop,r_multiple FROM exit_params").fetchall()
        return {s: {"atr_stop": a, "r_multiple": r} for s, a, r in rows}

    # -- agent scores ------------------------------------------------------
    def log_agent_score(self, agent: str, flag: str, n_flagged: int,
                        exp_flagged: float, exp_unflagged: float,
                        verdict: str) -> None:
        self.db.execute(
            "INSERT INTO agent_scores VALUES (?,?,?,?,?,?,?)",
            (time.time(), agent, flag, int(n_flagged),
             _num(exp_flagged), _num(exp_unflagged), verdict))
        self.db.commit()

    def agent_scores(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute(
            "SELECT ts,agent,flag,n_flagged,exp_flagged,exp_unflagged,verdict "
            "FROM agent_scores ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        return [{"ts": r[0], "agent": r[1], "flag": r[2], "n_flagged": r[3],
                 "exp_flagged": r[4], "exp_unflagged": r[5], "verdict": r[6]}
                for r in rows]


def _num(x):
    try:
        f = float(x)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------- statistics
def confidence(live_exp: float, live_n: int, prior_exp: float,
               prior_weight: int = PRIOR_K) -> float:
    """Shrinkage blend of live expectancy toward the backtest prior:
    (n·live + k·prior)/(n+k). With <k live trades the prior dominates, so a
    handful of lucky/unlucky fills cannot swing sizing."""
    n = max(int(live_n), 0)
    k = max(int(prior_weight), 0)
    if n + k == 0:
        return float(prior_exp)
    return (n * float(live_exp) + k * float(prior_exp)) / (n + k)


def _edge_z(live_exp: float, live_se: float, prior_exp: float) -> float:
    """Standardized live-vs-backtest edge. Positive = live is beating the
    certified prior; negative = drifting below it."""
    if not live_se or live_se <= 0 or live_se != live_se:
        return 0.0
    return (float(live_exp) - float(prior_exp)) / live_se


def _state(n: int, live_exp: float, live_se: float, prior_exp: float) -> str:
    """PROMOTED / NORMAL / DEMOTED under the ±1·SE drift rule; NORMAL until
    there are LIVE_MIN live trades (the prior alone never promotes or demotes)."""
    if n < LIVE_MIN or not live_se or live_se <= 0:
        return "NORMAL"
    z = _edge_z(live_exp, live_se, prior_exp)
    if z <= -_DRIFT_SE:
        return "DEMOTED"
    if z >= _DRIFT_SE:
        return "PROMOTED"
    return "NORMAL"


def size_multiplier(card: dict) -> float:
    """Bounded size multiplier from a scorecard. Monotone-increasing in the
    proven live edge and clamped to [0.25, 1.5] — a losing run lowers the edge
    and can only cut size (anti-martingale), never raise it."""
    n = int(card.get("n") or 0)
    if n < LIVE_MIN:
        return 1.0
    state = card.get("state", "NORMAL")
    z = _edge_z(card.get("expectancy", 0.0), card.get("expectancy_se", 0.0),
               (card.get("backtest") or {}).get("test_exp") or 0.0)
    if state == "PROMOTED":                       # z >= +1 → scale 1.0..1.5
        return _clamp(1.0 + 0.25 * (z - _DRIFT_SE), 1.0, MULT_HI)
    if state == "DEMOTED":                         # z <= -1 → scale 0.5..0.25
        return _clamp(0.5 + 0.25 * (z + _DRIFT_SE), MULT_LO, 0.5)
    return 1.0


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(x)))


# ------------------------------------------------------- scorecard assembly
def _registry_prior(registry_csv: str | None) -> dict:
    """{strategy_id: {dsr, test_exp, test_n}} from registry_summary.csv."""
    path = registry_csv or _default_db("registry_summary.csv")
    prior: dict = {}
    if not os.path.exists(path):
        return prior
    try:
        import pandas as pd
        d = pd.read_csv(path)
        for _, row in d.iterrows():
            sid = str(row.get("id"))
            prior[sid] = {
                "dsr": _num(row.get("dsr")),
                "test_exp": _num(row.get("test_exp")) or 0.0,
                "test_n": int(row.get("test_n") or 0)
                if _num(row.get("test_n")) is not None else 0}
    except Exception:
        pass
    return prior


def strategy_scorecard(journal_db: str | None = None,
                       registry_csv: str | None = None) -> dict:
    """Per-`setup_id` live scorecard joined to the certified backtest prior.
    Grouped by setup_id ALONE — the auto-trader stamps every row regime_trend
    'AUTO', so (setup, regime) grouping would collapse to one bucket anyway."""
    from .journal import Journal
    j = Journal(journal_db or _default_db("journal.db"))
    df = j.frame()
    prior = _registry_prior(registry_csv)
    out: dict = {}
    if df.empty or "setup_id" not in df:
        # still surface pure-backtest rows so the UI shows certified strategies
        for sid, pr in prior.items():
            out[sid] = _card(sid, [], [], pr)
        return out
    import pandas as pd
    df = df[df["setup_id"].notna()]
    for sid, g in df.groupby("setup_id"):
        rets = pd.to_numeric(g.get("net_ret"), errors="coerce").dropna().tolist()
        slip = pd.to_numeric(g.get("slippage_bps_vs_plan"),
                             errors="coerce").dropna().tolist()
        out[str(sid)] = _card(str(sid), rets, slip, prior.get(str(sid)))
    for sid, pr in prior.items():                  # certified-but-untraded
        out.setdefault(sid, _card(sid, [], [], pr))
    return out


def _card(sid: str, rets: list, slip: list, prior: dict | None) -> dict:
    n = len(rets)
    prior = prior or {"dsr": None, "test_exp": 0.0, "test_n": 0}
    if n:
        mean = sum(rets) / n
        wr = sum(1 for r in rets if r > 0) / n
        if n > 1:
            var = sum((r - mean) ** 2 for r in rets) / (n - 1)
            se = math.sqrt(var / n)
        else:
            se = 0.0
        gains = sum(r for r in rets if r > 0)
        losses = -sum(r for r in rets if r < 0)
        pf = (gains / losses) if losses else (float("inf") if gains else 0.0)
    else:
        mean = wr = se = pf = 0.0
    prior_exp = prior.get("test_exp") or 0.0
    card = {
        "n": n, "win_rate": round(wr, 4), "expectancy": mean,
        "expectancy_se": se, "profit_factor": (round(pf, 3)
                                               if pf != float("inf") else None),
        "avg_slippage_bps": round(sum(slip) / len(slip), 2) if slip else None,
        "backtest": {"dsr": prior.get("dsr"), "test_exp": prior_exp,
                     "test_n": prior.get("test_n") or 0},
        "confidence": confidence(mean, n, prior_exp),
        "state": _state(n, mean, se, prior_exp)}
    card["multiplier"] = size_multiplier(card)
    return card


# ------------------------------------------------------ promote / demote loop
def evaluate_promotions(store: LearningStore, scorecard: dict) -> list[dict]:
    """Compare each strategy's current state to the last logged decision and
    append promote/demote/restore rows when it changes. Returns the changes."""
    changes = []
    for sid, card in scorecard.items():
        state = card.get("state", "NORMAL")
        last = store.last_action(sid)
        prev_demoted = last == "demote"
        prev_promoted = last == "promote"
        detail = {k: card.get(k) for k in
                  ("n", "expectancy", "expectancy_se", "multiplier", "backtest")}
        if state == "DEMOTED" and not prev_demoted:
            reason = (f"n={card['n']} live_exp {card['expectancy']:+.4f} < "
                      f"backtest {card['backtest']['test_exp']:+.4f} − 1·SE "
                      "— half-sized and routed to INBOX")
            store.log_decision(sid, "demote", reason, detail)
            changes.append({"strategy": sid, "action": "demote", "reason": reason})
        elif state == "PROMOTED" and not prev_promoted:
            reason = (f"n={card['n']} live_exp {card['expectancy']:+.4f} > "
                      f"backtest {card['backtest']['test_exp']:+.4f} + 1·SE "
                      f"— size ↑ to {card['multiplier']:.2f}x")
            store.log_decision(sid, "promote", reason, detail)
            changes.append({"strategy": sid, "action": "promote", "reason": reason})
        elif state == "NORMAL" and (prev_demoted or prev_promoted):
            reason = (f"n={card['n']} live_exp back within 1·SE of the backtest "
                      "— sizing restored to 1.0x")
            store.log_decision(sid, "restore", reason, detail)
            changes.append({"strategy": sid, "action": "restore", "reason": reason})
    return changes


# ------------------------------------------------------------- exit tuning
def exit_quality(store: LearningStore, managed_db: str | None = None) -> list[dict]:
    """Per-strategy MFE/MAE from closed managed positions → suggested ATR stop
    and R-multiple, clamped to sane bounds, applied only with ≥EXIT_MIN closed
    trades. Every change logged as `exit_tune`."""
    path = managed_db or _default_db("autotrader.db")
    if not os.path.exists(path):
        return []
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("PRAGMA busy_timeout=5000")
    try:
        rows = db.execute(
            "SELECT COALESCE(strategy,'auto'), mfe, mae FROM managed "
            "WHERE status='closed' AND mfe IS NOT NULL AND mae IS NOT NULL"
        ).fetchall()
    except Exception:
        return []
    finally:
        db.close()
    by: dict = {}
    for strat, mfe, mae in rows:
        by.setdefault(str(strat), []).append((float(mfe), float(mae)))
    changes = []
    for sid, obs in by.items():
        if len(obs) < EXIT_MIN:
            continue
        mfes = sorted(m for m, _ in obs)
        maes = sorted(abs(a) for _, a in obs)
        med_mfe = mfes[len(mfes) // 2]
        med_mae = maes[len(maes) // 2]
        if med_mae <= 0:
            continue
        # stop just beyond the typical adverse excursion (in ATR-ratio terms the
        # caller feeds excursions normalized by ATR); target at the realized
        # favorable/adverse ratio. Both clamped so tuning can't run away.
        atr_stop = _clamp(med_mae, ATR_STOP_LO, ATR_STOP_HI)
        r_mult = _clamp(med_mfe / med_mae, R_MULT_LO, R_MULT_HI)
        cur = store.exit_params().get(sid)
        if cur and abs(cur["atr_stop"] - atr_stop) < 0.05 \
                and abs(cur["r_multiple"] - r_mult) < 0.05:
            continue
        reason = (f"n={len(obs)} closed: med MFE {med_mfe:.2f} / MAE {med_mae:.2f} "
                  f"→ atr_stop {atr_stop:.2f}, R {r_mult:.2f}")
        store.set_exit_params(sid, atr_stop, r_mult, reason)
        store.log_decision(sid, "exit_tune", reason,
                           {"atr_stop": atr_stop, "r_multiple": r_mult,
                            "n": len(obs)})
        changes.append({"strategy": sid, "atr_stop": atr_stop,
                        "r_multiple": r_mult})
    return changes


# ------------------------------------------------------------- agent scoring
def agent_scorecard(store: LearningStore | None = None,
                    plan_db: str | None = None,
                    journal_db: str | None = None) -> list[dict]:
    """Was a specialist's critique predictive? Join plan-doc idea flags
    (earnings/liquidity/half-size) to the eventual journal outcome by symbol,
    and compare the expectancy of flagged vs unflagged trades per flag."""
    from .tradeplan import PlanStore
    from .journal import Journal
    pstore = PlanStore(plan_db or _default_db("tradeplan.db"))
    j = Journal(journal_db or _default_db("journal.db"))
    df = j.frame()
    if df.empty:
        return []
    import pandas as pd
    df = df.copy()
    df["net_ret"] = pd.to_numeric(df.get("net_ret"), errors="coerce")
    # outcome by symbol (last known net_ret per traded symbol)
    outcome: dict = {}
    for _, r in df.dropna(subset=["net_ret"]).iterrows():
        outcome[str(r.get("asset"))] = float(r["net_ret"])
    # gather idea flags from every stored plan doc
    FLAGS = {"earnings_flag": "Fundamental Analyst",
             "liquidity_flag": "Microstructure Analyst",
             "half_size": "Validation Officer"}
    tally: dict = {f: {"flagged": [], "unflagged": []} for f in FLAGS}
    try:
        rows = pstore.db.execute("SELECT doc FROM plan").fetchall()
    except Exception:
        rows = []
    for (doc,) in rows:
        try:
            plan = json.loads(doc)
        except Exception:
            continue
        for idea in plan.get("ideas", []):
            sym = str(idea.get("symbol"))
            if sym not in outcome:
                continue
            ret = outcome[sym]
            for flag in FLAGS:
                (tally[flag]["flagged"] if idea.get(flag)
                 else tally[flag]["unflagged"]).append(ret)
    out = []
    for flag, agent in FLAGS.items():
        fl, un = tally[flag]["flagged"], tally[flag]["unflagged"]
        if not fl:
            continue
        exp_fl = sum(fl) / len(fl)
        exp_un = (sum(un) / len(un)) if un else None
        # a critique that flags trades which go on to do WORSE than the rest was
        # predictive; if flagged trades did better, the critique cost edge.
        if exp_un is None:
            verdict = "no baseline"
        elif exp_fl < exp_un:
            verdict = "predictive"
        else:
            verdict = "not predictive"
        if store:
            store.log_agent_score(agent, flag, len(fl), exp_fl,
                                  exp_un if exp_un is not None else 0.0, verdict)
        out.append({"agent": agent, "flag": flag, "n_flagged": len(fl),
                    "exp_flagged": exp_fl, "exp_unflagged": exp_un,
                    "verdict": verdict})
    return out


# ------------------------------------------------------------- plan feedback
def plan_inputs(store: LearningStore | None = None, journal_db: str | None = None,
                registry_csv: str | None = None) -> dict:
    """The bounded feedback the daily planner consumes. Safe on an empty
    install: every strategy defaults to multiplier 1.0 so sizing is unchanged."""
    store = store or LearningStore()
    card = strategy_scorecard(journal_db, registry_csv)
    mult = {sid: c["multiplier"] for sid, c in card.items()
            if c.get("multiplier", 1.0) != 1.0}
    demoted = {sid: c["state"] for sid, c in card.items()
               if c.get("state") == "DEMOTED"}
    return {"strategy_multiplier": mult, "demoted": demoted,
            "exit_params": store.exit_params()}


def nightly_report(store: LearningStore | None = None,
                   journal_db: str | None = None,
                   registry_csv: str | None = None,
                   managed_db: str | None = None) -> str:
    """Run the full learning pass and return a human-readable brief. Called by
    the Report Writer's nightly deep task."""
    store = store or LearningStore()
    card = strategy_scorecard(journal_db, registry_csv)
    promo = evaluate_promotions(store, card)
    exits = exit_quality(store, managed_db)
    agents = agent_scorecard(store, journal_db=journal_db)
    lines = ["LEARNING REPORT — live outcomes vs certified edge",
             f"strategies scored: {len(card)}"]
    traded = {s: c for s, c in card.items() if c["n"]}
    if traded:
        lines.append("\nlive scorecard (n / win% / live exp vs backtest / mult / state):")
        for sid, c in sorted(traded.items(), key=lambda kv: -kv[1]["n"]):
            lines.append(
                f"  {sid:20s} n={c['n']:3d}  wr {c['win_rate']:.0%}  "
                f"exp {c['expectancy']:+.3f} vs {c['backtest']['test_exp']:+.3f}  "
                f"×{c['multiplier']:.2f}  {c['state']}")
    if promo:
        lines.append("\ndecisions this run:")
        for ch in promo:
            lines.append(f"  {ch['action'].upper():8s} {ch['strategy']}: {ch['reason']}")
    if exits:
        lines.append("\nexit tuning:")
        for e in exits:
            lines.append(f"  {e['strategy']}: atr_stop {e['atr_stop']:.2f}, "
                         f"R {e['r_multiple']:.2f}")
    if agents:
        lines.append("\nagent critique scorecard:")
        for a in agents:
            eu = f"{a['exp_unflagged']:+.3f}" if a['exp_unflagged'] is not None else "—"
            lines.append(f"  {a['agent']} [{a['flag']}] n={a['n_flagged']}  "
                         f"flagged {a['exp_flagged']:+.3f} vs {eu}  → {a['verdict']}")
    if not (promo or exits or agents or traded):
        lines.append("no live trades yet — sizing runs on the certified backtest "
                     "prior (multiplier 1.0 everywhere)")
    return "\n".join(lines)


# ------------------------------------------------------------------ self-test
def _selftest():
    import tempfile
    from .journal import Journal

    jpath = tempfile.mktemp(suffix=".db")
    lpath = tempfile.mktemp(suffix=".db")
    rpath = tempfile.mktemp(suffix=".csv")
    with open(rpath, "w") as f:                     # a synthetic certified prior
        f.write("id,family,train_n,train_exp,test_n,test_wr,test_exp,test_pf,dsr,status\n")
        f.write("drifty,Momentum,600,0.02,200,0.55,0.020,2.0,0.97,REAL\n")
        f.write("winner,Momentum,600,0.02,200,0.55,0.005,2.0,0.97,REAL\n")

    j = Journal(jpath)
    store = LearningStore(lpath)

    # 0 live trades -> multiplier 1.0 everywhere (empty-db byte-identical rule)
    card0 = strategy_scorecard(jpath, rpath)
    assert card0["drifty"]["multiplier"] == 1.0, card0["drifty"]
    assert card0["winner"]["multiplier"] == 1.0
    assert plan_inputs(store, jpath, rpath)["strategy_multiplier"] == {}, \
        "empty journal -> no non-trivial multipliers"

    # a DRIFTING strategy: 40 live trades well below its +2% backtest expectancy
    # (small deterministic spread so the SE is real, as it always is live)
    for i in range(40):
        j.log(setup_id="drifty", asset="AAA", side="LONG", regime_trend="AUTO",
              net_ret=-0.01 + (0.004 if i % 2 else -0.004),
              exit_reason="stop", loss_within_plan="True")
    cdrift = strategy_scorecard(jpath, rpath)["drifty"]
    assert cdrift["state"] == "DEMOTED", cdrift
    assert cdrift["multiplier"] <= 0.5, cdrift["multiplier"]
    changes = evaluate_promotions(store, strategy_scorecard(jpath, rpath))
    assert any(c["strategy"] == "drifty" and c["action"] == "demote"
               for c in changes), changes
    # idempotent: a second pass with the same (still-demoted) state logs nothing
    assert not any(c["strategy"] == "drifty" for c in
                   evaluate_promotions(store, strategy_scorecard(jpath, rpath)))
    assert "drifty" in plan_inputs(store, jpath, rpath)["demoted"]

    # 100 WINNERS well above a small backtest prior -> promoted, capped at 1.5
    for i in range(100):
        j.log(setup_id="winner", asset="BBB", side="LONG", regime_trend="AUTO",
              net_ret=0.05 + (0.01 if i % 2 else -0.01),
              exit_reason="target", loss_within_plan="True")
    cwin = strategy_scorecard(jpath, rpath)["winner"]
    assert cwin["state"] == "PROMOTED", cwin
    assert cwin["multiplier"] == MULT_HI, f"100 winners capped at 1.5: {cwin['multiplier']}"

    # ANTI-MARTINGALE: appending a loss streak can only LOWER the multiplier.
    before = strategy_scorecard(jpath, rpath)["winner"]["multiplier"]
    for _ in range(30):
        j.log(setup_id="winner", asset="BBB", side="LONG", regime_trend="AUTO",
              net_ret=-0.08, exit_reason="stop", loss_within_plan="True")
    after = strategy_scorecard(jpath, rpath)["winner"]["multiplier"]
    assert after <= before, f"multiplier rose after losses: {before} -> {after}"
    # a deeper loss run drags the proven edge below the prior → cut, never raise
    for _ in range(120):
        j.log(setup_id="winner", asset="BBB", side="LONG", regime_trend="AUTO",
              net_ret=-0.06, exit_reason="stop", loss_within_plan="True")
    deep = strategy_scorecard(jpath, rpath)["winner"]["multiplier"]
    assert deep <= 1.0, f"sustained losses must cut size below 1.0: {deep}"

    # confidence blend: pure prior with 0 live trades, live-dominated at high n
    assert abs(confidence(0.1, 0, 0.02) - 0.02) < 1e-9
    assert confidence(0.1, 300, 0.02) > 0.08, "high-n live dominates the prior"

    # every multiplier stays inside the hard clamp, always
    for c in strategy_scorecard(jpath, rpath).values():
        assert MULT_LO <= c["multiplier"] <= MULT_HI, c

    # exit tuning: >=20 closed managed rows with MFE/MAE tune the params
    apath = tempfile.mktemp(suffix=".db")
    adb = sqlite3.connect(apath)
    adb.execute("CREATE TABLE managed(id INTEGER PRIMARY KEY, status TEXT, "
                "strategy TEXT, mfe REAL, mae REAL)")
    for i in range(25):
        adb.execute("INSERT INTO managed(status,strategy,mfe,mae) VALUES "
                    "('closed','winner',?,?)", (2.4, 1.2))
    adb.commit(); adb.close()
    ex = exit_quality(store, apath)
    assert ex and ex[0]["strategy"] == "winner", ex
    assert R_MULT_LO <= ex[0]["r_multiple"] <= R_MULT_HI
    assert ATR_STOP_LO <= ex[0]["atr_stop"] <= ATR_STOP_HI

    txt = nightly_report(store, jpath, rpath, apath)
    assert "LEARNING REPORT" in txt and "winner" in txt

    for p in (jpath, lpath, rpath, apath,
              lpath + "-wal", lpath + "-shm"):
        try:
            os.remove(p)
        except OSError:
            pass
    print("learning self-test ✓  0-trade→1.0, drift→demote (idempotent), "
          "100 winners→1.5 cap, anti-martingale (losses never raise size), "
          "shrinkage blend, exit-tune ≥20 closed, nightly report")


if __name__ == "__main__":
    _selftest()
