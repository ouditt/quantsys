# QTSYS Upgrade — Self-Executing Build Plan (for Opus 4.8)

To execute: open a fresh Claude Code session in this repo and say
**"Execute BUILD-PLAN.md phase by phase, following its builder→verifier protocol."**

## Mission

You are Opus 4.8 executing a 4-phase upgrade of QTSYS, a live-only Alpaca-paper trading engine at
`/home/mt-consult/trading/QuantSYS/qtsys-tradable-engine` (FastAPI, package `qtsys/`, single-file UI
`qtsys/terminal.html` ~4,300 lines, SQLite persistence, local-first LLM via `qtsys/llm.py`).

Goals, in priority order:
1. **Learning loops** — the system improves from its own live trade outcomes (deterministic statistics, NOT LLM training).
2. **Adaptive risk governor** — risk scales UP when live edge is proven, cuts on drawdown/vol ("high calculated risk"), always inside existing hard caps.
3. **Server performance & reliability** — parallel quotes, timeouts, error visibility, SQLite hygiene.
4. **UI** — a PERF view surfacing all of the above + render-path efficiency fixes.

## Build protocol — builder/verifier loop (MANDATORY)

For **each phase**, run this loop:

1. **BUILD**: implement the phase spec below. Run the phase's self-tests yourself.
2. **VERIFY**: spawn a **subagent (general-purpose)** as an independent Verifier. Its prompt must include:
   - the phase's Acceptance Criteria (copy them in verbatim),
   - the Invariants section (copy verbatim),
   - instruction to run: `python tests/run_all.py`, the phase self-test module(s), and the invariant greps,
   - instruction to read the actual diff (`git diff` + `git diff --stat`) and check it against the spec,
   - instruction to return a verdict as its FINAL line: `VERDICT: APPROVE` or `VERDICT: REJECT` followed by a numbered correction list (file:line, what is wrong, what the spec requires).
3. **CORRECT**: on REJECT, fix every numbered item, then re-run the Verifier (continue the same agent via SendMessage so it keeps context). Maximum **3 rounds** per phase; if still rejected, STOP and report to the operator with the open items — do not force-approve.
4. **COMMIT**: only after APPROVE. One commit per phase, message `feat: <phase title> [phase N/4 — verified]`. Do not push unless the operator asks.
5. **INTEGRATION GATE** (after Phase 4): spawn a final Verifier that boots the server and smoke-tests end-to-end (checklist in "Final integration gate" below). Same APPROVE/REJECT loop.

Rules for the loop:
- The Verifier must be given **no memory of building** — it judges only spec vs code vs test output.
- Builder never edits the Acceptance Criteria to match the code; on genuine spec-vs-reality conflict, the code's reality wins, and you must note the deviation in the commit message and in a `DEVIATIONS` section appended to BUILD-PLAN.md.
- Every phase independently shippable: after any single phase commit the app must boot and all prior behavior must be intact.

## Invariants — bright lines (copy into every Verifier prompt)

These must remain EXACTLY as-is. The Verifier greps/reads to confirm none is weakened:
1. Paper-default: live trading requires BOTH `QTSYS_AUTOTRADE_LIVE=1` AND ≥60 distinct paper days (`autotrader.py live_ok()`).
2. Gateway pretrade checks unchanged: price band ±10%, per-order/position notional caps, 2.0x gross leverage (`brokers.py ExecutionGateway.pretrade_check`).
3. Daily-loss halts unchanged: server-level `QTSYS_DAY_LOSS_LIMIT` (-5%) with self-anchored `day_baseline.json` (NEVER re-anchor to Alpaca `last_equity` — that was a bug), autotrader -4% realized breaker.
4. DSR gate: unverified ideas (DSR < threshold) are never machine-traded; they route to INBOX.
5. Order caps: 20/day, 8 concurrent, per-symbol % caps (`effective_symbol_pct`).
6. Anti-martingale: no code path may increase size after losses. New multipliers are clamped to **[0.25, 1.5]** at BOTH producer and consumer.
7. Options auto-trading stays behind `options_on` (default OFF) and the `AUTO_STRUCTURES` whitelist.
8. `terminal.html` stays a single file, no framework.
9. LLM usage stays local-first (`llm.py` chain) and out of any sizing/gating decision — learning/risk math is deterministic.
10. New runtime state files (`learning.db`, `riskgov.db`) are gitignored like the existing `*.db`.

Invariant greps the Verifier runs (expect NO hits showing weakening):
```
git diff | grep -E "QTSYS_AUTOTRADE_LIVE|paper_days|price_band|max_gross_leverage|DAY_LOSS_LIMIT|last_equity"
git diff -- qtsys/brokers.py | grep -E "^\-.*pretrade"     # nothing removed from pretrade_check
```

## Verified codebase facts (do not re-litigate; verified 2026-07-12)

- `tradeplan._size_idea` (tradeplan.py:33-56) does **not** call `sizing.size_order`; it has inline math. Integrate by modulating `risk_pct`, not by swapping the sizing function.
- The UI already delta-renders hot quote cells via `lightRepaint()` (terminal.html:~3943). The real waste: `liveRefresh()` re-fetches quotes/account/positions/orders/agents every 2s even while the 1s WebSocket is alive; `tapeFill()` rebuilds the tape innerHTML every WS message; tabs/rail rebuilt every `render()`.
- `managed.entry` stores the PLANNED price, not the actual fill (autotrader.py:368-376) — slippage needs fill capture.
- Autotrader journal rows always have `regime_trend="AUTO"` — group learning stats by `setup_id` alone.
- Drawdown shown in UI is client-side fiction (`S.peak` from page load; `AlpacaBroker.get_account()` hardcodes `"drawdown": 0.0`).
- `_realized_today()` filters `plan_date=today` (autotrader.py:201-205) so positions opened yesterday, closed today, book against yesterday — fix in Phase 2.
- Tick loop (server.py:318-383) fetches ~11 symbols sequentially every 3s; Alpaca latest-trade requests accept symbol LISTS (2 batched calls suffice).
- Correlation clusters enforced only within a single plan draft (tradeplan.py:227-233), not against already-open positions.
- `intel.fundamentals` already has a 6h TTL cache; `/api/screen` cost is fan-out + first fetch — fix is a served snapshot, not per-symbol caching.
- Existing self-test pattern: `python -m qtsys.<module>` (see `volsurface.py`); suite: `python tests/run_all.py` (has a `SELFTEST_MODULES` list).
- Test/ops pattern: extract inline `<script>` → `node --check`; restart via `./start.sh` (sources `.env`; port `QTSYS_PORT`, default 8001 — **port 8001 is often occupied by an unrelated Django app; use `QTSYS_PORT=8011`**); UI checks via headless-Chrome CDP (launch chrome with `--user-data-dir` as a background task; open tabs via `PUT /json/new?<url>`; close tabs between runs).

---

## Phase 1 — Learning core (`qtsys/learning.py`)

Deterministic per-strategy and per-agent scorecards from live outcomes; bounded feedback into sizing and gating.

### New file `qtsys/learning.py` with SQLite `learning.db`
```sql
CREATE TABLE IF NOT EXISTS decisions(   -- auditable promote/demote/exit-tune history
  ts REAL, strategy TEXT, action TEXT,  -- 'demote'|'restore'|'promote'|'exit_tune'
  reason TEXT, detail TEXT);            -- detail = JSON stats snapshot
CREATE TABLE IF NOT EXISTS exit_params(
  strategy TEXT PRIMARY KEY, atr_stop REAL, r_multiple REAL, updated_ts REAL, reason TEXT);
CREATE TABLE IF NOT EXISTS agent_scores(
  ts REAL, agent TEXT, flag TEXT, n_flagged INTEGER,
  exp_flagged REAL, exp_unflagged REAL, verdict TEXT);
```
Connections: `check_same_thread=False`, `PRAGMA busy_timeout=5000`, `PRAGMA journal_mode=WAL`. `db_path` param everywhere for tests.

Key functions:
- `strategy_scorecard(...) -> dict[str, dict]` — per `setup_id` from `journal.db` (numeric `net_ret` rows) joined with `registry_summary.csv` backtest stats: `{n, win_rate, expectancy, expectancy_se, profit_factor, avg_slippage_bps, backtest:{dsr,test_exp,test_n}, confidence, multiplier, state}`.
- `confidence(live_exp, live_n, prior_exp, prior_weight=30)` — shrinkage `(live_n*live + k*prior)/(live_n+k)`, k=30: <30 live trades ⇒ backtest prior dominates.
- `size_multiplier(card) -> float` — clamp **[0.25, 1.5]**.
- `evaluate_promotions(store, scorecard)` — DRIFT rule: `n≥30 AND live_exp < backtest_exp − 1·SE` → `demote` (idea half-sized + INBOX-routed as unverified). Recovery within 1 SE → `restore`. `n≥30 AND live_exp > backtest_exp + 1·SE` → `promote` (multiplier up to 1.5). Every change appended to `decisions`.
- `exit_quality(...)` — per-strategy MFE/MAE distributions (from new managed columns); suggested `atr_stop ∈ [1.0, 2.5]`, `r_multiple ∈ [1.5, 3.0]`; applied only when `n≥20` closed trades; each change logged as `exit_tune`.
- `agent_scorecard(...)` — join plan docs (`tradeplan.db` doc JSON: ideas carry earnings/liquidity/half-size flags + critiques) to journal outcomes by (symbol, plan date): expectancy of flagged vs unflagged trades per flag type — was the critique predictive?
- `nightly_report() -> str`; `plan_inputs() -> {"strategy_multiplier": {...}, "demoted": {...}, "exit_params": {...}}`; `_selftest()` with temp DBs + synthetic trades.

### Schema migrations
- `autotrader.py` migration list (~lines 64-68): add `managed` columns `mfe REAL, mae REAL, entry_fill REAL, slippage_bps REAL`.
- `journal.py Journal.__init__`: same try/except ALTER pattern to add `mfe`, `mae` columns.

### Capture (autotrader.py)
- `_monitor_locked` (already quotes each open position every 30s): direction-aware `mfe`/`mae` update (one UPDATE per changed row); first pass with `entry_fill IS NULL` → resolve actual fill via `order_id` (broker orders/fills, best-effort) → compute `slippage_bps` vs planned entry.
- `_journal`: pass `slippage_bps_vs_plan` + mfe/mae.

### Integration
- `tradeplan.draft`: `rp = risk_pct * clamp(data["strategy_multiplier"].get(sid, 1.0), 0.25, 1.5)` (re-clamped at consumer); exit-param overrides clamped to bounds; `_validation_review` treats `sid in data["demoted"]` exactly like unverified (half-size + `idea["verified"]=False`, `idea["demoted"]=True` → existing DSR gate INBOX-routes it).
- `server.py _assemble_plan_data`: merge `learning.plan_inputs()` (try/except + errlog once Phase 3 lands; plain try/except until then).
- `agents.py`: nightly Report Writer deep task (`self._due("learning_report", 24)`) → run `evaluate_promotions`, `exit_quality`, `agent_scorecard`, `_save_report("learning_report", txt)`.
- New endpoint `GET /api/learning` → `{scorecard, decisions[:50], exit_params, agent_scores}` via `asyncio.to_thread`.

### Acceptance criteria (Phase 1)
1. `python -m qtsys.learning` passes: synthetic drifting strategy → `demote` decision; 0 live trades → multiplier 1.0; 100 winners → capped 1.5; multiplier NEVER rises after a loss streak.
2. `qtsys.learning` added to `tests/run_all.py` SELFTEST_MODULES; full suite green.
3. `python -m qtsys.autotrader` extended: enter→monitor with moving price asserts mfe/mae recorded; still green.
4. With an empty `learning.db`, plan sizing is byte-identical to before (multiplier defaults 1.0).
5. `/api/learning` returns valid JSON on a booted server.
6. All Invariants hold; `learning.db` gitignored.

## Phase 2 — Adaptive risk governor (`qtsys/riskgov.py`)

### New file with SQLite `riskgov.db`
```sql
CREATE TABLE IF NOT EXISTS equity_curve(ts REAL PRIMARY KEY, equity REAL);
CREATE TABLE IF NOT EXISTS gov_log(ts REAL, multiplier REAL, components TEXT, reasons TEXT);
CREATE TABLE IF NOT EXISTS kv(k TEXT PRIMARY KEY, v TEXT);
```
`class RiskGovernor(db_path=None, journal_db=None, log=None, notify=None)`:
- `record_equity(equity, min_interval_s=60)` — throttled append, prune to ~90 days.
- `snapshot()` — `{equity, peak (all-time from curve), drawdown, week_change, daily_sharpe_30d, trade_expectancy_30, streak_mult, vol_regime}`.
- `multiplier()` — `clamp(dd_throttle × streak × vol_scalar × edge_bonus, 0.25, 1.5)`:
  - `dd_throttle` = `sizing.throttle_mult(drawdown)` (existing table, now fed REAL drawdown),
  - `streak` = `sizing.streak_mult(last 10 journal results)`,
  - `vol_scalar` = 1.0 normal; 0.75 if VIX > 25 or realized book vol > 1.5× its 60d median; 0.6 if VIX > 32,
  - `edge_bonus` = 1.0 unless ≥30 live trades AND expectancy ≥ backtest AND dd_throttle==1.0 AND streak==1.0 → up to 1.5 scaled by expectancy z-score. **The bonus can never fire during a drawdown/streak — assert this in the self-test.**
  - Logs to `gov_log` + daemon log + notify only when value changes by >0.05.
- `enforce(gw)` — weekly loss ≤ −6% → kv weekly gate until next ISO week (blocks autotrader entries, floors multiplier); drawdown ≤ −12% from persistent peak → `gw.halt(..., kind="max_drawdown")` + urgent notify (operator resume required via existing `/api/resume`).
- `_selftest()`.

### Wiring
- `server.py boot()`: `state["riskgov"] = RiskGovernor(...)`; pass into `AutoTrader(..., riskgov=...)` (new optional ctor param).
- `_tick_loop`: `record_equity(...)` + `enforce(gw)` each pass (self-throttled), try/except-guarded.
- `autotrader._blocked()`: `if self.riskgov and self.riskgov.entry_blocked(): return reason`.
- **Correlation-cluster gate at entry** (`_execute_plan_locked`): count open managed + venue book symbols per cluster (clusters serialized into `plan["clusters"]` from draft data); skip idea if cluster already holds ≥2.
- Fix `_realized_today`: filter `date(closed_ts,'unixepoch','localtime')=today` instead of `plan_date=today`.
- `_assemble_plan_data`: `data["risk_multiplier"] = riskgov.multiplier()["value"]`; `tradeplan.draft` applies it to `risk_pct` BEFORE the small-account floor (floor still lifts; 8% hard cap intact).
- `/api/account`: overlay real `drawdown` from `snapshot()` (replaces hardcoded 0.0).
- New endpoint `GET /api/riskgov` → `{curve (downsampled), snapshot, multiplier, gov_log tail, enforcement flags}`.

### Acceptance criteria (Phase 2)
1. `python -m qtsys.riskgov` passes: synthetic 13% drawdown → fake gateway halted; weekly −6% sets gate; multiplier bounded [0.25,1.5]; edge bonus requires ALL preconditions (anti-martingale assertion).
2. `python -m qtsys.tradeplan` extended: `risk_multiplier=0.5` halves `risk_amt`; `1.5` still bounded by caps; suite green.
3. `python -m qtsys.autotrader` extended: cluster gate skips a 3rd correlated entry.
4. Booted server: `/api/riskgov` shows curve rows accumulating (≥2 points after 2+ min); `/api/account` drawdown ≠ hardcoded 0.0 path.
5. Multiplier defaults to 1.0 with an empty curve (no behavior change on fresh install).
6. All Invariants hold; `riskgov.db` gitignored.

## Phase 3 — Server performance & reliability

- New `qtsys/errlog.py`: `report(key, exc, log=None, every=20)` (count; log first + every Nth to agent log), `stats()`. Expose in `/api/health` (`"errors": errlog.stats()`) and `GET /api/errors`. Replace silent `except Exception: pass` in HOT paths (`_tick_loop`, `ws_stream`, `_autotrader_loop`, `_alerts_loop`, `_live_weights`, Alpaca fills fetchers, `intel` fetch failures) with `errlog.report`; cold paths keep guards but report.
- Batched quotes: `AlpacaBroker.get_quotes(symbols) -> dict` using symbol-list latest-trade requests (1 equity call + 1 crypto call); `_tick_loop` uses it under `asyncio.wait_for(..., 2.5)`, falls back to per-symbol `asyncio.gather` for brokers without `get_quotes`; keep the `dead`-symbol fallback. Add quote `ts` + `stale` flag (>15s) to `_quote_row`.
- `/api/screen`: serve from `state["screen_cache"]` (rows + asof), refreshed by a background task every 15 min (+on-demand if empty); endpoint returns instantly with `stale` flag. `/api/data`, `/api/options/{sym}`, `/api/industry`, `/api/calendar`: `asyncio.wait_for(..., 20s)` + last-good cache + `{"error":"timeout","stale":true}` degradation.
- SQLite hygiene: `busy_timeout=5000` + WAL on `Journal`, `AgentDaemon`, `ProposalStore` (autotrader/planstore already have busy_timeout — add WAL).

### Acceptance criteria (Phase 3)
1. Suite green. Server boots via `QTSYS_PORT=8011 ./start.sh`.
2. `curl` timing: `/api/screen` < 100ms once cache warm (measure with `curl -w '%{time_total}'`).
3. `/api/health` includes an `errors` counter object; forcing a failure (e.g. bogus symbol quote) increments it instead of vanishing.
4. Tick-loop venue calls per cycle reduced to ≤2 batched calls for Alpaca (verify by log or code walk).
5. WS still streams (client receives quotes+account; check with a CDP session or `websocat`).
6. No behavioral change to trading logic; all Invariants hold.

## Phase 4 — UI: PERF view + render-path fixes (terminal.html only)

- `TABS` (~line 2167): add `["perf","PERF"]` after RISK; `VIEWS` (~3756): `perf: vPerf`.
- `vPerf()` panels (reuse existing `panel/ph/pb/stat` + canvas helpers):
  1. **Equity curve** — new `drawEquityCurve(canvas, points)`: line + peak line + drawdown shading (from `/api/riskgov`).
  2. **Risk governor** — multiplier + component bars (dd/streak/vol/edge) + reasons + enforcement chips + rolling Sharpe/drawdown stat cards.
  3. **Strategy scorecard table** — live n/wr/exp/PF/slippage vs backtest DSR/test_exp, confidence, multiplier, state pill (PROMOTED/NORMAL/DEMOTED) + reason (from `/api/learning`).
  4. **Agent scorecard** — flag, n, expectancy flagged vs unflagged, verdict.
  5. **Decision log** — last 20 promote/demote/exit-tune rows.
  - Poll `/api/learning` + `/api/riskgov` on view entry + 30s interval gated on `S.page==="perf"`.
- RISK view: governor chip row (multiplier + why → links to PERF); drawdown card uses server value.
- Render-path fixes: `liveRefresh()` skips `/api/quotes` + `/api/account` while WS alive; split rest into 5s tier (positions/orders) and 20s tier (agents/log/fills) using the existing `S._xxTs` timestamp pattern. `tapeFill()` builds spans once, then updates `textContent`/`className` deltas; rebuild only when symbol set changes. `render()` caches `tabsHtml` (skip `#tabs`/`#rail` innerHTML when unchanged). Positions-table delta branch in `lightRepaint` (update cells by `data-sym`). Markets table dims per-symbol `stale` rows.

### Acceptance criteria (Phase 4)
1. Extracted inline script passes `node --check`; suite green.
2. Headless-Chrome CDP: load the app, navigate to PERF, screenshot shows the 5 panels, zero console errors.
3. With WS connected, network log shows NO `/api/quotes` or `/api/account` polling (only tiered fetches).
4. Tape and markets rows update without full innerHTML rebuild (mutation count or code walk).
5. All other tabs still render (click through MKT/PLAN/PORT/RISK/AGENTS at minimum).
6. Single-file terminal.html preserved; all Invariants hold.

## Final integration gate (after Phase 4 APPROVE)

Spawn a final Verifier that:
1. `pkill -9 -f "uvicorn qtsys.server"` then `QTSYS_PORT=8011 ./start.sh` (background); wait for 200.
2. Curls: `/api/health` (errors object), `/api/learning`, `/api/riskgov`, `/api/screen` (<100ms warm), `/api/posture`, `/api/plan` — all valid JSON.
3. CDP: PERF view screenshot + console-error check + WS-alive polling check.
4. `python tests/run_all.py` full green.
5. Confirms git log has exactly 4 phase commits + reads `git diff origin/main..HEAD --stat` against the spec's file list.
6. `VERDICT: APPROVE` → report to operator with a summary + screenshot. REJECT → correction loop as usual.

## Operator notes
- Port 8001 is usually occupied by an unrelated Django app — always use `QTSYS_PORT=8011` for testing.
- `./start.sh` sources `.env` (broker keys). Long-lived uvicorn can fail to launch in a crowded sandboxed session — that's environmental; verify imports/tests before blaming code.
- Do not push to origin unless the operator asks. Commit messages end with `Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>`.
