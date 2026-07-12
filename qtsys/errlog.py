"""errlog.py — make swallowed errors VISIBLE without spamming the log.

The hot loops (tick, WebSocket, autotrader, alerts) must never crash on a
single bad quote or a transient venue hiccup, so they catch broadly. But a
bare `except Exception: pass` also hides a real, persistent failure forever.
This is the middle ground: count every failure by a stable key, log the FIRST
occurrence and then only every Nth, and expose the running tally on
`/api/health` + `/api/errors` so a stuck path is obvious at a glance.

Process-local, in-memory, thread-safe, dependency-free. Deterministic tally —
no LLM, no I/O.

Run:  python -m qtsys.errlog        (self-test: count/throttle/stats)
"""
from __future__ import annotations

import threading
import time

_lock = threading.Lock()
_counts: dict[str, int] = {}
_first: dict[str, float] = {}
_last: dict[str, tuple[float, str]] = {}


def report(key: str, exc: BaseException | str, log=None, every: int = 20) -> int:
    """Record one failure under `key`. Logs the first hit and every `every`-th
    after that (via the optional `log(source, msg, level)` callable). Returns
    the running count for this key."""
    msg = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
    now = time.time()
    with _lock:
        c = _counts.get(key, 0) + 1
        _counts[key] = c
        if c == 1:
            _first[key] = now
        _last[key] = (now, msg)
    if log and (c == 1 or c % max(every, 1) == 0):
        try:
            log("errlog", f"{key}: {msg}" + (f"  (×{c})" if c > 1 else ""), "error")
        except Exception:
            pass
    return c


def stats() -> dict:
    """{key: {count, first_ts, last_ts, last_msg}} — a snapshot for the health
    endpoint. Cheap; safe to call per request."""
    with _lock:
        return {k: {"count": _counts[k], "first_ts": _first.get(k),
                    "last_ts": _last.get(k, (None, None))[0],
                    "last_msg": _last.get(k, (None, None))[1]}
                for k in _counts}


def total() -> int:
    with _lock:
        return sum(_counts.values())


def reset() -> None:
    """Clear all counters (tests / operator)."""
    with _lock:
        _counts.clear(); _first.clear(); _last.clear()


def _selftest():
    reset()
    assert stats() == {} and total() == 0
    assert report("quote:AAPL", ValueError("nan")) == 1
    for _ in range(4):
        report("quote:AAPL", ValueError("nan"))
    s = stats()
    assert s["quote:AAPL"]["count"] == 5, s
    assert "ValueError: nan" in s["quote:AAPL"]["last_msg"]
    assert s["quote:AAPL"]["first_ts"] <= s["quote:AAPL"]["last_ts"]
    # string errors and throttled logging
    logged = []
    report("tick", "boom", log=lambda *a: logged.append(a), every=3)   # count 1 -> logs
    report("tick", "boom", log=lambda *a: logged.append(a), every=3)   # 2 -> no
    report("tick", "boom", log=lambda *a: logged.append(a), every=3)   # 3 -> logs
    assert len(logged) == 2, logged
    assert total() == 8, total()
    reset()
    assert total() == 0
    print("errlog self-test ✓  count, first/last, throttled logging (1st + every "
          "Nth), string + exception inputs, stats snapshot, reset")


if __name__ == "__main__":
    _selftest()
