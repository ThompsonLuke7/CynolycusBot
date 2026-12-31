"""The 30m scan's per-ticker features, computed in a worker process.

``compute_latest_full`` is pure Python/pandas and holds the GIL. Inside combined_server the
scan of ~900 names after each :00 and :30 took ~10 minutes (median) and starved the other bar
consumers: its window covered most of the delay in 719 of the intraday engine's 798 stale-bar
entry refusals between 2026-12-15 and 12-28.

The worker runs the same ``LiveSwingFeatureBuilder`` code on a copy of the parent's bars, so
the features are the same. Bars, REST sync and everything downstream stay in the parent.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING

import pandas as pd

from strategies.multi_ticker_swing.config.pipeline_config import CONTEXT_TICKERS

if TYPE_CHECKING:
    from strategies.multi_ticker_swing.live.feature_builder import LiveSwingFeatureBuilder

logger = logging.getLogger(__name__)

CHUNK = 100                 # tickers per task
CHUNK_TIMEOUT_S = 300.0     # ~0.3 s a name alone; far past this the worker is stuck

_BUILDER: "LiveSwingFeatureBuilder | None" = None   # the worker's own builder


def _exit_with_parent(parent_pid: int) -> None:
    """A killed parent leaves a pool worker blocked on its queue forever; leave with it."""
    while True:
        time.sleep(5.0)
        if os.getppid() != parent_pid:
            os._exit(0)


def _init_worker(parent_pid: int) -> None:
    global _BUILDER
    from strategies.multi_ticker_swing.live.feature_builder import LiveSwingFeatureBuilder

    threading.Thread(target=_exit_with_parent, args=(parent_pid,), daemon=True).start()
    os.nice(5)
    _BUILDER = LiveSwingFeatureBuilder()


def _compute_chunk(tickers: list[str], state: dict) -> tuple[dict[str, pd.Series | None], dict]:
    _BUILDER.load_scan_state(state)
    rows = {t: _BUILDER.compute_latest_full(t) for t in tickers}
    return rows, {t: _BUILDER._daily_hist[t] for t in tickers if t in _BUILDER._daily_hist}


class ScanFeatureWorker:
    """One lazily started worker process; any failure falls back to the calling process."""

    def __init__(self, builder: "LiveSwingFeatureBuilder") -> None:
        self._builder = builder
        self._pool: ProcessPoolExecutor | None = None

    def compute(self, tickers: list[str]) -> dict[str, pd.Series | None]:
        out: dict[str, pd.Series | None] = {}
        for i in range(0, len(tickers), CHUNK):
            chunk = tickers[i:i + CHUNK]
            try:
                if self._pool is None:
                    self._pool = ProcessPoolExecutor(
                        max_workers=1, mp_context=mp.get_context("spawn"),
                        initializer=_init_worker, initargs=(os.getpid(),))
                state = self._builder.scan_state([*chunk, "SPY", *CONTEXT_TICKERS])
                rows, daily_hist = self._pool.submit(_compute_chunk, chunk, state).result(CHUNK_TIMEOUT_S)
            except Exception as exc:  # noqa: BLE001 - a slow scan beats no scan
                logger.warning("30m scan worker failed (%s: %s); computing %d names in-process",
                               type(exc).__name__, exc, len(tickers) - i)
                self.close()
                out.update({t: self._builder.compute_latest_full(t) for t in tickers[i:]})
                return out
            self._builder.store_daily_history(daily_hist)
            out.update(rows)
        return out

    def close(self) -> None:
        pool, self._pool = self._pool, None
        if pool is None:
            return
        processes = list((getattr(pool, "_processes", None) or {}).values())
        pool.shutdown(wait=False, cancel_futures=True)
        for proc in processes:
            proc.terminate()
