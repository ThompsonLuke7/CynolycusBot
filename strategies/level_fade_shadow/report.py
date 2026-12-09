"""Plain-language report for one rule version: development and forward phases kept apart.

Verdicts follow the user's wording rule: "Works", "Doesn't work", or "Can't tell yet: needs about N
more trades", where N is sized for a 15%-of-premium per-trade difference (10 percentage points for
hit rates) at 80% power and the spread observed so far.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from strategies.level_fade_shadow import ledger
from strategies.level_fade_shadow.config import RuleConfig
from strategies.level_fade_shadow.data import OUT_ROOT
from strategies.level_fade_shadow.engine import EXIT_STYLES
from strategies.level_fade_shadow.pricing import ARMS

Z = 1.96 + 0.84            # two-sided 5%, 80% power
RET_EFFECT, HIT_EFFECT, MIN_N, MIN_SESSIONS = 0.15, 0.10, 20, 10


def flatten(records: list[dict]) -> pd.DataFrame:
    rows = []
    for rec in records:
        for t in rec.get("trades", []):
            for style in EXIT_STYLES:
                ex = t["exits"].get(style, {})
                base = {"session": t["session"], "entry": t["entry_bar"][11:16], "side": t["side"], "style": style,
                        "reason": ex.get("reason"), "rw_p": t["rw_hit_prob"][style],
                        "level_src": "+".join(t["level_sources"]), "atr": t["atr"]}
                rows.append({**base, "arm": "qqq_points",
                             "ret": None, "pnl_usd": None,
                             "pts": (t["entry_qqq"] - ex["qqq_close"]) * (1 if t["side"] == "short" else -1) if ex else None})
                for arm in ARMS:
                    a = (t.get("arms") or {}).get(arm)
                    e = (a or {}).get("exits", {}).get(style, {}) if a and a.get("status") == "ok" else {}
                    rows.append({**base, "arm": arm, "ret": e.get("ret"), "pnl_usd": e.get("pnl_usd"),
                                 "minutes": e.get("minutes"), "priced": e.get("status") == "ok"})
    return pd.DataFrame(rows)


def _needed(sd: float, effect: float, n: int) -> int:
    if not np.isfinite(sd) or sd <= 0:
        return MIN_N
    return max(1, math.ceil((Z * sd / effect) ** 2) - n)


def clustered_se(x: pd.Series, sessions: pd.Series) -> float:
    """Standard error of the mean with trades clustered by session (same-day trades move together)."""
    r = x - x.mean()
    sums = r.groupby(sessions.loc[x.index]).sum()
    n, g = len(x), len(sums)
    if g < 2:
        return float("nan")
    return float(math.sqrt((sums ** 2).sum() * g / (g - 1)) / n)


def verdict(x: pd.Series, sessions: pd.Series, effect: float, unit: str = "%") -> str:
    """Works / Doesn't work / Too small to matter / Can't tell yet, in plain words."""
    x = x.dropna()
    n, g = len(x), sessions.loc[x.index].nunique() if len(x) else 0
    if n == 0:
        return "no trades yet"
    m = float(x.mean())
    fmt = (lambda v: f"{v * 100:+.1f}%") if unit == "%" else (lambda v: f"{v * 100:+.1f} pp")
    sd = float(x.std(ddof=1)) if n > 1 else float("nan")
    se = clustered_se(x, sessions)
    if n < MIN_N or g < MIN_SESSIONS or not np.isfinite(se) or se <= 0:
        return f"Can't tell yet: {fmt(m)} over {n} trades on {g} days; needs at least {MIN_N} trades on {MIN_SESSIONS} days"
    lo, hi = m - 1.96 * se, m + 1.96 * se
    rng = f"range {fmt(lo)} to {fmt(hi)}"
    if lo > 0:
        return f"Works so far: {fmt(m)} per trade ({rng}, {n} trades, {g} days)"
    if hi < 0:
        return f"Doesn't work: {fmt(m)} per trade ({rng}, {n} trades, {g} days)"
    if hi < effect:
        return f"Too small to matter: {fmt(m)} per trade ({rng}); rules out {fmt(effect)} or more"
    design = (se / (sd / math.sqrt(n))) ** 2 if sd > 0 else 1.0       # clustering inflation
    return f"Can't tell yet: {fmt(m)} per trade ({rng}); needs about {math.ceil(_needed(sd, effect, n) * design)} more trades"


def phase_section(df: pd.DataFrame, records: list[dict], title: str) -> list[str]:
    ok = [r for r in records if r.get("status") == "ok"]
    out = [f"## {title}", "",
           f"Sessions logged: {len(records)} ({len(ok)} with levels, "
           f"{sum(r.get('status') == 'no_levels' for r in records)} without dealer ladders). "
           f"Trades: {sum(len(r.get('trades', [])) for r in records)}.", ""]
    if df.empty:
        return out + ["No trades yet.", ""]
    out += ["| Arm | Exit | Priced | Win % | Mean return | Median | Total $ (1 lot) | Avg minutes | Verdict |",
            "|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for style in EXIT_STYLES:
            g = df[(df.arm == arm) & (df["style"] == style)]
            p = g[g.priced == True]  # noqa: E712
            if g.empty:
                continue
            r = p["ret"]
            out.append(f"| {arm} | {style} | {len(p)}/{len(g)} | {(r > 0).mean() * 100 if len(r) else float('nan'):.0f} | "
                       f"{r.mean() * 100 if len(r) else float('nan'):+.1f}% | {r.median() * 100 if len(r) else float('nan'):+.1f}% | "
                       f"{p['pnl_usd'].sum():+,.0f} | {p['minutes'].mean() if len(p) else float('nan'):.0f} | {verdict(r, p['session'], RET_EFFECT)} |")
    out += ["", "**Do the levels behave better than chance?** Exit level reached before the stop, vs a driftless "
            "random walk with the same distances (gambler's ruin):", "",
            "| Exit | Trades | Reached | Random-walk baseline | Excess | Verdict |", "|---|---|---|---|---|---|"]
    q = df[df.arm == "qqq_points"]
    for style in EXIT_STYLES:
        g = q[(q["style"] == style) & q.reason.isin([style, "stop"])]
        if g.empty:
            continue
        hit = (g.reason == style).astype(float)
        excess = hit - g.rw_p
        out.append(f"| {style} | {len(g)} | {hit.mean() * 100:.0f}% | {g.rw_p.mean() * 100:.0f}% | "
                   f"{excess.mean() * 100:+.1f} pp | {verdict(excess, g['session'], HIT_EFFECT, unit='pp')} |")
    timed = q[(q["style"] == "target") & ~q.reason.isin(list(EXIT_STYLES) + ["stop"])]
    out += ["", f"Trades whose target exit came from the clock (time/data end), left out above: {len(timed)}.", "",
            "**Hold to the target or take the quick exit?** Paired on the same entries (target minus scalp return):", "",
            "| Arm | Pairs | Mean difference | Verdict |", "|---|---|---|---|"]
    for arm in ARMS:
        g = df[(df.arm == arm) & (df.priced == True)]  # noqa: E712
        w = g.pivot_table(index=["session", "entry"], columns="style", values="ret")
        if not set(EXIT_STYLES) <= set(w.columns):
            continue
        d = (w["target"] - w["scalp"]).dropna().reset_index()
        diff = d[0] if 0 in d.columns else d.iloc[:, -1]
        out.append(f"| {arm} | {len(d)} | {diff.mean() * 100:+.1f}% | {verdict(diff, d['session'], RET_EFFECT)} |")
    return out + breakdown(df) + [""]


def _kind(src: str) -> str:
    parts = src.split("+")
    if any(p in ("call_wall", "put_wall") for p in parts):
        return "wall"
    return "magnet" if "magnet" in parts else "session level"


def breakdown(df: pd.DataFrame) -> list[str]:
    """Descriptive splits for designing the next version (instrument-free QQQ points at the target exit)."""
    q = df[(df.arm == "qqq_points") & (df["style"] == "target")].copy()
    if q.empty:
        return []
    o = df[(df.arm == "qqq_0dte") & (df["style"] == "target")][["session", "entry", "ret"]]
    q = q.merge(o, on=["session", "entry"], how="left", suffixes=("", "_0dte"))
    q["hit"] = (q.reason == "target").astype(float)
    q["pts_atr"] = q["pts"] / q["atr"]
    hour = q["entry"].str[:2].astype(int)
    q["when"] = np.where(hour < 11, "before 11:00", np.where(hour < 13, "11:00-13:00", "13:00-15:00"))
    q["kind"] = q["level_src"].map(_kind)
    out = ["", "**Where it comes from** (target exit; descriptive splits for designing the next version, "
           "not evidence on their own):", "",
           "| Split | Group | Trades | Days | Target reached | Random-walk baseline | Mean QQQ pts | Mean pts / ATR | Mean qqq_0dte return |",
           "|---|---|---|---|---|---|---|---|---|"]
    for split in ("kind", "side", "when"):
        for grp, g in q.groupby(split):
            out.append(f"| {split} | {grp} | {len(g)} | {g['session'].nunique()} | {g['hit'].mean() * 100:.0f}% | "
                       f"{g['rw_p'].mean() * 100:.0f}% | {g['pts'].mean():+.2f} | {g['pts_atr'].mean() * 100:+.1f}% | "
                       f"{g['ret_0dte'].mean() * 100:+.1f}% |")
    return out


def write_report(cfg: RuleConfig, root: Path = OUT_ROOT) -> Path:
    lines = [f"# Level-fade shadow trader: {cfg.version}", "",
             f"Research only: no orders. Rule frozen {cfg.frozen_on}; forward evidence starts {cfg.forward_from}. "
             "Option results use trade prints with half-spread and fee costs (see strategies/level_fade_shadow/README.md).", ""]
    for phase_name, title in (("forward", "Forward sessions (evidence)"),
                              ("dev", "Development sessions (the rule was designed on these days, including 12/4: not evidence)")):
        recs = ledger.load(cfg, phase_name, root)
        lines += phase_section(flatten(recs), recs, title)
    path = root / "reports" / f"{cfg.version.replace('@', '_v')}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path
