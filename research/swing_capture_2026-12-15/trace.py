"""Read-only case audit. See README for timestamp and evidence limits. Run from repo root."""
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from signals.group_state.state import session_index
from validation import setups

ET = "America/New_York"
NAMES = "MU AMD APP AAPL LLY GE WMT".split()
MODULES = ["multi_ticker_swing_htf", "momentum_expansion", "meta_ranker", "dealer_ranker"]
CASES = [
    ("MU", "11-25", "12-03", "SMH"), ("AMD", "09-03", "10-06", "SMH"),
    ("AMD", "11-05", "11-12", "SMH"), ("AMD", "11-25", "12-03", "SMH"),
    ("APP", "10-30", "12-11", "IGV"), ("AAPL", "06-25", "07-28", "QQQ"),
    ("LLY", "10-02", "11-13", "XLV"), ("GE", "10-23", "11-11", "XLI"),
    ("WMT", "10-05", "11-27", "XLP"),
]
END = "2026-12-14"
ROOT = Path("Data/research")


def prices():
    symbols = sorted(set(NAMES + ["SPY", "QQQ", "SMH", "IGV", "XLV", "XLI", "XLP"]))
    path = ROOT / "bars_1m_ext_sip_adj/daily_raw"
    info = json.loads((path / "_manifest.json").read_text())
    assert info["feed"] == "sip" and info["adjustment"] == "raw"
    data = pd.read_parquet(path, filters=[("symbol", "in", symbols),
                           ("timestamp", ">=", pd.Timestamp("2026-05-01", tz="UTC"))])
    data["day"] = session_index(data.timestamp)
    shared = pd.concat([pd.read_parquet(f"Data/shared/bars/1d/{t}.parquet") for t in symbols])
    shared["day"] = session_index(shared.timestamp)
    for frame in [data, shared]:
        assert not frame.duplicated(["symbol", "day"]).any()
    raw = data.pivot(index="day", columns="symbol", values="close")
    cache = shared.pivot(index="day", columns="symbol", values="close")
    overlap = cache.loc["2026-10-01":"2026-11-30"]
    assert raw.loc[overlap.index].equals(overlap)
    close = pd.concat([raw, cache.loc["2026-12-01":END]])
    assert close.notna().all().all() and close.index.is_unique and close.index.is_monotonic_increasing
    print("AAPL 6/25 shared vs SIP", cache.loc["2026-06-25", "AAPL"], raw.loc["2026-06-25", "AAPL"])
    for t, a, b, peer in CASES:
        w = close.loc["2026-" + a:"2026-" + b]
        print(t, a, b, len(w) - 1, w[t].iloc[0], w[t].iloc[-1],
              ((w.iloc[-1] / w.iloc[0] - 1) * 100)[[t, peer, "SPY"]].round(2).to_dict())
    move = close.loc["2026-10-05":"2026-11-27"].pct_change(fill_method=None)
    print("WMT correlations", move.corr().WMT[["SMH", "XLP", "SPY"]].round(3).to_dict())
    print("MU context", (100 * (close.loc[["2026-12-03", "2026-12-09", END]] /
          close.loc["2026-11-25"] - 1))[["MU", "AMD", "SPY", "QQQ", "SMH", "WMT"]].round(2))
    app = data[data.symbol == "APP"].set_index("day").sort_index()
    print("APP volume", (app.volume / app.volume.shift().rolling(20).mean()).loc["2026-11-04"],
          "gap", app.open.loc["2026-11-05"] / app.close.loc["2026-11-04"] - 1)
    full = pd.concat([data, shared[shared.day.between("2026-12-01", END)]])
    fields = {k: full.pivot(index="day", columns="symbol", values=k) for k in ("high", "volume", "open")}
    for t, a, b, peer in CASES:
        # Illustrative chart dates and broad proxies chosen in hindsight.
        alerts = setups(close[[t]], fields["high"][[t]], fields["volume"][[t]],
                        close.SPY.pct_change(10).to_numpy()[:, None],
                        close[[peer]].pct_change(10).rename(columns={peer: t}))
        for kind, flag in alerts.items():
            hit = flag[t].loc["2026-" + a:"2026-" + b]
            if hit.any():
                day = hit.idxmax()
                entry = fields["open"][t].shift(-1).loc[day]
                print(t, a, kind, day.date(), entry, "to stated end %",
                      round(100 * (close.loc["2026-" + b, t] / entry - 1), 2) if day.strftime("%m-%d") < b else "late")


def context():
    group = ROOT / "group_state_shadow"
    states = pd.read_parquet(group / "group_state_log.parquet")
    s = states[(states.session > "2026-11-25") & (states.session <= "2026-12-03")]
    for name in ["ai_core", "compute_semis", "semicap_memory"]:
        g = s[s.group == name]
        assert g.session.nunique() == len(g) == 5
        print(name, (1 + g.group_ret).prod() - 1)
    print(states[states.group == "ai_core"][["session", "logged_at_utc", "state", "breadth20"]].head(6))
    print(pd.read_parquet(group / "context_log.parquet")[["session", "news_net_tone_ex_recap", "regime"]].head(6))
    folder = Path("signals/news/data/processed")
    news = pd.read_parquet(folder / "news_records.parquet", filters=[("ticker", "in", NAMES)],
                           columns=["ticker", "timestamp", "headline", "available_at"])
    news["published"] = pd.to_datetime(news.timestamp, utc=True).dt.tz_convert(ET)
    news["seen"] = pd.to_datetime(news.available_at, utc=True).dt.tz_convert(ET)
    for ticker, term, day in [("MU", "Micron", "11-25"), ("LLY", "Lilly", "10-29"), ("APP", "AppLovin", "11-04")]:
        n = news[(news.ticker == ticker) & (news.published.dt.strftime("%F") == "2026-" + day)
                 & news.headline.str.contains(term, case=False, na=False)]
        print(ticker, "headline matches / first availability", len(n), n.seen.min())
    live = pd.read_parquet(folder / "live_catalyst_records.parquet", filters=[("ticker", "in", NAMES)])
    live["seen"] = live.scored_at.dt.tz_convert(ET)
    x = live[(live.ticker == "MU") & live.seen.between("2026-11-25", "2026-12-04")]
    print("intraday", len(x), x.information_direction.value_counts().to_dict(),
          "quote pages", x.headline.str.contains("Stock Price, News, Quote", case=False).sum())
    print(x.sort_values("seen")[["seen", "headline"]].to_string(index=False))


def watch_comparison(watch, picks):
    """One dated snapshot. These closing paths are descriptions, never fill assumptions."""
    symbols = set(watch.ticker).union(*(set(frame.ticker) for frame in picks.values()))
    prices = {}
    for t in sorted(symbols):
        bars = pd.read_parquet(f"Data/shared/bars/1d/{t}.parquet")
        bars.index = session_index(bars.timestamp)
        d = bars.sort_index().loc["2026-11-25":END]
        assert d.index.is_unique and d.close.gt(0).all() and len(d) == 13, t
        prices[t] = d.close
    c = pd.DataFrame(prices)
    assert c.notna().all().all()
    x = c.loc["2026-12-03"] / c.iloc[0] - 1
    print("watch breadth", x[watch.ticker].gt(0).sum(), x[watch.ticker].median(),
          x[watch.ticker].ge(.20).sum())
    for name, rows in picks.items():
        tickers = rows.ticker
        print(name, len(rows), "mean through Dec 3", x[tickers].mean(), "up 20%", x[tickers].ge(.20).sum(),
              "Dec 3-14", (c.loc[END, tickers] / c.loc["2026-12-03", tickers] - 1).mean(),
              "Nov 25-Dec 14", (c.loc[END, tickers] / c.loc["2026-11-25", tickers] - 1).mean())
        print(x[tickers].round(3).to_dict())


def decisions():
    cols = "run_id decision_ts bar_ts ticker score rank selected gate_reason run_meta_json model_hash".split()
    snapshot = pd.read_csv("Data/shared/universe/snapshots/shared_universe_20261125T033915Z.csv.gz")
    watch = snapshot[snapshot.is_eligible & (snapshot.asset_type == "stock") &
                     (snapshot.px_as_of == "2026-11-24")].nlargest(250, "avg_dollar_volume_20d")
    assert watch.ticker.nunique() == 250
    picks = {}
    for module in MODULES:
        runs = []
        for p in sorted((ROOT / "decision_state" / module).glob("*/*.parquet")):
            if p.parent.name > END:
                continue
            extra = ["g__in_universe", "g__complete_features", "g__top_n"] if module == MODULES[1] else []
            d = pd.read_parquet(p, columns=cols + extra)
            if json.loads(d.run_meta_json.iloc[0]).get("pass_kind") == "flush_pending_open":
                continue
            assert d.run_id.nunique() == 1 and d.ticker.is_unique
            d["raw_rank"] = d.score.rank(ascending=False, method="min")
            when = d.decision_ts.iloc[0].tz_convert(ET)
            if when.strftime("%m-%d %H") == "11-25 14":
                print(module, when, len(d), d.selected.sum())
                subset = d.loc[d.ticker.isin(watch.ticker)].copy()
                assert len(subset) == 250
                subset["watch_rank"] = subset["rank"].rank()
                if module in (MODULES[0], MODULES[2]):
                    picks[module] = d[d.selected]
                    picks[module + "_watch"] = subset[subset.watch_rank <= 10]
                    assert len(picks[module]) == len(picks[module + "_watch"]) == 10
                print("same gates, watch only", subset[subset.ticker.isin(NAMES)][["ticker", "watch_rank"]])
                if module == MODULES[0]:
                    print(subset.nlargest(10, "score")[["ticker", "rank", "gate_reason"]])
                print(d.loc[d.ticker.isin(["AMD", "MU"]), ["ticker", "score", "rank", "raw_rank", "gate_reason"]])
                if extra:
                    raw = d[d.g__in_universe & d.g__complete_features].set_index("ticker")
                    print("without candidate filter", raw.score.rank(ascending=False).loc[["MU", "AMD"]])
                    print("slots", d.g__top_n.sum())
                if module == MODULES[2]:
                    meta_check(p)
            runs.append(d)
        all_rows = pd.concat(runs)
        print(module, len(runs), "runs", all_rows.model_hash.unique())
        for t in NAMES:
            s = all_rows[all_rows.ticker == t]
            print(t, len(s), s.selected.sum(), s["rank"].min(), s.gate_reason.value_counts().to_dict())
        if module == MODULES[0]:
            print("HTF by scored bar start (ET)")
            print(pd.crosstab(all_rows.bar_ts.dt.tz_convert(ET).dt.hour,
                              all_rows.gate_reason.fillna("selected")))
    watch_comparison(watch, picks)
    shadow = pd.read_parquet(ROOT / "decision_state_shadow/stage3_L2_20")
    shadow = shadow[(~shadow.pre_parity_fix) & (shadow.decision_ts.dt.tz_convert(ET).dt.strftime("%F") <= END)].copy()
    shadow["r"] = shadow.groupby("run_id").stage3_score.rank(ascending=False)
    print("shadow top ten", shadow[shadow.ticker.isin(NAMES) & (shadow.r <= 10)][["ticker", "decision_ts", "r"]])
    files = sorted(p for p in (ROOT / "decision_state/multi_ticker_swing_30m").glob("*/*.parquet")
                   if p.parent.name <= END)
    short = pq.read_table(files, columns=["ticker", "decision_ts", "selected", "side", "rank"],
                          filters=[("ticker", "in", NAMES)]).to_pandas()
    print("30m", len(files), short[short.selected].sort_values("decision_ts"))


def meta_check(path):
    """Confirm live score parity before inspecting how news affects this snapshot."""
    from signals.meta_context.meta_ranker.score import score_frame

    d = pd.read_parquet(path)
    features = d.filter(regex="^f__").rename(columns=lambda c: c[3:])
    features["timestamp"] = d.bar_ts
    base = score_frame(features)
    assert base.s_combo.notna().all() and d.score.notna().all()
    assert (base.s_combo - d.score).abs().max() < 1e-6
    print(d.loc[d.ticker.isin(["MU", "AMD"]), ["ticker", "x__s_quality", "x__s_upside"]])
    print("Meta MU snapshot", features.loc[d.ticker == "MU", ["news_catalyst_count", "news_breaking_count",
          "theme_heat_score", "theme_breadth", "regime_spy_ret_20"]].to_dict("records"))
    for family in ["news_", "theme|membership", "fg_", "news_|theme|membership|fg_"]:
        changed = features.copy()
        changed[features.filter(regex=family).columns] = float("nan")
        trial = score_frame(changed)
        print("mask", family, trial.loc[d.ticker == "MU", ["s_combo", "s_quality"]].to_dict("records"))


def historical_context():
    # Rebuilt matrix is diagnostic only. Verify how closely past picks' scores match.
    m = pd.read_parquet("signals/meta_context/meta_ranker/meta_ranker_matrix.parquet",
                        columns=["htf_score", "mom_score", "theme", "dollar_vol_pctile_252"]).reset_index()
    m = m[m.timestamp.dt.tz_convert(ET).dt.hour.isin([10, 14])].copy()
    assert not m.duplicated(["timestamp", "ticker"]).any()
    for col in ["htf_score", "mom_score"]:
        m[col + "_pct"] = m.groupby("timestamp")[col].rank(pct=True)
    for t, a, b, _ in CASES:
        s = m[(m.ticker == t) & m.timestamp.between("2026-" + a, "2026-" + b + " 23:59")]
        print(t, a, b, len(s), s.htf_score_pct.max(), s.mom_score_pct.max(), s.theme.value_counts().to_dict())
    lookup = m.set_index(["timestamp", "ticker"])
    for module in MODULES:
        picks, diffs = [], []
        for line in open(f"Data/inference/{module}/live_signal_audit.jsonl"):
            row = json.loads(line)
            if row["event"] != "signal_decision" or not row.get("bar") or row["bar"][:10] > END:
                continue
            if row.get("ticker") in NAMES or set(row.get("targets", [])) & set(NAMES):
                picks.append((row["bar"][:13], row.get("ticker") or sorted(set(row["targets"]) & set(NAMES)),
                              row.get("entry_triggered")))
            if module == MODULES[0] and "2026-07-01" <= row["bar"][:10] < "2026-11-17":
                for t, detail in row["signal_audits"].items():
                    score = lookup.htf_score.get((pd.Timestamp(row["bar"]), t), float("nan"))
                    diffs.append(abs(score - detail["score"]))
        print(module, "pick records (bar labels incl. repeats)", picks)
        if diffs:
            print("HTF rebuilt matches within 1e-5 / total", sum(x < 1e-5 for x in diffs), len(diffs))


def executions():
    book = Path("Data/inference/broker_reconciliation/paper")
    orders = {r["order_id"]: r["module"] for r in map(json.loads, open(book / "order_registry.jsonl"))}
    for line in open(book / "fills.jsonl"):
        r = json.loads(line)["activity"]
        if re.split("[0-9]", r["symbol"])[0] in NAMES and "2026-09-25" <= r["transaction_time"][:10] <= END:
            print(pd.Timestamp(r["transaction_time"]).tz_convert(ET), orders.get(r["order_id"]),
                  r["symbol"], r["side"], r["qty"], r["price"])
    for path in sorted(Path("UI/swing_audit").glob("swing_session_2026*.jsonl")):
        for line in open(path):
            if not line.startswith(('{"type": "position_opened"', '{"type": "entry_skipped"')):
                continue
            row = json.loads(line)
            s = row["payload"]
            if s.get("ticker") in NAMES and "2026-06-25" <= row["ts"][:10] <= END:
                print(row["ts"][:16], s["ticker"], s.get("direction"), s.get("option_symbol"), s.get("reason"))


if __name__ == "__main__":
    prices()
    context()
    decisions()
    historical_context()
    executions()
