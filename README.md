# CynolycusBot

**A research-first quantitative trading system for US equities and options.**

CynolycusBot ingests market, news, options, and macro data; engineers point-in-time
features; trains and validates ML models; ranks candidates across several independent
strategy modules; and runs the surviving signals through a paper-trading execution stack
with live monitoring dashboards.

It is an active research workspace, not a packaged library: expect saved experiments,
model artifacts, backtest outputs, and live audit traces alongside the code.

> ⚠️ **Paper trading only by default.** Nothing here is financial advice, and saved
> backtests or replay results do not guarantee live performance. See [Disclaimer](#disclaimer).

### Where things stand (December 2026)

- **No module has shown a live edge yet.** The paper account has lost money since the
  July reset. The [November post-mortem](research/account_postmortem_2026-11-03/README.md)
  found negative expectancy in every module. The [daily paper reports](research/daily_live_reports/)
  track each module's fills and bugs.
- **Every model is being retrained leak-free.** Audits found look-ahead features and
  train/live mismatches, all logged in the [retrain mishap checklist](research/retrain_mishap_checklist_2026-12-01.md).
  All modules now retrain from one [Colab notebook kit](strategies/model_training/retrain/)
  under the [retraining plan](research/retraining_plan_2026-11-30.md). The final test period
  stays sealed until about mid-2027.
- **The 30-minute swing module is exits-only** until its retrain, after a leaked gap
  feature was found on 2026-11-26. The other modules keep trading paper.
- **Live intraday data is moving to SIP-equivalent bars.** These come from the Schwab
  stream and are checked nightly against Alpaca SIP. Modules switch in the same release
  as their SIP-trained models.

---

## 🌐 See it live: the 3D Theme Explorer

The dynamic theme pipeline groups the tradable universe into market narratives
(AI infrastructure, GLP-1, uranium, defense primes, …) from news embeddings and
description-anchored ticker profiles, then renders them as an interactive 3D graph.

### ▶ **[thompsonluke7.github.io](https://thompsonluke7.github.io/)**

About **170 themes** across **~3,200 tickers**, rebuilt and republished by the weekend
refresh. Each parent family sits in its own labelled cloud, and a slider pulls outlying
families toward the core. You can step back through every archived week since late July
2026. Each week has a rules-based summary of its dominant story, leaders, laggards,
headlines and map changes. Nodes are coloured by the week's move of their names (green
up, red down; the colours can be changed, or switched back to family colours). Click a
theme to see its members and related themes. Click a ticker to see every theme it
belongs to. It runs entirely in the browser, with no login and no server.

Built by [`themes/dynamic_theme/viz/build_theme_explorer.py`](themes/dynamic_theme/viz/build_theme_explorer.py)
with week summaries from [`weekly_archive.py`](themes/dynamic_theme/viz/weekly_archive.py),
and published by [`scripts/publish_theme_explorer.py`](scripts/publish_theme_explorer.py).
The publisher is allowlisted to the page, one JSON file per week and their index. No
code or credentials leave the repo.

Themes group stocks for display and research. Tests found theme features too unstable to
help ranking, so the retrained models leave them out.

---

## What's inside

| Layer | What it does | Where |
|---|---|---|
| **Data ingestion** | Alpaca bars, quotes, options and news; Schwab option chains plus a streaming recorder (level-one equities, options and futures); FINRA short volume; SEC filings; earnings and economic calendars; Treasury rates | [core/API/](core/API/), [scripts/stream_recorder/](scripts/stream_recorder/), [signals/](signals/) |
| **Signals** | Catalyst news (BGE embeddings, FinBERT tone, clustering), scheduled events and guidance, 7-vote market regime, group state, options flow, fundamentals, extended hours, social attention, parabolic filter | [signals/](signals/) |
| **Themes** | Dynamic theme taxonomy, ticker→theme membership, 3D explorer | [themes/](themes/) |
| **Strategies** | Independent ranking/execution modules (below) | [strategies/](strategies/) |
| **Training** | One retrain kit for every module: shared folds, embargoes, shuffled-label controls, manifest-hashed bundles for Colab | [strategies/model_training/retrain/](strategies/model_training/retrain/) |
| **Execution** | Order policy, defined-risk option routing, readiness gates, trading controls, decision-state archive, broker reconciliation | [core/live_4h_exec.py](core/live_4h_exec.py), [core/trading_controls.py](core/trading_controls.py), [core/decision_state_archive.py](core/decision_state_archive.py) |
| **Monitoring** | One combined server hosting the hub plus 16 dashboards | [UI/](UI/) |
| **Research** | Dated, pre-registered studies with nulls and retractions kept, plus daily paper post-mortems | [research/](research/) |

### Strategy modules

| Module | Horizon | Status |
|---|---|---|
| [SPY intraday](strategies/spy_intraday/) | Intraday, 1-minute bars | Paper-live; SIP retrain in the kit |
| [Multi-ticker swing](strategies/multi_ticker_swing/) | 30-minute bars | **Exits only** since 2026-11-27, until the leak-free retrain |
| [HTF swing](strategies/multi_ticker_swing_htf/) | 4-hour bars, swing-low pivots | Paper-live; all-rows pivot retrain in the kit |
| [Momentum expansion](strategies/momentum_expansion/) | 4-hour decisions, multi-week continuation | Paper-live; retrain in the kit |
| [Meta Ranker](signals/meta_context/meta_ranker/) | Ensemble over the base modules' scores plus context | Paper-live on the direct order path; retrain in the kit |
| [Dealer positioning](strategies/dealer_positioning/) | Options/dealer flow (Amethyst, Dealer Ranker) | Paper-live |
| [Intraday structure](strategies/intraday_structure/) | Event-driven 1m confirmation engine; closed-setup ledger, abstention log, pre-open plan | Paper-live, on by default in the launcher |
| [Level-fade shadow](strategies/level_fade_shadow/) | QQQ level fades | Nightly shadow ledger, no orders |
| [Momentum scalper](strategies/momentum_scalper/) | Premarket low-float momentum | Paper-only replay, not on the live server |

---

## Quickstart

```bash
python -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

Python 3.12 is the tested interpreter. Alpaca/Schwab-backed workflows need credentials in
`.env`. Some research paths need extras that are **not** in the base requirements
(`transformers`, `sentence-transformers`, `hdbscan`).

### Look around without touching anything

These commands only inspect local CLIs. They do not train models, fetch data, or submit orders:

```bash
python scripts/run_safe_smoke_tests.py
./.venv/bin/python -m strategies.momentum_expansion.main -h
./.venv/bin/python -m strategies.multi_ticker_swing.main -h
./.venv/bin/python -m signals.news.main --stage features -h
PYTHONPATH=. ./.venv/bin/python scripts/trading_controls.py status
```

### Run the tests

```bash
./.venv/bin/python -m pytest
```

`pyproject.toml` scopes `testpaths` to the maintained suites, including the UI, shared
universe, momentum expansion and scalper, swing, dealer positioning, intraday structure,
Meta context, news, catalysts, events, the options lab and the Alpaca API. Other packages
keep their own `tests/` folders. Run those directly, for example
`./.venv/bin/python -m pytest strategies/model_training/retrain/tests`.

---

## The live/paper stack

One supervised process serves every dashboard and shares a single Alpaca WebSocket,
because the IEX free tier allows only one concurrent stream:

```bash
scripts/run_live_server.sh
```

The launcher restarts the server after a crash, with backoff. It tunes the glibc
allocator against RSS growth and runs a heartbeat watchdog that alerts if no audit file
is written during regular hours. It also starts the Schwab stream recorder beside the
server. A systemd user unit ([scripts/systemd/](scripts/systemd/README.md)) keeps it
alive past the terminal. The stack defaults to **paper**. `LIVE=1` is required to route
orders to a live account. [`scripts/trading_controls.py`](scripts/trading_controls.py)
can freeze new entries account-wide or per module while exits keep running.

Open the hub at **http://localhost:8764**. It links to every page:

| Port | Page | Port | Page |
|---|---|---|---|
| 8764 | Hub | 8773 | Dealer Ranker |
| 8765 | SPY Intraday | 8774 | Intraday Structure |
| 8766 | Swing (30m) | 8775 | Library (news/catalyst search) |
| 8768 | Dealer Positioning | 8776 | Trade Library |
| 8769 | Meta Ranker | 8777 | Universe |
| 8770 | Momentum | 8778 | Portfolio (read-only) |
| 8771 | HTF Swing | 8779 | Decision Replay |
| 8772 | Amethyst | 8780 | Level Replay |
| | | 8781 | Options Flow |

### Scheduled jobs

All times are ET. The trading loops skip market holidays, and the Dealer Ranker moves earlier on half-days. The data jobs run on weekdays.

| When | Job | What |
|---|---|---|
| 14:20, 16:20 | Meta Ranker loop | Scores the 4H bar and submits paper orders |
| 14:25, 16:25 | HTF Swing and Momentum loops | Each trades its own base score through its own order policy |
| 15:45 | Dealer Ranker | Daily dealer-flow ranking and orders |
| 16:45 | [`nightly_market_data.sh`](scripts/nightly_market_data.sh) | Dealer snapshots, rankings and IV surface; FINRA short volume; ticker discovery; catalyst news collect, embed and score; news library; earnings and economic calendars; futures 1-minute archive; SIP check of the recorded bars |
| 22:15 | [`nightly_data_readiness.sh`](scripts/nightly_data_readiness.sh) | Whole-universe 1H/4H/1D bar catch-up, then context bars, market regime, 4H features, Meta matrix, Treasury rates and the readiness stamp. **No stamp, no entries the next session.** It then attaches decision outcomes, checks live/research parity, and writes the regime, group-state and level-fade shadow logs. |
| Sunday, manual | [`weekly_refresh.sh`](scripts/weekly_refresh.sh) | Full-universe bar backfill, momentum universe snapshot, Meta Ranker feeds, dynamic theme rebuild, and Theme Explorer publish |

---

## Research conventions

The rules the whole repo is held to live in [AGENTS.md](AGENTS.md). The load-bearing ones:

- **Point-in-time or it doesn't count.** Every feature must be available at its decision
  timestamp. Event time, availability time, signal time, order time, fill time, and
  evaluation time are tracked separately. Leaks found later are logged in the
  [retrain mishap checklist](research/retrain_mishap_checklist_2026-12-01.md) and fixed
  before retraining. An edge is never claimed from fixing a leak.
- **Validate the data source before building on it.** Check that a derivative's returns
  actually correlate with its underlying. Distinguish trade prints from marks, and confirm
  the data entitlement actually in use. This rule exists because an entire options-routing
  study reached confident conclusions off stale option trade prints
  (corr with the stock was +0.09) and had to be fully retracted.
  See [research/options_experiment/10_RETRACTION_option_pnl_invalid.md](research/options_experiment/10_RETRACTION_option_pnl_invalid.md).
- **Pre-register, then test against a fair control.** Hypotheses are written before the
  run. Top-k results are compared with a model trained on shuffled labels, because a noise
  model can still look good through a volatility tilt. Each result gets a plain verdict:
  works, doesn't work, or can't tell yet, with the smallest effect the test could have
  detected. Null results are published as prominently as positive ones. Examples include
  the [confluence discovery study](research/confluence_discovery_2026-07-07.md) (zero
  certified cross-signal interactions), the [regime experiments](research/regime_experiments_2026-11-24/)
  and the [level-scope study](research/level_scope_2026-12-09/).
- **Keep the final test sealed.** Model selection uses walk-forward validation only. The
  held-out period is read once, through the [frozen evaluator](strategies/momentum_expansion/ablation/evaluator.py).
- **Research and live compute features the same way.** The nightly parity check and
  [`scripts/alignment_audit.py`](scripts/alignment_audit.py) treat any divergence as a bug.
- **Cite sources.** External papers, data and documentation behind each writeup are listed
  in [research/research_sources.md](research/research_sources.md).

---

## Where to read next

| Document | For |
|---|---|
| [LIVING_SUMMARY.md](LIVING_SUMMARY.md) | Chronological engineering log: decisions, validation, retractions |
| [research/retraining_plan_2026-11-30.md](research/retraining_plan_2026-11-30.md) | Which models are being retrained, why, and how |
| [research/retrain_mishap_checklist_2026-12-01.md](research/retrain_mishap_checklist_2026-12-01.md) | Every leak and mismatch found, with its fix |
| [research/year_two_experiment_checklist_2026-11-04.md](research/year_two_experiment_checklist_2026-11-04.md) | The experiment backlog after the November post-mortem |
| [research/daily_live_reports/](research/daily_live_reports/) | Paper-trading reviews: P&L attribution and bug triage |
| [capstone_final/](capstone_final/) | Full written capstone report with figures and evidence audit |
| [docs/nervous_system/WHAT_WE_BUILT.md](docs/nervous_system/WHAT_WE_BUILT.md) | The event-driven coordinator, parked 2026-11-30, and why |
| [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) | Older status map (last updated August 2026) |

---

## Repo map

```
core/            Broker/data plumbing (Alpaca, Schwab), calendar, shared universe, plotting,
                 live execution, trading controls, decision-state archive, reconciliation
signals/         news · catalysts · events · market_regime · group_state · options_flow
                 fundamentals · extended_hours · peer_structure · meta_context
                 social_attention · parabolic_filter
themes/          dynamic_theme (live pipeline + 3D explorer) · theme_expansion_legacy
strategies/      spy_intraday · multi_ticker_swing · multi_ticker_swing_htf
                 momentum_expansion · dealer_positioning · intraday_structure
                 level_fade_shadow · momentum_scalper · model_training (retrain kit)
research/        Dated study folders (pre-registrations, results, retractions),
                 daily_live_reports, research_sources.md
UI/              combined_server + 17 pages, shared stream, nightly scheduler
scripts/         Nightly/weekly jobs, supervised launcher, stream recorders, trading
                 controls, audits, research one-offs
Data/            Raw → processed → models → inference (local, mostly untracked)
docs/            Status maps, design specs, operations runbooks
```

Data conventions: raw market data is immutable under `Data/raw/`. Cleaned and engineered
data is versioned separately under `Data/processed/`, model artifacts live under
`Data/models/`, and live and replay session traces under `Data/inference/`. The repo
tracks code and architecture. Most data stays local, so many outputs cannot be reproduced
without the same caches, credentials, and package versions.

---

## Handle with care

- **Training and sweeps are expensive.** Model training runs on Colab through the retrain
  kit, not on the live machine. GA-XGBoost training, the deep-learning folders, and
  `scripts/run_*`/`sweep_*`/`probe_*` should never be run casually.
- **`core/API/Schwab_API/` can place real orders.** Verify account mode first.
- **Do not overwrite** raw market data, historical labels, experiment outputs, or live
  trading logs.
- Prefer static inspection, narrow smoke runs, and cached artifacts.

---

## Disclaimer

This repository is for research and engineering purposes. It is **not financial advice**.
Backtests, replay results, and paper-trading records do not guarantee live trading
performance. Trading equities and options involves substantial risk of loss.
