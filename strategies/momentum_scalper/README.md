# Momentum Scalper

Standalone, paper-only implementation of a Ross-style premarket low-float
momentum strategy. It does not share intraday-structure decisions, positions,
entries, exits, or promotion evidence.

The full roadmap, strategy boundary, validation gates, and paper-to-live
promotion criteria are in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).

## Current v1 behavior

- Requires point-in-time prior close, float, material catalyst, two-sided quote,
  daily resistance context, halt state, premarket volume, and time-matched RVOL.
- Detects causal HOD breakout, first pullback, bull flag, and flat-top signals.
- Replays a single portfolio with next-quote entries, conservative stop ordering,
  partial exits, and no fabricated fills when quotes are missing.
- Emits paper-only order intents. The shared execution gateway remains responsible
  for idempotency, broker acknowledgement, fills, and reconciliation.

The module is not validated for paper performance yet. No code path can submit a
live order.

## Universe and candidate data (2026-12-01)

- The scalper has no fixed universe. Per the user (2026-11-30), it uses the **main universe filtered by
  its own v1 criteria each day**:
  - research: the point-in-time stock universe (`Data/research/pit_universe/securities.parquet`,
    delisted names included, ETFs and funds excluded);
  - live: the shared eligible universe.
- `python -m strategies.momentum_scalper.data.candidates` scans the research extended-hours block
  (`signals/extended_hours`) every session. It writes `Data/research/momentum_scalper/candidates_v1.parquet`
  with:
  - `strict_available`: every v1 criterion we have data for, at 09:30: raw price $1-20, gap ≥ 10%,
    raw pre-market volume ≥ 250k, pre-market RVOL ≥ 5;
  - `superset`: a loose cut used only to choose which sessions get full 1-minute bars, because the live
    scanner decides from 04:00 and a name can qualify early and fade;
  - float, catalyst, quote and halt flags as NaN (no point-in-time source yet; never assumed to pass).
- **Raw vs adjusted:**
  - Price and share thresholds use as-traded values: the research store is split+dividend adjusted, and
    a raw/adjusted daily factor converts them back.
  - This matters because low-float runners often reverse-split later, so adjusted history can show a $5
    stock as $50.
- `python -m strategies.momentum_scalper.data.fetch_candidate_minutes` pulls raw SIP 1-minute bars
  (04:00 to the close) for the superset sessions into `Data/raw/momentum_scalper/minute_bars_sip_raw/`.
- **Still missing for the quote-aware replay:** historical bid/ask quotes, point-in-time float,
  catalysts, halts.
- **Live scanning needs real-time SIP** (Algo Trader Plus). The account's free SIP is 15 minutes late,
  and IEX sees little pre-market volume.

## Causal replay

The replay requires vendor-supplied point-in-time parquet inputs; it intentionally
does not infer spreads, news availability, or float from minute bars.

```bash
python -m strategies.momentum_scalper.backtests.replay_engine \
  --bars Data/raw/momentum_scalper/bars.parquet \
  --metadata Data/raw/momentum_scalper/reference.parquet \
  --news Data/raw/momentum_scalper/catalysts.parquet \
  --quotes Data/raw/momentum_scalper/quotes.parquet \
  --halts Data/raw/momentum_scalper/halts.parquet \
  --risk-budget-dollars 100 \
  --output-dir Data/inference/momentum_scalper/replay_YYYYMMDD
```

## Shadow and paper modes

`MomentumShadowRunner` receives the same market/reference inputs and records
intents without submitting them. `execution.paper_bridge.to_paper_order_request`
converts an explicit paper intent to the shared `OrderRequest` contract. A caller
must still create a complete shared decision record and use the paper gateway.

Before any paper-submit session, run the authenticated but read-only preflight:

```bash
python -m strategies.momentum_scalper.live.readiness --json
```

It requires the Alpaca paper endpoint, a readable paper account, current SIP
quotes (not IEX), and the QA-paper durable journal/database configuration. It
does not place an order. The market-event streamer is SIP-only and records
vendor event time separately from local receipt time:

```python
from alpaca.data.enums import DataFeed
from core.API.Alpaca_API.market_data.live_stream import AlpacaQuoteTradeStatusStreamer
```

`MomentumSIPMarketFeed` wires a preselected candidate list into
`LiveMarketBuffer`; it has no broker-order capability. The premarket universe,
point-in-time float, and material-catalyst sources must be present before a
candidate list can be selected.

## Retired MVP paths

The former day-level scanner, one-minute pseudo-spread features, row-wise labels,
and XGBoost flow are not a valid basis for this strategy. They are retained only
as historical code; do not use them to report research or execution performance.
