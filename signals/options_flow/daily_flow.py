"""Daily option flow per underlying, confirmed by the next morning's open interest (options_flow_daily_v1).

Source: the nightly per-contract chain archive written by
strategies/dealer_positioning/scripts/capture_iv_surface.py
(Data/dealer_positioning/iv_surface/YYYYMMDD/iv_contracts.parquet, from 2026-09-11; stocks, plus the
streamed ETFs from 2026-12-07). Each night holds every contract's day volume, delta, closing mark and
open interest.

Timing, verified 2026-12-05: the open interest in night t is the overnight OCC figure as of the START of
day t, so OI(night t+1) - OI(night t) is the net number of positions opened during day t (bounded by
day t's volume in 92-98% of contracts). That change is published the morning of t+1; our archive sees
it at the t+1 evening capture, which is what ``opening_available_at`` records. Volume features are known
at night t's capture (``available_at``). A consumer must join on those times, never on ``flow_date``.

What it can and cannot say: open interest rising shows new positions were created, not who is long;
volume and open interest carry no buyer/seller side. Side needs the signed tape (the live Schwab stream
or quote-signed Alpaca prints), which is not part of v1.

Rules (each changes what a number means):
  * Non-standard (adjusted) contracts are dropped, and so are contract keys that appear twice in a night.
  * Only rows captured on the evening of their own session (16:15-23:59 ET on the night's date) are kept.
    Catch-up runs after midnight can read a reset day volume (night 2026-11-20 was written 11-23 03:01 with
    94% zero volumes), so a symbol with no on-time rows has no row that night.
  * A contract's open-interest rise only counts when it is no larger than its day volume plus
    max(2, 5%): each new position needs a trade. Older nights store missing open interest as 0
    (NVDA 2027-01-15 110P read 0 then 21,786 on 11 contracts traded), which this rule removes.
    Falls are not bounded (early exercise closes positions without trades).
  * A night where more than 85% of contracts show zero volume is rejected (normal nights run 66-75%;
    2026-11-20's on-time rows read 94%), as is a name missing from the next night or with no confirmable volume (its opening is NaN).
  * Opening features need the next night to be the next trading session; otherwise they are NaN
    (a missed night would merge two days of opening).
  * Contracts that expire on day t cannot be confirmed (they are gone from night t+1) and are excluded
    from the opening sums; ``confirmable_volume_share`` says how much volume that left.
  * Premium uses the closing mark, not trade prices, so it is an estimate.
  * z-scores compare a name with its own previous 20 archive nights (at least 10), never including
    the current night; with missed nights that is 20 snapshots, not 20 sessions.
  * An "unusual" contract traded at least 500 contracts and at least twice its starting open interest;
    it is "confirmed" when open interest rose by at least half its volume.

    .venv/bin/python -m signals.options_flow.daily_flow          # rebuild from the whole archive
"""
from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from core.calendar.us_market_calendar import next_trading_day

logger = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / "Data" / "dealer_positioning" / "iv_surface"
OUT_DIR = REPO / "Data" / "options_flow" / "daily"
FEATURE_VERSION = "options_flow_daily_v1"
DAILY_FILE, UNUSUAL_FILE = f"{FEATURE_VERSION}.parquet", f"unusual_contracts_{FEATURE_VERSION}.parquet"
KEY = ["symbol", "expiration", "strike", "option_type"]
COLUMNS = KEY + ["dte", "delta", "mark", "open_interest", "volume", "spot", "captured_at", "non_standard"]
UNUSUAL_MIN_VOLUME, UNUSUAL_VOLUME_TO_OI, CONFIRM_SHARE = 500.0, 2.0, 0.5
SHORT_DTE, LOTTERY_DELTA = 7, 0.25
OPEN_SLACK_CONTRACTS, OPEN_SLACK_SHARE = 2.0, 0.05
MAX_ZERO_VOLUME_SHARE = 0.85  # normal on-time nights run 0.66-0.75
CAPTURE_FROM = (16, 15)
ET = "America/New_York"
Z_WINDOW, Z_MIN = 20, 10
Z_FEATURES = {"total_volume": "volume_z", "delta_dollars": "delta_dollars_z", "pcr_volume": "pcr_volume_z",
              "pcr_open": "pcr_open_z"}


def archive_nights(source: Path = SOURCE) -> list[date]:
    return sorted(date.fromisoformat(f"{p.name[:4]}-{p.name[4:6]}-{p.name[6:]}") for p in source.glob("[0-9]" * 8)
                  if (p / "iv_contracts.parquet").exists())


def load_night(night: date, source: Path = SOURCE) -> pd.DataFrame:
    frame = pd.read_parquet(source / night.strftime("%Y%m%d") / "iv_contracts.parquet", columns=COLUMNS)
    frame = frame[~frame["non_standard"].fillna(False).astype(bool)].drop(columns="non_standard")
    captured = pd.to_datetime(frame["captured_at"], utc=True, format="ISO8601").dt.tz_convert(ET)
    on_time = (captured.dt.date == night) & ((captured.dt.hour * 60 + captured.dt.minute) >= CAPTURE_FROM[0] * 60 + CAPTURE_FROM[1])
    if not on_time.all():
        logger.info("night %s: dropped %d rows captured outside its evening", night, int((~on_time).sum()))
    frame = frame[on_time].assign(captured_at=captured[on_time].dt.tz_convert("UTC"))
    frame = frame[~frame.duplicated(KEY, keep=False)]
    zero_share = float((pd.to_numeric(frame["volume"], errors="coerce").fillna(0.0) == 0).mean()) if len(frame) else 0.0
    if zero_share > MAX_ZERO_VOLUME_SHARE:
        logger.warning("night %s: %.0f%% of contracts show zero volume; rejected", night, 100 * zero_share)
        return frame.iloc[0:0]
    frame["option_type"] = frame["option_type"].astype(str).str.upper().str[0]
    frame["expiration"] = frame["expiration"].astype(str).str[:10]
    for col in ("dte", "delta", "mark", "open_interest", "volume", "spot", "strike"):
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)
    return frame


def night_features(night: date, today: pd.DataFrame, nxt: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-name features and unusual contracts for one archive night; ``nxt`` is the next session's night."""
    c = today.copy()
    c["volume"] = c["volume"].fillna(0.0)
    c["premium"] = c["volume"] * c["mark"].fillna(0.0) * 100.0
    c["delta_dollars"] = c["volume"] * c["delta"].abs().fillna(0.0) * 100.0 * c["spot"]
    c["lottery"] = (c["dte"] <= SHORT_DTE) & (c["delta"].abs() <= LOTTERY_DELTA)
    if nxt is not None:
        c = c.merge(nxt[KEY + ["open_interest"]].rename(columns={"open_interest": "oi_next"}), on=KEY, how="left")
        c["d_oi"] = c["oi_next"] - c["open_interest"]
    else:
        c["oi_next"] = c["d_oi"] = np.nan
    is_call = c["option_type"] == "C"

    def side_sum(col: str, mask: pd.Series | None = None) -> pd.DataFrame:
        values = c[col].where(mask, 0.0) if mask is not None else c[col]
        return values.groupby([c["symbol"], is_call.map({True: "call", False: "put"})]).sum().unstack(fill_value=0.0)

    vol, prem, dd = side_sum("volume"), side_sum("premium"), side_sum("delta_dollars")
    out = pd.DataFrame({
        "call_volume": vol.get("call", 0.0), "put_volume": vol.get("put", 0.0),
        "call_premium": prem.get("call", 0.0), "put_premium": prem.get("put", 0.0),
        "call_delta_dollars": dd.get("call", 0.0), "put_delta_dollars": dd.get("put", 0.0),
    }).fillna(0.0)
    grouped = c.groupby("symbol")
    out["total_volume"] = out["call_volume"] + out["put_volume"]
    out["delta_dollars"] = out["call_delta_dollars"] + out["put_delta_dollars"]
    out["pcr_volume"] = out["put_volume"] / out["total_volume"].where(out["total_volume"] > 0)
    out["total_oi"] = grouped["open_interest"].sum()
    lottery = c["volume"].where(c["lottery"], 0.0).groupby(c["symbol"]).sum()
    out["lottery_share"] = lottery / out["total_volume"].where(out["total_volume"] > 0)
    out["spot"] = grouped["spot"].last()
    out["available_at"] = grouped["captured_at"].max()

    if nxt is not None:
        slack = np.maximum(OPEN_SLACK_CONTRACTS, OPEN_SLACK_SHARE * c["volume"])
        confirmable = c["oi_next"].notna() & (c["d_oi"] <= c["volume"] + slack)
        added = c["d_oi"].clip(lower=0.0)
        c["oi_added"] = added.where(confirmable, 0.0)
        c["oi_net"] = c["d_oi"].where(confirmable, 0.0)
        oa, on = side_sum("oi_added"), side_sum("oi_net")
        out["call_oi_added"], out["put_oi_added"] = oa.get("call", 0.0), oa.get("put", 0.0)
        out["call_oi_net"], out["put_oi_net"] = on.get("call", 0.0), on.get("put", 0.0)
        total_added = out["call_oi_added"] + out["put_oi_added"]
        out["pcr_open"] = out["put_oi_added"] / total_added.where(total_added > 0)
        conf_vol = c["volume"].where(confirmable, 0.0).groupby(c["symbol"]).sum()
        out["confirmable_volume_share"] = conf_vol / out["total_volume"].where(out["total_volume"] > 0)
        out["opening_share"] = total_added / conf_vol.where(conf_vol > 0)
        out["opening_available_at"] = nxt.groupby("symbol")["captured_at"].max().reindex(out.index)
        absent = ~out.index.isin(nxt["symbol"].unique()) | ~(conf_vol.reindex(out.index).fillna(0.0) > 0)
        out.loc[absent, ["call_oi_added", "put_oi_added", "call_oi_net", "put_oi_net", "pcr_open",
                         "confirmable_volume_share", "opening_share"]] = np.nan
    else:
        for col in ("call_oi_added", "put_oi_added", "call_oi_net", "put_oi_net", "pcr_open",
                    "confirmable_volume_share", "opening_share", "opening_available_at"):
            out[col] = np.nan
        out["opening_available_at"] = pd.NaT
    out["opening_available_at"] = pd.to_datetime(out["opening_available_at"], utc=True)
    out = out.reset_index().rename(columns={"index": "symbol"})
    out.insert(1, "flow_date", night)

    unusual = c[(c["volume"] >= UNUSUAL_MIN_VOLUME)
                & (c["volume"] >= UNUSUAL_VOLUME_TO_OI * c["open_interest"].fillna(0.0).clip(lower=1.0))].copy()
    unusual["confirmed"] = (unusual["d_oi"] >= CONFIRM_SHARE * unusual["volume"]) & (
        unusual["d_oi"] <= unusual["volume"] + np.maximum(OPEN_SLACK_CONTRACTS, OPEN_SLACK_SHARE * unusual["volume"]))
    unusual["moneyness"] = unusual["strike"] / unusual["spot"] - 1.0
    unusual.insert(1, "flow_date", night)
    unusual = unusual[["symbol", "flow_date", "expiration", "strike", "option_type", "dte", "delta", "mark", "volume",
                       "open_interest", "oi_next", "d_oi", "confirmed", "premium", "moneyness", "spot", "captured_at"]]
    return out, unusual


def add_zscores(daily: pd.DataFrame) -> pd.DataFrame:
    """Each name against its own previous Z_WINDOW nights (current night excluded)."""
    daily = daily.sort_values(["symbol", "flow_date"]).copy()
    for col, name in Z_FEATURES.items():
        x = np.log1p(daily[col]) if col in ("total_volume", "delta_dollars") else daily[col]
        prior = x.groupby(daily["symbol"]).shift(1)
        roll = prior.groupby(daily["symbol"]).rolling(Z_WINDOW, min_periods=Z_MIN)
        mean = roll.mean().reset_index(level=0, drop=True)
        std = roll.std().reset_index(level=0, drop=True)
        daily[name] = (x - mean) / std.where(std > 0)
    return daily


def build(source: Path = SOURCE, out_dir: Path = OUT_DIR) -> dict[str, object]:
    nights = archive_nights(source)
    if not nights:
        raise FileNotFoundError(f"no iv_contracts archive under {source}")
    daily_parts, unusual_parts = [], []
    loaded = {nights[0]: load_night(nights[0], source)}
    for i, night in enumerate(nights):
        today = loaded.pop(night)
        nxt_night = nights[i + 1] if i + 1 < len(nights) else None
        nxt = None
        if nxt_night is not None:
            loaded[nxt_night] = load_night(nxt_night, source)
            if next_trading_day(night) == nxt_night and len(loaded[nxt_night]):
                nxt = loaded[nxt_night]
        if not len(today):
            logger.warning("night %s has no on-time rows; skipped", night)
            continue
        features, unusual = night_features(night, today, nxt)
        daily_parts.append(features)
        unusual_parts.append(unusual)
    daily = add_zscores(pd.concat(daily_parts, ignore_index=True))
    daily["feature_version"] = FEATURE_VERSION
    unusual = pd.concat(unusual_parts, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for frame, name in ((daily, DAILY_FILE), (unusual, UNUSUAL_FILE)):
        tmp = out_dir / (name + ".tmp")
        frame.to_parquet(tmp, index=False, compression="zstd")
        tmp.replace(out_dir / name)
    summary = {"nights": len(nights), "first": nights[0].isoformat(), "last": nights[-1].isoformat(),
               "rows": len(daily), "names": int(daily["symbol"].nunique()),
               "nights_with_opening": int(daily.groupby("flow_date")["pcr_open"].apply(lambda s: s.notna().any()).sum()),
               "unusual": len(unusual), "confirmed": int(unusual["confirmed"].sum())}
    logger.info("options flow daily built: %s", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", type=Path, default=SOURCE)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(build(args.source, args.out))


if __name__ == "__main__":
    main()
