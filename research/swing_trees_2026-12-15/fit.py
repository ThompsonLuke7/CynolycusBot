"""Kit trees on the common closing clock. Read from the repository root. No order or model writes."""
import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research/swing_alignment_2026-12-15"))
from strategies.model_training.retrain import common, xsec
from types import SimpleNamespace

def frozen(name):
    return SimpleNamespace(CONFIG=json.loads(Path(__file__).with_name(name+".json").read_text()))

meta, momentum_htf = frozen("meta"), frozen("momentum_htf")
from experiment import N, membership, rank

KIT = ROOT / "Data/retrain_kit/cynolycus_retrain/bundles"
OUT = ROOT / "Data/research/swing_trees_20261215_v1"
TIME = "America/New_York"
KEY = ["timestamp", "entity"]
LABELS = ["y_L2_20", "y_L1_20", "y_PIV"]
FIELDS = ["session", "entry_px", "entry_session", "exit_session_20", "features_asof",
          "adv20_lag", "adv_rank", "ctx_sector_code", "ctx_mkt_regime_votes",
          "ctx_stk_above_sma20", "fret_10", "fret_20", "spy_fret_20", "symbol"]


def manifest(cfg):
    p = OUT / "source" / cfg["unit"]
    if not p.exists():
        p = KIT / cfg["unit"]
    m = json.loads((p / "bundle_manifest.json").read_text())
    assert common.config_hash(cfg) == m["config_hash"]
    return p, m


def base_data():
    cfg = momentum_htf.CONFIG
    p, m = manifest(momentum_htf.CONFIG)
    fields = list(dict.fromkeys(KEY + LABELS + FIELDS + m["features"]))
    if not list(p.glob("matrix_*.parquet")) and not (OUT/"matrix_2026.parquet").exists():
        p = KIT / cfg["unit"]
        assert json.loads((p/"bundle_manifest.json").read_text())["config_hash"] == m["config_hash"]
    for f in sorted(p.glob("matrix_*.parquet")):
        dest = OUT / f.name
        if not dest.exists():
            x = pd.read_parquet(f, columns=fields)
            et = x.timestamp.dt.tz_convert(TIME)
            x = x[et.dt.hour.eq(16)].sort_values(KEY, ignore_index=True)
            assert (x.features_asof <= x.timestamp).all() and x.session.max() < "2026-05-15"
            assert not x.duplicated(KEY).any() and x.groupby("timestamp").size().eq(N).all()
            assert (x.timestamp.dt.strftime("%Y-%m-%d") == x.session).all()
            save(x, dest)
            print("extracted", f.name, len(x), flush=True)
    return pd.concat(
        [pd.read_parquet(f) for f in sorted(OUT.glob("matrix_*.parquet"))], ignore_index=True)


def save(d, path):
    assert not path.exists()
    tmp = path.with_suffix(".partial")
    d.to_parquet(tmp, index=False)
    tmp.rename(path)


def pools(d):
    def col(f):
        return d[f].to_numpy().reshape(-1, N)
    v = col("daily_atr_pct")
    mid = (np.abs(rank(v) - .5) <= .25) & np.isfinite(v)
    a, b, c = col("adv20_lag"), col("h_vol_tod"), col("rs_spy_5")
    out = {"liq": membership(a, 250), "mid": membership(np.where(mid, a, np.nan), 250),
           "mix": membership(rank(a)+rank(b)+rank(c), 250)}
    assert all((mask.sum(axis=1) == 250).all() for mask in out.values())
    return out


def read_scores(key):
    fs = sorted(OUT.glob(key + "_[0-9].parquet"))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def stack():
    p, m = manifest(meta.CONFIG)
    data = pd.concat([pd.read_parquet(f, columns=KEY + ["session", "entry_px", "exit_ts_20",
                      "fret_20", *LABELS[:2], *m["own_features"]]) for f in sorted(p.glob("meta_*.parquet"))])
    data = data.sort_values(KEY, ignore_index=True)
    data["exit_session_20"]=data.exit_ts_20.dt.strftime("%F")
    for key, name in (("M", "mom"), ("P", "htf")):
        a = read_scores(key)
        assert data[KEY].equals(a[KEY])
        data[name+"_xs_rank"] = a.groupby("timestamp").score.rank(pct=True).astype("f")
    data["signal_agreement"] = data.mom_xs_rank * data.htf_xs_rank
    return data


def train(frame, cfg, tasks):
    _, m = manifest(cfg)
    days = frame.session.to_numpy()[::N]
    assert (np.diff(pd.to_datetime(days)) > np.timedelta64(0, "D")).all()
    assert frame.session.max() < cfg["data_end"]
    X = np.ascontiguousarray(frame[m["features"]].to_numpy(dtype="f"))
    X[~np.isfinite(X)] = np.nan
    sample = np.flatnonzero((frame.session < "2019-07-01" if cfg is momentum_htf.CONFIG
                            else frame.session < "2020-07-01") & frame.fret_20.notna())
    ix = np.sort(np.random.default_rng(0).choice(sample, min(100000,len(sample)), replace=False))
    screen = common.leak_screen(pd.DataFrame(X[ix],columns=m["features"]),
                                pd.Series(frame.fret_20.to_numpy()[ix]),threshold=.25)
    print("screen",screen["n_checked"], screen["leaks"],screen["counters"], flush=True)
    if screen["leaks"] and cfg is meta.CONFIG:
        assert [row["feature"] for row in screen["leaks"]] == ["treasury_spread_3m10y"]
        from treasury import validate
        validate()
        pre = np.flatnonzero((frame.session < cfg["selection_end"]) & frame.fret_20.notna())
        sub = np.sort(np.random.default_rng(0).choice(pre,100000,replace=False))
        screen = common.leak_screen(pd.DataFrame(X[sub], columns=m["features"]),
                                    pd.Series(frame.fret_20.to_numpy()[sub]),threshold=.25)
        print("whole selection screen",screen["leaks"],screen["counters"],flush=True)
    assert not screen["leaks"] and not screen["counters"]
    params = xsec._params(cfg, "cuda")
    sessions = np.repeat(np.arange(len(days)), N)
    for fold in common.walk_forward_folds(frame.timestamp.iloc[::N], days, **cfg["folds"]):
        for name, label, mask in tasks:
            start = time.monotonic()
            dest = OUT / f"{name}_{fold.k}.parquet"
            if dest.exists():
                continue
            spec = cfg["labels"][label]
            seed = cfg["seeds"][label]
            y = frame[spec["column"]].to_numpy(float)
            tr = np.repeat(fold.train, N) & np.isfinite(y) & mask
            te = np.repeat(fold.test, N)
            assert frame.exit_session_20[tr].dropna().max() < days[fold.test][0]
            if name.endswith("null"):
                count = int(pd.read_parquet(OUT / f"{name[:-4]}_{fold.k}.parquet", columns=["trees"]).trees.iloc[0])
                target = common.shuffle_within(y[tr], sessions[tr], seed+1000+fold.k)
            else:
                info = xsec.early_stopped_trees(X, y, tr, sessions, X.shape[1], params=params,
                       es=cfg["early_stopping"], embargo_sessions=21, seed=seed)
                count = info["n_trees"]
                target = y[tr]
            model = xsec._fit(X[tr], target, params, count, seed)
            assert "cuda" in json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
            model.set_params(device="cpu")
            pred = model.predict_proba(X[te])[:, 1]
            assert np.isfinite(pred).all()
            out = frame.loc[te, KEY].assign(score=pred, trees=count, fold=fold.k)
            save(out, dest)
            print("fit", name, fold.k, tr.sum(), round(target.mean(),5), count, len(out),
                  round(time.monotonic()-start,1), flush=True)
            del model


if __name__ == "__main__":
    mode = sys.argv[1]
    OUT.mkdir(exist_ok=True)
    if mode == "meta":
        train(stack(), meta.CONFIG, [(k,l,True) for k,l in [("Q","meta_L2_20"),("U","meta_L1_20"),
                                                              ("Qnull","meta_L2_20"),("Unull","meta_L1_20")]])
    else:
        d = base_data()
        p = pools(d)
        names = {"base": [""], "narrow": ["liq","mid","mix"], "null": ["null"]}[mode]
        train(d, momentum_htf.CONFIG, [(k+x,label,p[x].ravel() if x in p else True) for x in names
              for k,label in [("M","momentum_L2_20"), ("P","htf_PIV")]])
