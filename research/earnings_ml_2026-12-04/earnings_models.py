"""Standalone earnings models for the Colab kit. Predictor lists are explicit."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

try:
    from management_reasons import REASON_FEATURES, management_reasons, reason_features
except ModuleNotFoundError:
    from signals.events.forward_guidance.features.management_reasons import REASON_FEATURES, management_reasons, reason_features

SEED = 20261204
PRIOR = ["prior_ret_5", "prior_ret_20", "prior_vol_20", "prior_log_dollar_volume"]
OPEN = ["open_gap", "open_gap_xs", "spy_gap"]
CLOSE = ["reaction_pct", "reaction_vs_spy_pp", "reaction_vol_units", "intraday_xs"]
GUIDANCE = [f"guidance_{period}_{action}" for period in ("quarter", "full_year")
            for action in ("raised", "lowered", "reaffirmed", "withdrawn")]
GUIDANCE_REVISIONS = ["guidance_eps_delta_pct", "guidance_revenue_millions_delta_pct"]
WINDOWS = {"train": ("2018-01-01", "2023-01-01"), "validation": ("2023-01-01", "2024-01-01"),
           "holdout": ("2024-01-01", "2026-01-01")}


@dataclass(frozen=True)
class Task:
    name: str
    cutoff: str
    label: str
    features: tuple[str, ...]
    horizon: int | None = None


TASKS = (
    Task("preopen_gap", "open_at", "open_gap_xs", tuple(PRIOR)),
    Task("open_selloff_to_close", "open_at", "intraday_xs", tuple(PRIOR + OPEN)),
    *(Task(f"close_recovery_{h}d", "reaction_at", f"outcome_recovered_by_{h}d", tuple(PRIOR + OPEN + CLOSE), h)
      for h in (5, 20, 63)),
)


def join_transcripts(panel: pd.DataFrame, transcripts: pd.DataFrame) -> pd.DataFrame:
    """Require the timezone-aware publication/first-observed timestamp of these exact text bytes."""
    columns = ["ticker", "report_ts", "transcript_available_at", "transcript_text"]
    t = transcripts[columns].copy()
    for column in ("report_ts", "transcript_available_at"):
        if not isinstance(t[column].dtype, pd.DatetimeTZDtype):
            raise ValueError(f"{column} must be a timezone-aware timestamp column in transcripts.parquet")
        t[column] = t[column].dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    if t[["ticker", "report_ts", "transcript_available_at"]].isna().any().any():
        raise ValueError("Transcript provenance is incomplete")
    if t.transcript_available_at.lt(t.report_ts).any():
        raise ValueError("Transcript availability precedes the matched report")
    t["transcript_text"] = t.transcript_text.fillna("").str.strip()
    flags = pd.DataFrame([reason_features(management_reasons(text)) for text in t.transcript_text],
                         index=t.index, columns=REASON_FEATURES).add_prefix("transcript_")
    t = t.join(flags)
    return panel.merge(t, on=["ticker", "report_ts"], how="left", validate="one_to_one")


def task_rows(panel: pd.DataFrame, task: Task, transcripts: bool = False) -> pd.DataFrame:
    cutoff = panel[task.cutoff]
    eligible = panel.release_available_at.lt(cutoff) & panel.report_ts.lt(cutoff) & panel[task.label].notna()
    if task.horizon:
        eligible &= panel.reaction_pct.le(-5) & panel.outcome_sessions_observed.ge(task.horizon)
    if task.name == "open_selloff_to_close":
        eligible &= panel.open_gap.le(-0.05)
    if transcripts:
        eligible &= panel.transcript_available_at.lt(cutoff) & panel.transcript_text.fillna("").ne("")
    rows = panel.loc[eligible].copy()
    rows["target"] = rows[task.label].gt(0).astype("int8")
    rows["label_end"] = rows[f"label_end_{task.horizon}d"] if task.horizon else rows.reaction_session
    return rows


def split_rows(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Keep each target window fully within its chronological split."""
    return {name: rows.loc[rows.reaction_session.ge(start) & rows.reaction_session.lt(stop)
                           & rows.label_end.lt(stop)].copy()
            for name, (start, stop) in WINDOWS.items()}


def xgb_classifier(device: str, n_estimators: int = 220):
    from xgboost import XGBClassifier

    return XGBClassifier(device=device, tree_method="hist", max_depth=3, min_child_weight=12,
                         n_estimators=n_estimators, learning_rate=0.04, subsample=0.85,
                         colsample_bytree=0.8, reg_lambda=4, objective="binary:logistic",
                         eval_metric="logloss", random_state=SEED, n_jobs=2)


def require_device(estimator, device: str | None) -> None:
    if device == "cuda":
        actual = json.loads(estimator.get_booster().save_config())["learner"]["generic_param"]["device"]
        if not actual.startswith("cuda"):
            raise RuntimeError(f"XGBoost trained on {actual}. Select a GPU runtime in Colab and rerun.")


def verify_cuda() -> None:
    """Train a tiny booster and verify the actual device before starting the full job."""
    estimator = xgb_classifier("cuda", n_estimators=1)
    estimator.fit(np.arange(16, dtype=np.float32).reshape(-1, 1), np.tile([0, 1], 8))
    require_device(estimator, "cuda")


def preserve_numeric_zeros(values: np.ndarray) -> csr_matrix:
    """Give tree models the same numeric zero values in sparse and dense feature arms."""
    rows, cols = values.shape
    return csr_matrix((values.astype(np.float32).ravel(), np.tile(np.arange(cols), rows),
                       np.arange(rows + 1) * cols), shape=(rows, cols))


def model(task: Task, arm: str, guidance_revisions: list[str], reason_columns: list[str],
          transcript_reason_columns: list[str], device: str | None):
    numeric = list(task.features) + (GUIDANCE + guidance_revisions if arm != "price" else [])
    if arm in {"management_reasons", "release_text", "transcripts"}:
        numeric.extend(reason_columns)
    if arm == "transcripts":
        numeric.extend(transcript_reason_columns)
    numeric_steps = [SimpleImputer(strategy="median", add_indicator=True), StandardScaler()]
    if device:
        numeric_steps.append(FunctionTransformer(preserve_numeric_zeros))
    columns = [
        ("numeric", make_pipeline(*numeric_steps), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore", dtype=np.float32),
         ["timing"] if arm == "price" else ["timing", "guidance_direction"]),
    ]
    if arm in {"release_text", "transcripts"}:
        columns.append(("release", TfidfVectorizer(min_df=5, ngram_range=(1, 2), max_features=15_000,
                                                  dtype=np.float32), "release_text"))
    if arm == "transcripts":
        columns.append(("transcript", TfidfVectorizer(min_df=5, ngram_range=(1, 2), max_features=15_000,
                                                     dtype=np.float32), "transcript_text"))
    estimator = (xgb_classifier(device) if device else LogisticRegression(C=0.3, max_iter=500, random_state=SEED))
    return make_pipeline(ColumnTransformer(columns, sparse_threshold=1.0 if device else 0.3), estimator)


def loss_improvement(target: pd.Series, old: np.ndarray, new: np.ndarray,
                     dates: pd.Series) -> tuple[float, float, float, float]:
    """Paired quarterly block bootstrap of per-event log loss, with an approximate 80% MDE."""
    y = target.to_numpy()
    old_prob = np.clip(np.where(y, old, 1 - old), 1e-12, 1)
    new_prob = np.clip(np.where(y, new, 1 - new), 1e-12, 1)
    gain = np.log(new_prob) - np.log(old_prob)
    blocks = pd.Series(gain).groupby(dates.dt.to_period("Q").to_numpy()).agg(["sum", "size"])
    if len(blocks) < 5:
        return float(gain.mean()), np.nan, np.nan, np.nan
    samples = np.random.default_rng(SEED).integers(0, len(blocks), size=(2000, len(blocks)))
    draws = blocks["sum"].to_numpy()[samples].sum(axis=1) / blocks["size"].to_numpy()[samples].sum(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(gain.mean()), float(low), float(high), float(2.8 * draws.std(ddof=1))


def evaluate_task(task: Task, splits: dict[str, pd.DataFrame], arms: tuple[str, ...], cohort: str,
                  device: str | None, model_dir: Path | None) -> list[dict]:
    train = splits["train"]
    revisions = [col for col in GUIDANCE_REVISIONS if train[col].count() >= 50]
    # Rare duration tags are kept for evidence review but need support before model fitting.
    reasons = [name for name in REASON_FEATURES if train[name].sum() >= 20]
    transcript_reasons = [name for base in REASON_FEATURES if (name := f"transcript_{base}") in train
                          and train[name].sum() >= 20]
    fitted = {}
    for arm in arms:
        pipeline = model(task, arm, revisions, reasons, transcript_reasons, device).fit(train, train.target)
        require_device(pipeline.steps[-1][1], device)
        fitted[arm] = pipeline
        if model_dir is not None:
            from joblib import dump

            dump(pipeline, model_dir / f"{task.name}_{cohort}_{arm}.joblib", compress=3)
    results = []
    for split in ("validation", "holdout"):
        sample = splits[split]
        target = sample.target
        guesses = {"base_rate": np.repeat(train.target.mean(), len(sample))}
        guesses.update({arm: pipeline.predict_proba(sample)[:, 1] for arm, pipeline in fitted.items()})
        prior = {"base_rate": "base_rate", "price": "base_rate", "guidance": "price",
                 "management_reasons": "guidance", "release_text": "management_reasons", "transcripts": "release_text"}
        for arm, p in guesses.items():
            baseline = prior[arm] if prior[arm] in guesses else "base_rate"
            gain, low, high, mde = loss_improvement(target, guesses[baseline], p, sample.reaction_session)
            results.append(dict(task=task.name, cohort=cohort, split=split, arm=arm, baseline=baseline,
                                engine="xgboost" if device else "logistic", device=device or "cpu",
                                n_train=len(train), n=len(sample), positive_rate=target.mean(),
                                fitted_guidance_revisions=",".join(revisions) if arm not in {"base_rate", "price"} else "",
                                fitted_reasons=",".join(reasons) if arm in {"management_reasons", "release_text", "transcripts"} else "",
                                roc_auc=roc_auc_score(target, p), average_precision=average_precision_score(target, p),
                                brier=brier_score_loss(target, p), log_loss=log_loss(target, p),
                                logloss_gain=gain, gain_low=low, gain_high=high, gain_mde=mde))
    return results


def run(panel: pd.DataFrame, transcript_path: Path | None = None, *, device: str | None = None,
        model_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if device not in {None, "cpu", "cuda"}:
        raise ValueError("device must be cpu or cuda for XGBoost, or None for the logistic model")
    if model_dir is not None:
        model_dir.mkdir(parents=True, exist_ok=True)
    if transcript_path is not None:
        panel = join_transcripts(panel, pd.read_parquet(transcript_path))
    results, coverage = [], []
    arms = ("price", "guidance", "management_reasons", "release_text")
    for task in TASKS:
        cohorts = {"release": (task_rows(panel, task), arms)}
        if transcript_path is not None:
            cohorts["timestamped_transcripts"] = (task_rows(panel, task, transcripts=True),
                                                  (*arms, "transcripts"))
        for cohort, (rows, cohort_arms) in cohorts.items():
            splits = split_rows(rows)
            ready = all(min(s.target.value_counts().reindex([0, 1], fill_value=0)) >= 10 for s in splits.values())
            coverage.append(dict(task=task.name, cohort=cohort, ready=ready,
                                 **{key: len(s) for key, s in splits.items()}))
            if ready:
                results.extend(evaluate_task(task, splits, cohort_arms, cohort, device, model_dir))
    return pd.DataFrame(results), pd.DataFrame(coverage)
