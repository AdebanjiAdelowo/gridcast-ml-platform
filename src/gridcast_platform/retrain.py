"""Automated retraining: decide when to retrain, then promote only a challenger that beats the champion.

Registry aliases carry the deployment state:

* ``@candidate``: the latest model that passed the baseline gate;
* ``@champion``: the model that serving should run. It moves only through
  ``promote_if_better`` (or an explicit ``rollback``), and every decision is
  recorded as tags on the model versions.
"""

from __future__ import annotations

import tempfile
from dataclasses import asdict, dataclass, field

import pandas as pd

from gridcast_platform.model import DirectForecaster, score
from gridcast_platform.monitoring.drift import DriftResult

CHAMPION = "champion"
CANDIDATE = "candidate"


@dataclass
class RetrainPolicy:
    max_model_age_days: int = 30  # scheduled refresh even without drift
    max_mae_degradation: float = 0.25  # live MAE may exceed the offline backtest MAE by at most 25 %
    min_live_forecasts: int = 24 * 24  # one day of hourly requests x 24 horizons before trusting live MAE
    # Off by default: on hourly grid data, week-long weather regimes move the monitored features as
    # much as a real 15 % baseload shift (measured, see README), so input drift alone is too noisy to
    # retrain on. It is still reported and alerted as a warning.
    retrain_on_drift: bool = False


@dataclass
class Decision:
    retrain: bool
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def decide(
    drift: DriftResult | None,
    accuracy: dict | None,
    model_metadata: dict,
    now: pd.Timestamp,
    policy: RetrainPolicy | None = None,
) -> Decision:
    policy = policy or RetrainPolicy()
    reasons, warnings = [], []
    if drift is not None and drift.dataset_drift:
        drifted = sorted(c for c, v in drift.columns.items() if v["drifted"])
        msg = f"data drift in {len(drifted)}/{len(drift.columns)} features: {', '.join(drifted)}"
        (reasons if policy.retrain_on_drift else warnings).append(msg)
    offline_mae = (model_metadata.get("metrics") or {}).get("mae")
    if accuracy and accuracy.get("n", 0) >= policy.min_live_forecasts and offline_mae:
        ratio = accuracy["mae"] / offline_mae
        if ratio > 1 + policy.max_mae_degradation:
            reasons.append(
                f"live MAE {accuracy['mae']:.0f} MW is {ratio:.2f}x the backtest MAE {offline_mae:.0f}"
            )
    train_end = model_metadata.get("train_end")
    if train_end:
        age = (now - pd.Timestamp(train_end)) / pd.Timedelta(days=1)
        if age > policy.max_model_age_days:
            reasons.append(f"model data is {age:.0f} days old (limit {policy.max_model_age_days})")
    return Decision(bool(reasons), reasons, warnings)


@dataclass
class Promotion:
    promoted: bool
    candidate_version: str
    champion_version: str | None
    candidate_mae: float
    champion_mae: float | None
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


def _load_version(model_name: str, version: str, tracking_uri: str) -> DirectForecaster:
    from gridcast_platform.train import export_registered

    with tempfile.TemporaryDirectory() as tmp:
        return DirectForecaster.load(export_registered(f"models:/{model_name}/{version}", tmp, tracking_uri))


def promote_if_better(
    model_name: str,
    candidate_version: str,
    df: pd.DataFrame,
    eval_days: int,
    tracking_uri: str,
    min_improvement: float = 0.0,
) -> Promotion:
    """Champion/challenger on the same recent window that neither model trained on.

    The candidate becomes ``@champion`` if there is no champion yet, or if its MAE
    is at least ``min_improvement`` (relative) better than the champion's.
    """
    import mlflow

    client = mlflow.MlflowClient(tracking_uri)
    try:
        champion_version = str(client.get_model_version_by_alias(model_name, CHAMPION).version)
    except mlflow.exceptions.MlflowException:
        champion_version = None

    candidate = _load_version(model_name, candidate_version, tracking_uri)
    start = df.index[-1] - pd.Timedelta(days=eval_days)
    cand_end = pd.Timestamp(candidate.metadata["train_end"])
    if cand_end >= start:
        raise ValueError(f"Candidate trained until {cand_end}, inside the comparison window from {start}")
    origins = df.index[(df.index > start) & (df.index <= df.index[-1] - pd.Timedelta(hours=24))]
    cand_mae = score(candidate.predict_frame(df, origins), df)["mae"]

    champ_mae = None
    if champion_version is None:
        promoted, reason = True, "no champion yet"
    elif champion_version == str(candidate_version):
        promoted, reason = False, "candidate is already champion"
    else:
        champion = _load_version(model_name, champion_version, tracking_uri)
        champ_mae = score(champion.predict_frame(df, origins), df)["mae"]
        promoted = cand_mae <= champ_mae * (1 - min_improvement)
        reason = (
            f"challenger MAE {cand_mae:.0f} vs champion {champ_mae:.0f} MW over the last {eval_days} days"
        )

    tags = {
        "challenger_mae": f"{cand_mae:.1f}",
        "compared_with": champion_version or "none",
        "promotion": "promoted" if promoted else "rejected",
        "promotion_reason": reason,
    }
    for k, v in tags.items():
        client.set_model_version_tag(model_name, str(candidate_version), k, v)
    if promoted:
        client.set_registered_model_alias(model_name, CHAMPION, str(candidate_version))
        if champion_version:
            client.set_model_version_tag(model_name, champion_version, "replaced_by", str(candidate_version))
    return Promotion(promoted, str(candidate_version), champion_version, cand_mae, champ_mae, reason)


def rollback(model_name: str, version: str, tracking_uri: str) -> str | None:
    """Point ``@champion`` back at ``version``; returns the version it replaced."""
    import mlflow

    client = mlflow.MlflowClient(tracking_uri)
    client.get_model_version(model_name, str(version))  # raises if it does not exist
    try:
        previous = str(client.get_model_version_by_alias(model_name, CHAMPION).version)
    except mlflow.exceptions.MlflowException:
        previous = None
    client.set_registered_model_alias(model_name, CHAMPION, str(version))
    client.set_model_version_tag(model_name, str(version), "rollback_from", previous or "none")
    return previous
