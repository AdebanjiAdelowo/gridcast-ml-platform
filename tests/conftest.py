"""Shared fixtures. Everything is offline, CPU-only and seeded."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("GRIDCAST_JOBS", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from gridcast_platform.data import synthetic_demand  # noqa: E402
from gridcast_platform.model import DirectForecaster, LGBMParams  # noqa: E402

FAST = LGBMParams(n_estimators=80, num_leaves=15, learning_rate=0.1, n_jobs=1)


@pytest.fixture(scope="session")
def demand():
    return synthetic_demand(days=70, seed=7)


@pytest.fixture(scope="session")
def fitted(demand):
    return DirectForecaster(FAST).fit(demand.iloc[: -24 * 14])
