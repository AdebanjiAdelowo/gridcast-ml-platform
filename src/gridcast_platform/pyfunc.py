"""MLflow pyfunc wrapper so the registered model can be served by any MLflow-compatible runtime
(``mlflow models serve``, Vertex AI custom container, KServe MLServer) and not only by our FastAPI app."""

from __future__ import annotations

import mlflow.pyfunc
import pandas as pd

from gridcast_platform.features import MIN_HISTORY
from gridcast_platform.model import DirectForecaster


class GridcastPyfunc(mlflow.pyfunc.PythonModel):
    """Input: a frame with ``timestamp`` (UTC, hour ending) and ``demand``, oldest first.
    Output: 24 rows with ``h``, ``target_time`` and ``yhat`` in MW."""

    def load_context(self, context):
        self.model = DirectForecaster.load(context.artifacts["bundle"])

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        history = model_input.copy()
        history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True)
        history = history.set_index("timestamp").sort_index()
        out = self.model.predict_next(history)
        out["target_time"] = out["target_time"].astype(str)
        return out


def example_input() -> pd.DataFrame:
    from gridcast_platform.data import synthetic_demand

    df = synthetic_demand(days=14).iloc[-MIN_HISTORY:]
    return pd.DataFrame({"timestamp": df.index.astype(str), "demand": df["demand"].to_numpy()})
