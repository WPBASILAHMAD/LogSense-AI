import os

import joblib
import numpy as np

from logs import MODELS

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
NAMES = [
    "Logistic Regression",
    "KNN",
    "Decision Tree",
    "Random Forest",
    "Bagging",
    "Gradient Boosting",
    "Stacking",
    "Voting",
    "ANN",
    "MobileNetV2",
]


def load(i):
    # Models 0 to 7 include preprocessing. Neural models pair a Joblib transformer with Keras weights.
    if i < 8:
        return joblib.load(MODELS / f"{i}.joblib")
    from tensorflow import keras

    return (
        joblib.load(MODELS / f"{i}.joblib"),
        keras.models.load_model(MODELS / f"{i}.keras", compile=False),
    )


def scores(model, x):
    # Use the score for class 1 (anomaly). Disable training behavior such as dropout during prediction.
    if isinstance(model, tuple):
        prep, net = model
        # Bound image memory even for a 2,000-row upload.
        vectors = prep.transform(x)
        return np.concatenate(
            [
                net(vectors[start : start + 16], training=False).numpy().ravel()
                for start in range(0, len(vectors), 16)
            ]
        )
    return model.predict_proba(x)[:, 1]


def predict(model, x, threshold):
    # Apply the threshold chosen on validation data. A score is not a calibrated probability.
    s = scores(model, x)
    if not np.isfinite(s).all():
        raise ValueError("Non-finite model output")
    return s, (s >= threshold).astype(int)
