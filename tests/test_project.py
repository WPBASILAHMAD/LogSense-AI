import json

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from inference import NAMES, load, predict
from logs import (
    COUNTS,
    DATA,
    FIELDS,
    MODELS,
    NUM,
    REPORT,
    ROOT,
    clean,
    features,
    generate,
    parse,
    partitions,
    preprocess,
    upload,
    validate,
)
from monitor import History, simulate

d = pd.read_csv(DATA)
dev, test, folds = partitions(d)
row = d[FIELDS].iloc[0].to_dict()


def test_dataset():
    pd.testing.assert_frame_equal(d, generate())
    assert d.shape == (500, 16)
    assert d.Label.value_counts().to_dict() == {0: 350, 1: 150}
    assert d.Anomaly_Type.value_counts().to_dict() == COUNTS
    assert d.Log_ID.is_unique and d.Log_Message.is_unique
    assert not d[FIELDS].duplicated().any()
    assert (d.Label == (d.Anomaly_Type != "Normal Activity")).all()
    assert (d[NUM] >= 0).all().all()
    assert (d[NUM[2:4]] <= 100).all().all()
    assert d.Status_Code.between(100, 599).all()
    assert (d.Request_Count >= d.Failed_Attempts).all()


def test_split():
    assert len(dev) == 400 and test.Label.sum() == 30 and len(test) == 100
    assert set(dev.Log_ID).isdisjoint(test.Log_ID)
    for train, val in folds:
        assert (
            set(train).isdisjoint(val)
            and len(train) == 320
            and dev.iloc[val].Label.sum() == 24
        )
    assert sorted(np.concatenate([b for a, b in folds])) == list(range(400))


def test_leakage_and_imputation():
    changed = d.assign(
        Log_ID="x", Label=2, Anomaly_Type="anything", IP_Address="10.0.0.1"
    )
    pd.testing.assert_frame_equal(features(d), features(changed))
    broken = dev.head(5).assign(CPU_Usage=-1, Service=None, Log_Message=None)
    assert clean(broken).CPU_Usage.isna().all()
    assert np.isfinite(preprocess().fit(dev, dev.Label).transform(broken)).all()


@pytest.mark.parametrize("i", range(10))
def test_artifact(i):
    meta = json.loads((MODELS / "metadata.json").read_text())
    info = meta["models"][NAMES[i]]
    model = load(i)
    x = dev[FIELDS].head()
    s, p = predict(model, x, info["threshold"])
    np.testing.assert_allclose(s, info["check"], atol=1e-6)
    assert set(p) <= {0, 1} and np.all((0 <= s) & (s <= 1))
    unknown = x.assign(Service="new_service", Log_Level="TRACE", Event_Type="other")
    assert np.isfinite(predict(model, unknown, 0.5)[0]).all()
    np.testing.assert_allclose(predict(load(i), x, 0.5)[0], s, atol=1e-6)


def test_pretraining():
    from tensorflow import keras

    import hashlib

    weights = (
        MODELS / "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96_no_top.h5"
    )
    assert (
        hashlib.sha256(weights.read_bytes()).hexdigest()
        == "8b474d1d1d281884fdbae8a4ff671a6c8edbbb62605cfbf6c7e827424bf91739"
    )
    prep, model = load(9)
    assert prep.transform(dev.head()).shape == (5, 30)
    base = next(layer for layer in model.layers if isinstance(layer, keras.Model))
    assert base.input_shape == (None, 96, 96, 3)
    # Keras can reset the flag on a weightless InputLayer when reloading.
    # Verify the actual parameters as well as the absence of trainable weights.
    original = keras.applications.MobileNetV2(
        include_top=False, input_shape=(96, 96, 3), weights=str(weights)
    )
    for trained, initial in zip(base.layers[:-100], original.layers[:-100], strict=True):
        assert not trained.trainable_weights
        for saved, source in zip(trained.get_weights(), initial.get_weights(), strict=True):
            np.testing.assert_array_equal(saved, source)
    assert any(
        not np.array_equal(trained.kernel.numpy(), initial.kernel.numpy())
        for trained, initial in zip(base.layers[-100:], original.layers[-100:], strict=True)
        if isinstance(trained, keras.layers.Conv2D)
    )
    assert all(
        not layer.trainable
        for layer in base.layers
        if isinstance(layer, keras.layers.BatchNormalization)
    )
    assert any(layer.trainable_weights for layer in base.layers[-100:])
    assert model.output_shape == (None, 1)


def test_classroom_model_set():
    from sklearn.ensemble import GradientBoostingClassifier

    assert NAMES == [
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
    assert isinstance(load(5)[-1], GradientBoostingClassifier)
    assert load(3)[-1].n_estimators == 100 and load(4)[-1].n_estimators == 50
    cv = pd.read_csv(REPORT / "comparison.csv")
    assert set(cv.Model) == set(NAMES)
    assert cv.DefaultF1.between(0, 1).all()


def test_selection():
    cv = pd.read_csv(REPORT / "folds.csv")
    assert len(cv) == 50
    winner = (
        cv.groupby("Model")[["F1", "Recall"]]
        .mean()
        .sort_values(["F1", "Recall"], ascending=False)
        .index[0]
    )
    assert json.loads((MODELS / "metadata.json").read_text())["winner"] == winner


def test_inputs():
    assert parse(json.dumps(row)).iloc[0].to_dict() == row
    assert len(upload(DATA.read_bytes())) == 500
    for bad in [b"", b"a,b\n1,2", b"x" * 5000001, b"\xff"]:
        with pytest.raises(ValueError):
            upload(bad)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        [],
        dict(row, CPU_Usage=101),
        dict(row, Failed_Attempts=-1),
        dict(row, Memory_Usage=None),
        dict(row, Timestamp="invalid"),
        dict(row, IP_Address="invalid"),
        dict(row, Status_Code=610),
        dict(row, Request_Count=0.2),
        dict(row, Log_Message=" "),
    ],
)
def test_invalid(bad):
    with pytest.raises(ValueError):
        parse(json.dumps(bad))


def test_simulation():
    before = DATA.read_bytes()
    assert len(validate(simulate(np.random.default_rng(9)))) == 1
    assert DATA.read_bytes() == before


def test_history(tmp_path):
    path = tmp_path / "test.sqlite"
    a, b = History("alice", path), History("bob", path)
    a.add("Bulk", "ANN", [0.3], [0])
    assert b.read().empty
    b.add("Single", "KNN", [0.7], [1])
    a.clear()
    assert a.read().empty and len(b.read()) == 1
    assert "Log_Message" not in b.read()
    a.db.close()
    b.db.close()


def test_app():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not at.exception and not at.error
    for idx in range(1, 8):
        at.sidebar.radio[0].set_value(at.sidebar.radio[0].options[idx]).run()
        assert not at.exception and not at.error
        if idx == 1:
            at.button[1].click().run()
            at.button[2].click().run()
            assert not at.exception and len(at.session_state["history"].read()) == 1
            next(r for r in at.radio if r.label == "Input").set_value("Manual").run()
            at.button[0].click().run()
            at.button[2].click().run()
            assert not at.exception and len(at.session_state["history"].read()) == 2
        if idx == 5:
            for k in [0, 1, 2, 3, 4]:
                at.button[k].click().run()
                assert not at.exception
            assert not at.session_state["stream"]
        if idx == 6:
            assert len(at.session_state["history"].read()) == 2
            at.button[0].click().run()
            assert not at.exception and at.session_state["history"].read().empty


def test_csv_boundary_and_scoring():
    raw = dev[FIELDS].head(8).to_csv(index=False)
    x = upload(raw.encode())
    s, p = predict(load(6), x, 0.5)
    assert len(p) == len(s) == 8
    for invalid in [
        raw.replace("Timestamp", "Service"),
        raw + "1,2,3\n",
        raw + (raw.splitlines()[1] + "\n") * 2000,
    ]:
        with pytest.raises(ValueError):
            upload(invalid.encode())


def test_thresholds_and_counts():
    saved = pd.read_csv(REPORT / "test.csv", index_col=0)
    raw = pd.read_csv(REPORT / "scores.csv")
    meta = json.loads((MODELS / "metadata.json").read_text())
    assert set(raw.Log_ID) == set(test.Log_ID)
    for name, r in saved.iterrows():
        t = meta["models"][name]["threshold"]
        assert r.TN + r.FP == 70 and r.FN + r.TP == 30
        assert ((raw[name] >= t) & raw.Label.eq(1)).sum() == r.TP
        assert r.F1 == pytest.approx(2 * r.TP / (2 * r.TP + r.FP + r.FN))
