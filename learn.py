"""Outer scores evaluate the whole procedure including inner selection."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    BaggingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from inference import NAMES, predict, scores
from logs import FIELDS, MODELS, preprocess


def classical(i, j):
    # i selects the algorithm and j selects one of two small parameter settings.
    lr = LogisticRegression(C=[0.3, 1][j], max_iter=500, random_state=42)
    knn = KNeighborsClassifier(
        n_neighbors=[5, 11][j], weights="distance", algorithm="kd_tree"
    )
    tree = DecisionTreeClassifier(
        max_depth=[4, 7][j], min_samples_leaf=4, random_state=42
    )
    forest = RandomForestClassifier(
        n_estimators=100, max_depth=[6, None][j], min_samples_leaf=2, random_state=42
    )
    if i == 6:
        bases = [
            (key, make_pipeline(preprocess(), m))
            for key, m in zip(["lr", "knn", "dt"], [lr, knn, tree])
        ]
        return StackingClassifier(
            bases,
            final_estimator=LogisticRegression(random_state=42),
            cv=StratifiedKFold(3, shuffle=True, random_state=42),
            stack_method="predict_proba",
        )
    models = [
        lr,
        knn,
        tree,
        forest,
        BaggingClassifier(estimator=tree, n_estimators=50, random_state=42),
        GradientBoostingClassifier(
            max_depth=j + 1,
            n_estimators=80,
            learning_rate=0.1,
            random_state=42,
        ),
        None,
        VotingClassifier([("lr", lr), ("knn", knn), ("rf", forest)], voting="soft"),
    ]
    return make_pipeline(preprocess(), models[i])


def neural(i, a, b, folder):
    # Fit preprocessing on a only. The separate b partition guides stopping and threshold choice.
    import tensorflow as tf
    from tensorflow import keras as k

    k.backend.clear_session()
    k.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    if i == 9:
        from sklearn.preprocessing import MinMaxScaler

        prep = make_pipeline(preprocess(30), MinMaxScaler(clip=True))
    else:
        prep = preprocess()
    x = prep.fit_transform(a[FIELDS], a.Label).astype("float32")
    v = prep.transform(b[FIELDS]).astype("float32")
    y, z = a.Label.to_numpy("float32"), b.Label.to_numpy("float32")

    def batches(u, t, shuffle=False):
        ds = tf.data.Dataset.from_tensor_slices((u, t))
        if shuffle:
            ds = ds.shuffle(len(u), seed=42)
        opts = tf.data.Options()
        opts.threading.private_threadpool_size = 1
        return ds.batch(16).with_options(opts)

    dense = k.layers.Dense
    start = k.Input((x.shape[1],))
    hist = {}
    if i == 8:
        h = dense(32, activation="relu")(start)
        h = k.layers.Dropout(0.2)(h)
        h = dense(16, activation="relu")(h)
    else:
        # Place 30 measurements and six padding cells into a tiny grayscale image.
        cells = k.layers.Reshape((30, 1))(start)
        padded = k.layers.ZeroPadding1D((0, 6))(cells)
        gray = k.layers.Reshape((6, 6, 1))(padded)
        rgb = k.layers.Concatenate()([gray, gray, gray])
        pixels = k.layers.Resizing(96, 96, interpolation="nearest")(rgb)
        pixels = k.layers.Rescaling(2, offset=-1)(pixels)
        # Use the official ImageNet backbone without its photo classifier.
        weights = (
            MODELS / "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96_no_top.h5"
        )
        base = k.applications.MobileNetV2(
            input_shape=(96, 96, 3), include_top=False, weights=str(weights)
        )
        for index, layer in enumerate(base.layers):
            # Preserve batch statistics because our training batches are small.
            layer.trainable = index >= len(base.layers) - 100 and not isinstance(
                layer, k.layers.BatchNormalization
            )
        h = k.layers.GlobalAveragePooling2D()(base(pixels, training=False))
    net = k.Model(start, dense(1, activation="sigmoid")(h))
    net.compile(
        run_eagerly=i == 9,  # Avoid building a large gradient graph on CPU laptops.
        optimizer=k.optimizers.Adam(learning_rate=0.001 if i == 8 else 0.0001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    stop = k.callbacks.EarlyStopping(
        patience=6 if i == 8 else 2, monitor="val_loss", restore_best_weights=True
    )
    hist.update(
        net.fit(
            batches(x, y, True),
            validation_data=batches(v, z),
            epochs=50 if i == 8 else 4,
            callbacks=[stop],
            verbose=0,
        ).history
    )
    return (prep, net), hist


def fit(i, d, folder):
    # Tune in an inner split so the outer validation fold remains unseen.
    a, b = train_test_split(d, test_size=0.2, random_state=42, stratify=d.Label)
    candidates = []
    for j in range(2 if i < 8 else 1):
        if i < 8:
            model, hist = classical(i, j).fit(a[FIELDS], a.Label), {}
        else:
            model, hist = neural(i, a, b, folder)
        s = scores(model, b[FIELDS])
        for t in [0.5, 0.4, 0.3, 0.6, 0.2, 0.7]:
            candidates.append(
                (f1_score(b.Label, s >= t), recall_score(b.Label, s >= t), t, j, model)
            )
    _, _, t, j, model = max(candidates, key=lambda row: row[:2])
    if i < 8:
        model = classical(i, j).fit(d[FIELDS], d.Label)
    return model, t, j, hist


def evaluate(model, t, d, elapsed):
    # Count a positive prediction on a normal event as a false alarm, and a negative on an anomaly as a miss.
    start = perf_counter()
    s, p = predict(model, d[FIELDS], t)
    ms = (perf_counter() - start) * 1000
    y = d.Label
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel().tolist()
    metrics = {
        "Accuracy": accuracy_score(y, p),
        "Precision": precision_score(y, p, zero_division=0),
        "Recall": recall_score(y, p),
        "F1": f1_score(y, p),
        "AUC": roc_auc_score(y, s),
        "AP": average_precision_score(y, s),
        "FPR": fp / (fp + tn),
        "FNR": fn / (fn + tp),
        "Train_s": elapsed,
        "Predict_ms": ms,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
    }
    return (
        metrics,
        classification_report(y, p, output_dict=True, zero_division=0),
        s.tolist(),
    )


def cross_validate(dev, folds, indices):
    # Rebuild each model, including MobileNetV2, on the same outer partitions.
    rows = []
    with TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        for i in indices:
            print("Validating", NAMES[i], flush=True)
            for n, (train, val) in enumerate(folds, 1):
                start = perf_counter()
                m, t, j, _ = fit(i, dev.iloc[train], Path(tmp))
                metrics, detail, raw = evaluate(
                    m, t, dev.iloc[val], perf_counter() - start
                )
                # Compare decisions on the same outer scores before threshold tuning.
                before = [score >= 0.5 for score in raw]
                actual = dev.iloc[val].Label
                metrics.update(
                    DefaultF1=f1_score(actual, before),
                    DefaultPrecision=precision_score(actual, before, zero_division=0),
                    DefaultRecall=recall_score(actual, before),
                    DefaultAccuracy=accuracy_score(actual, before),
                )
                print(NAMES[i], n, metrics["F1"], flush=True)
                del m
                rows.append(
                    dict(
                        Model=NAMES[i],
                        Fold=n,
                        Threshold=t,
                        Variant=j,
                        Report=detail,
                        **metrics,
                    )
                )
    return pd.DataFrame(rows)


def summarize(rows):
    # Rank by average anomaly F1, using recall only when the F1 values tie.
    cols = list(rows.columns[5:])
    g = rows.groupby("Model", sort=False)[cols]
    return (
        g.mean()
        .join(g.std().add_suffix("_sd"))
        .sort_values(["F1", "Recall"], ascending=False)
    )


def freeze(dev, ranking):
    # Save each fitted model and its threshold before looking at any test outcomes.
    MODELS.mkdir(exist_ok=True)
    meta = {"winner": ranking.index[0], "models": {}}
    with threadpool_limits(limits=1):
        for i, name in enumerate(NAMES):
            print("Freezing", name, flush=True)
            start = perf_counter()
            model, t, j, hist = fit(i, dev, MODELS)
            elapsed = perf_counter() - start
            joblib.dump(
                model if i < 8 else model[0], MODELS / f"{i}.joblib", compress=3
            )
            if i >= 8:
                model[1].save(MODELS / f"{i}.keras")
            meta["models"][name] = {
                "index": i,
                "threshold": t,
                "variant": j,
                "history": hist,
                "seconds": elapsed,
                "check": scores(model, dev.iloc[:5][FIELDS]).tolist(),
            }
    return meta
