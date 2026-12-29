import json
import uuid
from importlib.util import find_spec

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from inference import NAMES, load, predict
from logs import DATA, FIELDS, MODELS, NUM, REPORT, ROOT, clean, parse, upload
from monitor import History, explain, simulate

st.set_page_config(
    page_title="LogSense AI", page_icon=":material/monitor_heart:", layout="wide"
)
ss = st.session_state
CYAN = "#34cafa"
GREEN = "#32d5a3"
RED = "#ff6177"
colors = {"Anomaly": RED, "Normal": GREEN}
pages = [
    "Dashboard",
    "Single Log Detector",
    "Bulk Log Analysis",
    "Dataset Explorer",
    "Model Comparison",
    "Live Simulation",
    "History",
    "About Project",
]
st.sidebar.title(":material/monitor_heart: LogSense AI")
st.sidebar.caption("LOG ANOMALY DETECTION")
page = st.sidebar.radio("Workspace", pages, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption("Academic prototype  ·  Synthetic training data")
st.title(page)
lite = find_spec("tensorflow") is None
available = NAMES[:8] if lite else NAMES
required = [
    DATA,
    MODELS / "metadata.json",
    REPORT / "reference.json",
    *[REPORT / f"{k}.csv" for k in ["comparison", "scores", "test"]],
    *[MODELS / f"{i}.joblib" for i in range(len(available))],
]
if not lite:
    required.extend(MODELS / f"{i}.keras" for i in [8, 9])
if any(not f.exists() for f in required):
    st.error(
        "Missing data, reports or models. Install dev.txt and run python train_all.py from the project folder."
    )
    st.stop()
meta = json.loads((MODELS / "metadata.json").read_text())
cv = pd.read_csv(REPORT / "comparison.csv", index_col=0)
test = pd.read_csv(REPORT / "test.csv", index_col=0)
best = meta["winner"]
d = pd.read_csv(DATA)
if lite:
    st.sidebar.warning(
        "Lightweight mode · Neural inference unavailable. Install requirements.txt for all models."
    )
if "history" not in ss:
    ss.history = History(uuid.uuid4().hex)
if page != "Live Simulation" and ss.get("running"):
    ss.running = False


@st.cache_resource(max_entries=10)
def cached(i, version):
    # The metadata timestamp changes after retraining, which invalidates cached models.
    return load(i)


def choose():
    # The validation ranking puts the best available model first in the selector.
    names = [n for n in cv.index if n in available]
    return st.selectbox("Detection model", names)


def analyze(x, name, source=None):
    # Single, CSV and simulated inputs use the same scorer. Only user requests write history.
    info = meta["models"][name]
    try:
        model = cached(info["index"], (MODELS / "metadata.json").stat().st_mtime_ns)
        s, p = predict(model, x, info["threshold"])
    except (ValueError, TypeError, RuntimeError, ImportError, OSError, EOFError) as err:
        st.error(
            f"Prediction failed. Check dependency versions and run python train_all.py if needed. {err}"
        )
        st.stop()
    if source:
        ss.history.add(source, name, s, p)
    return x.assign(Model=name, Score=s, Prediction=np.where(p, "Anomaly", "Normal"))


def download(label, x, key):
    # Prepare a separate copy so spreadsheet escaping cannot change the model inputs.
    # Quote potentially active spreadsheet cells in user exports.
    out = x.copy()
    for c in out.select_dtypes(include="object"):
        out[c] = out[c].map(
            lambda v: (
                "'" + v
                if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                else v
            )
        )
    st.download_button(
        label,
        out.to_csv(index=False).encode(),
        key + ".csv",
        "text/csv",
        key="download_" + key,
    )


def cards(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.metric(label, value, border=True)


def totals(x):
    n = len(x)
    a = int((x.Prediction == "Anomaly").sum())
    cards(
        [
            ("Analyzed", n),
            (":green[Normal]", n - a),
            (":red[Anomalous]", a),
            ("Anomaly rate", f"{a / n:.1%}" if n else "—"),
        ]
    )


def chart(fig, title, height=320):
    fig.update_layout(
        title=title,
        height=height,
        margin={"l": 12, "r": 12, "t": 55, "b": 12},
        legend={"orientation": "h", "title_text": ""},
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)


def activity(x, time, freq):
    # Group timestamps into intervals before drawing the timeline.
    daily = x.assign(
        Period=pd.to_datetime(x[time], utc=True, format="mixed").dt.floor(freq)
    )
    counts = daily.groupby(["Period", "Prediction"]).size().reset_index(name="Logs")
    left, right = st.columns([2, 1])
    with left:
        chart(
            px.bar(
                counts,
                x="Period",
                y="Logs",
                color="Prediction",
                color_discrete_map=colors,
            ),
            "Activity timeline · UTC",
        )
    with right:
        chart(
            px.pie(
                x,
                names="Prediction",
                color="Prediction",
                color_discrete_map=colors,
                hole=0.66,
            ),
            "Class distribution",
        )


def filtered(x):
    f = st.selectbox("Show results", ["All", "Anomaly", "Normal"])
    return x if f == "All" else x[x.Prediction == f]


def table(x):
    st.dataframe(x, hide_index=True, use_container_width=True)


def sample(label):
    return d[d.Label == label][FIELDS].iloc[0].to_dict()


if page == pages[0]:
    st.caption("YOUR SESSION   /   Single and bulk predictions")
    h = ss.history.read()
    totals(h)
    st.info(
        f"**{best}**   ·   Selected by five-fold validation   ·   Mean F1 **{cv.loc[best, 'F1']:.3f}**   ·   Held-out F1 **{test.loc[best, 'F1']:.3f}**"
    )
    if len(h):
        activity(h, "Time", "min")
    st.subheader("Recent predictions")
    if len(h):
        table(h.head(8))
    else:
        st.caption(
            "No predictions yet. Analyze a single log or upload a CSV to populate this view."
        )
    st.divider()
    st.subheader("Synthetic dataset")
    st.caption(
        f"{len(d)} labeled records  ·  {sum(d.Label == 0)} normal  ·  {d.Label.sum()} anomalous  ·  {d.Label.mean():.0%} anomaly rate"
    )
    activity(
        d.assign(Prediction=d.Label.map({0: "Normal", 1: "Anomaly"})), "Timestamp", "D"
    )

elif page == pages[1]:
    name = choose()
    mode = st.radio("Input", ["Structured JSON", "Manual"], horizontal=True)
    if "example" not in ss:
        ss.example = sample(0)
    for k, col in enumerate(st.columns(2)):
        if col.button(
            ["Load normal sample", "Load anomalous sample"][k], use_container_width=True
        ):
            ss.example = sample(k)
            ss.raw = json.dumps(ss.example, indent=2)
            for f, v in ss.example.items():
                ss["field" + f] = str(v)
    st.caption(
        "Supply all 13 fields. Use ISO time, counts per minute, CPU and memory in %, latency in ms and transfer in MB."
    )
    if mode == "Structured JSON":
        if "raw" not in ss:
            ss.raw = json.dumps(ss.example, indent=2)
        raw = st.text_area("Log event", height=330, key="raw")
    else:
        cols = st.columns(2)
        values = {}
        for j, f in enumerate(FIELDS):
            if "field" + f not in ss:
                ss["field" + f] = str(ss.example[f])
            values[f] = cols[j % 2].text_input(f, key="field" + f)
        raw = json.dumps(values)
    if st.button("Analyze log", type="primary"):
        try:
            x = parse(raw)
            row = analyze(x, name, "Single").iloc[0]
            flag = row.Prediction == "Anomaly"
            (st.error if flag else st.success)(f"{row.Prediction} · {name}")
            severity, hits = explain(clean(x).iloc[0], flag)
            cards(
                [
                    ("Model score", f"{row.Score:.4f}"),
                    ("Decision threshold", meta["models"][name]["threshold"]),
                    ("Rule severity", severity),
                ]
            )
            st.caption(
                "Scores are uncalibrated. Possible categories below use independent rules, not model outputs."
            )
            for label, action in hits:
                st.warning(f"{label} · {action}")
            if not hits:
                st.write(
                    "No indicator crossed a review threshold. Compare with nearby events."
                )
        except (ValueError, TypeError, OverflowError) as e:
            st.error(str(e))

elif page == pages[2]:
    name = choose()
    download("Download template", d[FIELDS].head(2), "template")
    file = st.file_uploader("CSV · up to 5 MB and 2,000 rows", type="csv")
    if file:
        try:
            x = upload(file.getvalue())
            if st.button("Analyze batch", type="primary"):
                ss.batch = (file.file_id, name, analyze(x, name, "Bulk"))
            if ss.get("batch", ())[:2] == (file.file_id, name):
                result = ss.batch[2]
                totals(result)
                shown = filtered(result)
                table(shown)
                download("Download filtered results", shown, "analyzed")
        except (ValueError, TypeError, OverflowError) as e:
            st.error(str(e))
    else:
        ss.pop("batch", None)

elif page == pages[3]:
    q = st.text_input("Search all fields")
    x = d[d.astype(str).agg(" ".join, axis=1).str.contains(q, case=False, regex=False)]
    for c, f in zip(st.columns(3), ["Service", "Log_Level", "Anomaly_Type"]):
        selected = c.multiselect(f, d[f].unique())
        if selected:
            x = x[x[f].isin(selected)]
    st.caption(f"{len(x)} of {len(d)} synthetic records")
    table(x)
    if len(x):
        chart(
            px.histogram(
                x,
                y="Anomaly_Type",
                color="Log_Level",
                color_discrete_map={"WARN": "orange", "ERROR": RED, "INFO": CYAN},
            ),
            "Event composition",
            400,
        )
        chart(
            px.scatter(
                x,
                x="CPU_Usage",
                y="Response_Time",
                color="Anomaly_Type",
                hover_name="Log_ID",
            ),
            "Load and latency",
            440,
        )
        table(x[NUM].describe().T.assign(Missing=x.isna().sum()).reset_index())
        st.write("Missing values by field", x.isna().sum().to_frame("Missing"))
    download("Download full dataset", d, "logs_dataset")

elif page == pages[4]:
    baseline = json.loads((REPORT / "reference.json").read_text())["test"]["report"]
    st.info(
        f"Always-normal reference · Accuracy {baseline['accuracy']:.0%} · "
        f"Anomaly recall {baseline['1']['recall']:.0%} · No training required"
    )
    st.caption(
        f"Selected by mean validation F1 · {best}. Test scores do not affect ranking."
    )
    metric = st.selectbox(
        "Performance metric",
        ["F1", "Recall", "Precision", "Accuracy", "AUC", "AP", "FPR", "FNR"],
    )
    for title, frame in [("Five-fold validation", cv), ("Held-out test", test)]:
        st.subheader(title)
        table(frame.reset_index().round(4))
        chart(
            px.bar(
                frame.reset_index(),
                y="Model",
                x=metric,
                orientation="h",
                color_discrete_sequence=[CYAN],
                error_x=metric + "_sd" if frame is cv else None,
            ),
            title + " · " + metric,
            430,
        )
    st.caption(
        "Train_s includes tuning. Predict_ms covers a whole batch. SD denotes sample standard deviation."
    )
    name = st.selectbox("Inspect test results", cv.index)
    r = test.loc[name]
    pred = pd.read_csv(REPORT / "scores.csv")
    with st.container():
        chart(
            px.imshow(
                [[r.TN, r.FP], [r.FN, r.TP]],
                x=["Normal", "Anomaly"],
                y=["Normal", "Anomaly"],
                labels={"x": "Predicted", "y": "Actual"},
                text_auto=True,
                color_continuous_scale="Blues",
            ),
            "Confusion matrix",
        )
        a, b, _ = roc_curve(pred.Label, pred[name])
        chart(
            px.line(x=a, y=b, labels={"x": "False positive rate", "y": "Recall"}),
            "ROC · " + name,
        )
        a, b, _ = precision_recall_curve(pred.Label, pred[name])
        chart(
            px.line(x=b, y=a, labels={"x": "Recall", "y": "Precision"}),
            "Precision–recall",
        )
    st.markdown((ROOT / "docs/ALGORITHM_EXPLANATIONS.md").read_text(encoding="utf8"))

elif page == pages[5]:
    ss.setdefault("running", False)
    ss.setdefault("stream", [])
    ss.setdefault("paused", False)
    name = choose()
    speed = st.slider("Seconds per log", 1, 10, 2)
    st.caption(
        "Independent simulation · Latest 500 events only · No prediction history writes"
    )
    buttons = st.columns(5)
    for c, label in zip(buttons, ["Start", "Pause", "Resume", "Stop", "Clear"]):
        if c.button(
            label,
            use_container_width=True,
            disabled=(label == "Resume" and not ss.paused)
            or (label == "Pause" and not ss.running),
        ):
            ss.running = label in ("Start", "Resume")
            ss.paused = label == "Pause"
            if label in ("Clear", "Start"):
                ss.stream = []

    @st.fragment(run_every=speed if ss.running else None)
    def tick():
        # Streamlit reruns just this fragment while the simulation is active. No blocking loop is needed.
        if ss.running:
            row = analyze(simulate(np.random.default_rng()), name)
            ss.stream = ([row] + ss.stream)[:500]
        st.caption("Monitoring" if ss.running else "Paused" if ss.paused else "Stopped")
        if ss.stream:
            x = pd.concat(ss.stream, ignore_index=True)
            totals(x)
            activity(x, "Timestamp", "s")
            table(
                x[
                    [
                        "Prediction",
                        "Score",
                        "Model",
                        "Timestamp",
                        "Service",
                        "Log_Message",
                    ]
                ].style.map(lambda v: "color:" + colors[v], subset=["Prediction"])
            )

    tick()

elif page == pages[6]:
    st.caption(
        "Only this session’s prediction metadata is shown. No raw messages are stored in history."
    )
    if st.button("Clear my history"):
        ss.history.clear()
    h = filtered(ss.history.read())
    table(h)
    download("Export history", h, "history")

else:
    st.markdown((ROOT / "docs/PROJECT_REPORT.md").read_text(encoding="utf8"))
