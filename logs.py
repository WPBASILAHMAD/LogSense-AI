"""Synthetic telemetry and shared training/inference transformations."""

import ipaddress
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/logs_dataset.csv"
MODELS = ROOT / "models"
REPORT = ROOT / "reports"
COUNTS = dict(
    zip(
        [
            "Normal Activity",
            "Failed Authentication",
            "Excessive Requests",
            "High CPU Usage",
            "Memory Overload",
            "Suspicious Data Transfer",
            "Unauthorized Access",
            "Server Errors",
            "Abnormal Response Time",
        ],
        [350, 25, 25, 20, 20, 15, 15, 15, 15],
    )
)
NUM = [
    "Failed_Attempts",
    "Request_Count",
    "CPU_Usage",
    "Memory_Usage",
    "Response_Time",
    "Data_Transferred",
    "Status_Code",
]
FIELDS = [
    "Timestamp",
    "IP_Address",
    "Log_Level",
    "Service",
    "Event_Type",
    "Log_Message",
] + NUM
COLUMNS = ["Log_ID", *FIELDS, "Anomaly_Type", "Label"]
CAT = ["Log_Level", "Service", "Event_Type", "Status_Group"]
CONT = NUM[:-1] + [
    "Hour",
    "Weekday",
    "Weekend",
    "Night",
    "Error",
    "Failure_Rate",
    "Resource_Ratio",
    "Message_Length",
]
SERVICES = ["gateway", "identity", "billing", "storage", "catalog", "worker"]
EVENTS = ["session", "query", "sync", "refresh", "dispatch", "upload"]
LEVELS = ["INFO", "WARN", "ERROR"]


def event(r, kind, time):
    # Build one independent event. The scenario changes measurements, while all scenarios share the same message vocabulary.
    # Shared background load creates correlated measurements.
    load = r.normal()
    req = r.lognormal(3.8 + 0.36 * load, 0.62)
    cpu, mem = r.normal([43 + 11 * load, 55 + 8 * load], [16, 14])
    delay, mb = r.lognormal([5 + 0.32 * load, 1.4 + 0.4 * load], [0.7, 1.1])
    fail = r.poisson(r.choice([0.45, 3], p=[0.91, 0.09]))
    status = r.choice(
        [200, 201, 204, 302, 400, 401, 403, 404, 429, 500, 503],
        p=[0.55, 0.1, 0.1, 0.05, 0.03, 0.05, 0.03, 0.04, 0.02, 0.02, 0.01],
    )
    strength = r.uniform(0.32, 1.2)
    if kind == 1:
        fail += r.poisson(11 * strength)
        status = r.choice([401, 403, 200])
    elif kind == 2:
        req += 350 * strength
        cpu += 18
        status = r.choice([200, 429])
    elif kind == 3:
        cpu = r.normal(91, 8)
        delay += 390 * strength
    elif kind == 4:
        mem = r.normal(93, 6)
        cpu += 16
        delay += 270 * strength
    elif kind == 5:
        mb += 115 * strength
        req *= 1.6
    elif kind == 6:
        status = r.choice([401, 403, 403])
        fail += r.poisson(3)
    elif kind == 7:
        status = r.choice([500, 502, 503])
        delay += 520 * strength
    elif kind == 8:
        delay += 1500 * strength
    level = r.choice(
        LEVELS, p=[0.42, 0.31, 0.27] if status >= 400 else [0.85, 0.13, 0.02]
    )
    service = r.choice(SERVICES)
    action = r.choice(EVENTS)
    verb = r.choice(
        ["Handled", "Processed", "Finished", "Recorded", "Closed", "Completed"]
    )
    route = r.choice(
        [
            "items",
            "profiles",
            "orders",
            "objects",
            "accounts",
            "jobs",
            "tokens",
            "reports",
        ]
    )
    pool = r.choice(["east", "west", "central", "local"])
    msg = f"{verb} {action} on /v{r.integers(1, 5)}/{route} via {pool} pool, HTTP {status}"
    return dict(
        zip(
            FIELDS,
            [
                time.isoformat(),
                f"10.{r.integers(256)}.{r.integers(256)}.{r.integers(1, 255)}",
                level,
                service,
                action,
                msg,
                int(fail),
                max(int(req), int(fail), 1),
                round(float(np.clip(cpu, 0, 100)), 2),
                round(float(np.clip(mem, 0, 100)), 2),
                round(float(delay), 2),
                round(float(mb), 2),
                int(status),
            ],
        )
    )


def generate():
    # Shuffle the fixed class totals first so that row order cannot reveal the class.
    r = np.random.default_rng(42)
    rows, seen = [], set()
    for i, k in enumerate(r.permutation(np.repeat(range(9), list(COUNTS.values())))):
        t = pd.Timestamp("2025-03-01") + pd.Timedelta(
            seconds=3600 * i + r.integers(3600)
        )
        row = event(r, k, t)
        while row["Log_Message"] in seen:
            row = event(r, k, t)
        seen.add(row["Log_Message"])
        rows.append(
            dict(
                Log_ID=f"L{i + 1:04}",
                **row,
                Anomaly_Type=list(COUNTS)[k],
                Label=int(k != 0),
            )
        )
    return pd.DataFrame(rows)


def clean(frame):
    # Turn impossible measurements into missing values. Keep valid extremes because they may signal a fault.
    x = frame[FIELDS].copy()
    x["Timestamp"] = pd.to_datetime(
        x.Timestamp, errors="coerce", utc=True, format="mixed"
    )
    for col in NUM:
        v = pd.to_numeric(x[col], errors="coerce")
        good = np.isfinite(v) & (v >= 0)
        if col in NUM[2:4]:
            good &= v <= 100
        if col in [*NUM[:2], "Status_Code"]:
            good &= v.mod(1) == 0
        if col == "Status_Code":
            good &= v.between(100, 599)
        if col == "Request_Count":
            good &= v >= 1
        x[col] = v.where(good)
    x.loc[x.Failed_Attempts > x.Request_Count, "Failed_Attempts"] = np.nan
    for c in FIELDS[1:6]:
        text = x[c].astype("string").str.strip().replace("", pd.NA)
        x[c] = text.to_numpy(dtype=object, na_value=np.nan)
    return x


def validate(frame):
    # Reject incomplete user input before it reaches any fitted imputer.
    missing = sorted(set(FIELDS) - set(frame))
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    if not 1 <= len(frame) <= 2000:
        raise ValueError("Supply 1 to 2,000 records.")
    for c in FIELDS[:6]:
        if not frame[c].map(lambda v: isinstance(v, str) and len(v) <= 2048).all():
            raise ValueError(f"Expected text up to 2048 characters in {c}")
    if not frame.Timestamp.str.fullmatch(
        r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
    ).all():
        raise ValueError(
            "Use ISO timestamps with seconds, for example 2025-03-15T09:05:00Z."
        )
    if any(pd.api.types.is_bool_dtype(frame[c]) for c in NUM):
        raise ValueError("Use numeric measurements, not booleans.")
    x = clean(frame)
    bad = x.isna().any()
    if bad.any():
        raise ValueError(
            "Missing or invalid measurements: " + ", ".join(bad[bad].index)
        )
    for ip in x.IP_Address:
        ipaddress.ip_address(ip)
    return frame[FIELDS].reset_index(drop=True)


def parse(s):
    # Read one flat JSON event. Repeated keys could silently overwrite a measurement.
    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate JSON keys are not supported.")
        return dict(pairs)

    if len(s) > 30000:
        raise ValueError("Supply one JSON event under 30,000 characters.")
    obj = json.loads(s, object_pairs_hook=unique)
    if (
        not isinstance(obj, dict)
        or set(obj) != set(FIELDS)
        or any(isinstance(v, (list, dict, bool)) for v in obj.values())
    ):
        raise ValueError(
            "Use one JSON object with exactly the template fields and scalar values."
        )
    return validate(pd.DataFrame([obj]))


def upload(raw):
    # Check CSV structure before Pandas tries to infer column types or row indexes.
    import csv
    import io

    if len(raw) > 5_000_000:
        raise ValueError("File exceeds 5 MB.")
    try:
        rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
        header = next(rows, [])
        if len(set(header)) != len(header):
            raise ValueError("Column names must be unique.")
        for number, row in enumerate(rows, 2):
            if number > 2001:
                raise ValueError("Supply at most 2,000 events.")
            if len(row) != len(header):
                raise ValueError(f"Wrong field count in CSV record {number}.")
    except csv.Error as error:
        raise ValueError(f"Malformed CSV: {error}") from error
    return validate(pd.read_csv(io.BytesIO(raw), nrows=2001))


def dataset():
    # Generate the original file only if missing. Never overwrite an existing dataset during training.
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        generate().to_csv(DATA, index=False)
    d = pd.read_csv(DATA)
    if (
        list(d) != COLUMNS
        or len(d) != 500
        or d.Log_ID.nunique() != 500
        or d.Anomaly_Type.value_counts().to_dict() != COUNTS
        or d.Log_Message.nunique() != 500
        or not d.Label.eq(d.Anomaly_Type.ne("Normal Activity").astype(int)).all()
    ):
        raise ValueError("Dataset integrity check failed")
    validate(d)
    return d


def partitions(d):
    # Set aside the final 100 rows and share the same five development folds across models.
    dev, test = train_test_split(d, test_size=100, stratify=d.Label, random_state=42)
    folds = list(
        StratifiedKFold(5, shuffle=True, random_state=42).split(dev, dev.Label)
    )
    return dev, test, folds


def features(frame):
    # Calculate features one row at a time. The final column list excludes identifiers and answers.
    x = clean(frame)
    t = x.Timestamp.dt
    x["Hour"], x["Weekday"] = t.hour, t.weekday
    x["Weekend"] = (t.weekday >= 5).astype(float).where(t.weekday.notna())
    x["Night"] = ((t.hour < 6) | (t.hour >= 22)).astype(float).where(t.hour.notna())
    x["Error"] = ((x.Status_Code >= 400) | (x.Log_Level == "ERROR")).astype(int)
    x["Failure_Rate"] = x.Failed_Attempts / x.Request_Count
    x["Resource_Ratio"] = (x.CPU_Usage + x.Memory_Usage) / 200
    x["Log_Message"] = x.Log_Message.fillna("")
    x["Message_Length"] = x.Log_Message.str.len()
    x["Status_Group"] = (
        (x.Status_Code // 100).astype("Int64").astype(str).replace("<NA>", np.nan)
    )
    return x[CONT + CAT + ["Log_Message"]]


def preprocess(k=24):
    # Build a fresh pipeline so each training fold learns its own medians, vocabulary and scaling.
    return make_pipeline(
        FunctionTransformer(features),
        ColumnTransformer(
            [
                (
                    "numeric",
                    make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                    CONT,
                ),
                (
                    "category",
                    make_pipeline(
                        SimpleImputer(strategy="most_frequent"),
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ),
                    CAT,
                ),
                (
                    "text",
                    TfidfVectorizer(
                        max_features=36, token_pattern=r"(?u)\b[a-z]{2,}\b"
                    ),
                    "Log_Message",
                ),
            ],
            sparse_threshold=0,
        ),
        SelectKBest(f_classif, k=k),
    )


if __name__ == "__main__":
    print(dataset().Anomaly_Type.value_counts())
