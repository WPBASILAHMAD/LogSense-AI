import os
import sqlite3
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from logs import COUNTS, ROOT, event


class History:
    def __init__(self, owner, path=None):
        self.owner = owner
        path = path or (
            ROOT / "history.sqlite"
            if os.getenv("LOGSENSE_LOCAL") == "1"
            else ":memory:"
        )
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS events(owner TEXT, Time TEXT, Source TEXT, Model TEXT, Score REAL, Prediction TEXT)"
        )

    def add(self, source, name, s, p):
        # Store only prediction metadata. The raw message and IP never enter the database.
        now = datetime.now(UTC).isoformat(timespec="seconds")
        with self.db:
            self.db.executemany(
                "INSERT INTO events VALUES (?,?,?,?,?,?)",
                [
                    (
                        self.owner,
                        now,
                        source,
                        name,
                        float(a),
                        "Anomaly" if b else "Normal",
                    )
                    for a, b in zip(s, p)
                ],
            )

    def read(self):
        # Filter by the current random session ID to keep browser histories separate.
        return pd.read_sql_query(
            "SELECT Time,Source,Model,Score,Prediction FROM events WHERE owner=? ORDER BY rowid DESC",
            self.db,
            params=[self.owner],
        )

    def clear(self):
        with self.db:
            self.db.execute("DELETE FROM events WHERE owner=?", (self.owner,))


def simulate(r):
    # Generate a new event in memory without touching the original CSV.
    return pd.DataFrame(
        [
            event(
                r,
                r.choice(9, p=np.array(list(COUNTS.values())) / 500),
                datetime.now(UTC),
            )
        ]
    )


def explain(x, p):
    # These rules suggest checks after prediction. They never decide the binary label.
    rules = [
        (
            x.Failed_Attempts >= 5,
            "Failed Authentication",
            "Review login attempts and account lockouts.",
        ),
        (
            x.Status_Code in (401, 403),
            "Unauthorized Access",
            "Check roles and token expiry.",
        ),
        (
            x.Request_Count >= 180,
            "Excessive Requests",
            "Compare traffic with rate limits.",
        ),
        (x.CPU_Usage >= 85, "High CPU Usage", "Inspect active processes."),
        (x.Memory_Usage >= 90, "Memory Overload", "Check heap growth."),
        (
            x.Data_Transferred >= 60,
            "Suspicious Data Transfer",
            "Verify destination and backup windows.",
        ),
        (x.Status_Code >= 500, "Server Errors", "Inspect service traces."),
        (
            x.Response_Time >= 800,
            "Abnormal Response Time",
            "Review downstream latency.",
        ),
    ]
    hits = [(label, action) for yes, label, action in rules if yes]
    return ("High" if p and len(hits) > 1 else "Review" if p or hits else "Low"), hits
