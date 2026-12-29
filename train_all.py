import json

import numpy as np
import pandas as pd

from inference import NAMES, load, scores
from learn import cross_validate, evaluate, freeze, summarize
from logs import FIELDS, MODELS, REPORT, dataset, partitions


def save_selection(dev, rows):
    # Write validation summaries and freeze the winner before opening the test results.
    REPORT.mkdir(exist_ok=True)
    rank = summarize(rows)
    rows.to_json(REPORT / "folds.json", orient="records", indent=2, double_precision=15)
    rows.drop(columns="Report").to_csv(REPORT / "folds.csv", index=False)
    for key, names in [
        ("baseline", NAMES[:4]),
        ("ensemble", NAMES[4:8]),
        ("comparison", NAMES),
    ]:
        rank.loc[rank.index.isin(names)].to_csv(REPORT / f"{key}.csv")
    meta = freeze(dev, rank)
    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
    print("Selected", meta["winner"], flush=True)
    return meta


def held_out(dev, test, meta):
    # Reload the frozen files and check scores on development examples before scoring the test rows.
    results, details = {}, {}
    from sklearn.metrics import (
        average_precision_score,
        classification_report,
        roc_auc_score,
    )

    ref = {}
    for key, part in [("development", dev), ("test", test)]:
        zeros = np.zeros(len(part))
        ref[key] = {
            "report": classification_report(
                part.Label, zeros, zero_division=0, output_dict=True
            ),
            "AUC": roc_auc_score(part.Label, zeros),
            "AP": average_precision_score(part.Label, zeros),
        }
    (REPORT / "reference.json").write_text(json.dumps(ref, indent=2))
    pred = test[["Log_ID", "Label"]].copy()
    for i, name in enumerate(NAMES):
        item = meta["models"][name]
        m = load(i)
        np.testing.assert_allclose(
            scores(m, dev.iloc[:5][FIELDS]), item["check"], atol=1e-6
        )
        metrics, report, s = evaluate(m, item["threshold"], test, item["seconds"])
        results[name] = metrics
        details[name] = {"metrics": metrics, "classification": report}
        pred[name] = s
    table = pd.DataFrame(results).T.rename_axis("Model")
    table.to_csv(REPORT / "test.csv")
    pred.to_csv(REPORT / "scores.csv", index=False)
    (REPORT / "test.json").write_text(json.dumps(details, indent=2))
    from graphics import render

    render(meta, pred, table)
    from report import write_report

    write_report()
    return table


def main():
    # Keep the order fixed so the final test cannot influence selection.
    dev, test, folds = partitions(dataset())
    rows = cross_validate(dev, folds, range(10))
    meta = save_selection(dev, rows)
    print(held_out(dev, test, meta).round(4).to_string())


if __name__ == "__main__":
    main()
