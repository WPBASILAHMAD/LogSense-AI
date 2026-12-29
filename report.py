"""Build the academic report from measured outputs without repeating predictions."""

import json

import pandas as pd

from logs import MODELS, REPORT, ROOT


def write_report():
    # Use the saved measurements so writing the report never rescores the held-out data.
    cv = pd.read_csv(REPORT / "comparison.csv", index_col=0)
    test = pd.read_csv(REPORT / "test.csv", index_col=0)
    meta = json.loads((MODELS / "metadata.json").read_text())
    name = meta["winner"]
    top = cv.loc[name]
    result = test.loc[name]
    runner = cv.index[1]
    highest = test.F1.idxmax()
    importance = pd.read_csv(REPORT / "importance.csv", index_col=0).iloc[:, 0]
    signals = ", ".join(s.split("__")[-1] for s in importance.nlargest(3).index)
    reference = json.loads((REPORT / "reference.json").read_text())["test"]["report"]
    lines = []
    for key, row in cv.iterrows():
        t = test.loc[key]
        lines.append(
            f"|{key}|{row.F1:.3f} ± {row.F1_sd:.3f}|{row.Recall:.3f}|{t.Accuracy:.3f}|{t.Precision:.3f}|{t.Recall:.3f}|{t.F1:.3f}|{t.AUC:.3f}|{t.AP:.3f}|"
        )
    table = "\n".join(lines)
    text = f"""# Log Anomaly Detection Using Machine Learning, Ensemble Learning and Deep Learning

## Abstract

LogSense AI compares ten binary classifiers on 500 original synthetic server windows. {name} led the development comparison with mean F1 {top.F1:.3f}. Its independent test F1 was {result.F1:.3f}. This experiment measures performance on a simulator.

## Introduction

Operational events combine service context, status codes, request volume and resource measurements. High CPU during a busy period may be legitimate. A pattern across several fields can be more useful than a single limit.

## Problem statement

Given one complete window, decide whether its simulated source scenario is anomalous. False positives consume review time. False negatives hide incidents.

## Motivation

A reproducible offline comparison lets students inspect how model complexity, class imbalance and decision thresholds affect alerts.

## Project objectives and scope

Generate overlapping examples, compare four baselines, four ensembles and two neural approaches under identical outer splits, and deploy the resulting models for interactive inference. The scope excludes production monitoring, attack attribution and automatic remediation.

## Methodology

Use stratified seed 42 partitions of 400 development and 100 test rows. Each of five shared development folds reserves 80 rows for scoring. Within the remaining 320, a stratified 64-row validation subset selects a configuration and decision threshold by F1 then recall. Candidate thresholds are 0.5, 0.4, 0.3, 0.6, 0.2 and 0.7. Classical methods compare two configurations and refit on the entire outer training portion. Neural methods keep the inner validation portion separate for early stopping. The same procedure is repeated on development data for deployment, with 400 final classical training rows and 320 neural training rows. Validation scores measure the procedure, which may choose different settings across folds.

## Dataset generation

NumPy seed 42 produces 350 normal events and 150 anomalies across authentication, traffic, CPU, memory, transfer, access, service failure and latency scenarios. Shared stochastic load and noise create overlap. Text is assembled from shared operational terms independently of scenario-specific wording. There are no replicated incident groups. Unique messages alone would not protect against a category-specific template. The shared grammar and absence of cloned scenarios are the reasons for using row stratification.

## Data preprocessing

Convert timestamps to UTC, coerce invalid measurements to missing for training transformations, and audit missing values, duplicates, correlations, IQR and z-scores. Dataset integrity checks reject corrupt source files. Preserve valid extremes. Extract hour, weekday, weekend, night, error, failure fraction, mean utilization fraction, message length and status family. Exclude IDs, IP and both outcome fields. Learn median and mode imputation, standardization, one-hot categories, at most 36 TF-IDF words and the 24 strongest (30 for MobileNetV2) ANOVA features inside training partitions only.

## Machine learning techniques

Logistic regression models additive effects, KNN compares local neighbors, a tree learns conditional splits and a random forest averages randomized trees. The forest is a baseline by experimental design. Its impurity importance chart describes the fitted model and cannot establish causation.

## Ensemble learning techniques

Bagging resamples trees. Gradient Boosting adds trees to reduce binary log loss. Stacking trains a logistic combiner on three-fold out-of-fold probabilities from independent logistic, KNN and tree pipelines. Soft voting averages logistic, KNN and forest scores.

## Deep learning architecture

The ANN maps 24 inputs through 32 ReLU units, dropout 0.2, 16 ReLU units and one sigmoid. Both classifiers use Adam, binary cross-entropy and batches of 16. The ANN allows 50 epochs with patience six. MobileNetV2 allows four with patience two. Both restore the weights with the lowest inner validation loss.

## Pre-training and transfer learning

We use the official ImageNet MobileNetV2 backbone without its original classifier. Within each fold, scale 30 selected measurements to [0,1], append six zeros and reshape to a 6 by 6 grid. Repeat across three channels, resize to 96 by 96 and map to [-1,1]. Fine-tune the last 100 layers except batch normalization at learning rate 0.0001. Global average pooling feeds a sigmoid. Spatial adjacency is artificial, so photo features may transfer poorly. Each fold starts from the same bundled pretrained weights.

## Model evaluation

An earlier experiment evaluated this same test set. The revised models follow the course example. The test set remains separate from fitting, but reuse limits independent confirmation. Default columns show performance at threshold 0.5 on the same outer scores.

The highest mean development F1 wins, with anomaly recall breaking ties. Selection and thresholds are saved before scoring the same 100 held-out rows once per frozen model. Precision measures correct alerts among alerts. Recall measures detected anomalies among anomalies. F1 is their harmonic mean. AUC measures ranking and AP summarizes precision over recall increments. The always-normal reference obtained {reference["accuracy"]:.1%} accuracy and {reference["1"]["recall"]:.1%} anomaly recall.

## Actual experimental results

Only the first two numeric columns summarize validation. Remaining columns use held-out data. SD is sample standard deviation across five folds.

|Model|CV F1 ± SD|CV recall|Accuracy|Precision|Recall|F1|ROC-AUC|AP|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

The mean F1 gap between {name} and {runner} was {top.F1 - cv.iloc[1].F1:.3f}. Compare this with the fold variability in the table. The ranking is a selection rule and does not establish statistical superiority. The highest observed test F1 belonged to {highest} ({test.loc[highest, 'F1']:.3f}). Choosing again using this observation would turn the test set into another validation set.

The three largest random forest impurity contributions were {signals}. These features reflect changes in service latency, traffic or resource conditions. The importance values describe only the forest, not the other nine models.

**{name}** at threshold {meta["models"][name]["threshold"]} detected {int(result.TP)} of 30 anomalies, missed {int(result.FN)} and raised {int(result.FP)} false alerts among 70 normal events. Its false positive rate was {result.FPR:.1%} and false negative rate was {result.FNR:.1%}. Test scores do not change the selection. Reports include fold metrics, classification reports, prediction scores and charts. Train_s includes inner selection and any refit or pre-training. Predict_ms measures a whole batch including transformation, excluding disk loading. Cold imports and hardware affect timings.

## System architecture

The generator writes a CSV. Training writes serialized models, matching transformations, thresholds and reports. Streamlit validates a JSON object, manual fields or a CSV, loads a cached artifact and shows decisions. Separate heuristic indicators suggest investigation steps. SQLite stores session-specific metadata. The simulator generates independent events in memory.

## Limitations

Only 30 positive test examples are available. One extra miss changes recall by 3.33 percentage points. Sampling windows are independent and synthetic. The simulator cannot reproduce operational drift, real incident dependencies or deployment prevalence. Small validation subsets make thresholds unstable. Scores are uncalibrated. Feature importance may favor continuous measurements. No results establish production readiness.

## Conclusion

{name} was selected under the declared F1 criterion. The test confusion counts quantify its alert burden and missed incidents on this generator. More complex models should be justified by measured performance and operational costs.

## Future enhancements

Evaluate with permissioned, anonymized events using incident groups and chronological splits. Measure drift, calibrate scores on separate data, and compare alert thresholds against analyst costs.

## Verified references

- [Scikit-learn, cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Scikit-learn, ensemble methods](https://scikit-learn.org/stable/modules/ensemble.html)
- [Keras, MobileNetV2](https://keras.io/api/applications/mobilenet/)
- [Keras, EarlyStopping](https://keras.io/api/callbacks/early_stopping/)
"""
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/PROJECT_REPORT.md").write_text(text, encoding="utf8")


if __name__ == "__main__":
    write_report()
