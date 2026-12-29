# Log Anomaly Detection Using Machine Learning, Ensemble Learning and Deep Learning

## Abstract

LogSense AI compares ten binary classifiers on 500 original synthetic server windows. Stacking led the development comparison with mean F1 0.790. Its independent test F1 was 0.776. This experiment measures performance on a simulator.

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

The highest mean development F1 wins, with anomaly recall breaking ties. Selection and thresholds are saved before scoring the same 100 held-out rows once per frozen model. Precision measures correct alerts among alerts. Recall measures detected anomalies among anomalies. F1 is their harmonic mean. AUC measures ranking and AP summarizes precision over recall increments. The always-normal reference obtained 70.0% accuracy and 0.0% anomaly recall.

## Actual experimental results

Only the first two numeric columns summarize validation. Remaining columns use held-out data. SD is sample standard deviation across five folds.

|Model|CV F1 ± SD|CV recall|Accuracy|Precision|Recall|F1|ROC-AUC|AP|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Stacking|0.790 ± 0.056|0.867|0.850|0.703|0.867|0.776|0.924|0.798|
|Voting|0.778 ± 0.037|0.833|0.860|0.750|0.800|0.774|0.918|0.801|
|Gradient Boosting|0.773 ± 0.047|0.833|0.900|0.857|0.800|0.828|0.927|0.825|
|KNN|0.761 ± 0.056|0.808|0.830|0.783|0.600|0.679|0.901|0.781|
|ANN|0.750 ± 0.051|0.775|0.780|0.700|0.467|0.560|0.886|0.733|
|Bagging|0.748 ± 0.027|0.858|0.860|0.722|0.867|0.788|0.916|0.795|
|Random Forest|0.726 ± 0.067|0.817|0.890|0.806|0.833|0.820|0.917|0.809|
|Logistic Regression|0.699 ± 0.041|0.775|0.760|0.650|0.433|0.520|0.867|0.723|
|Decision Tree|0.680 ± 0.094|0.683|0.810|0.704|0.633|0.667|0.768|0.547|
|MobileNetV2|0.523 ± 0.046|0.708|0.740|0.700|0.233|0.350|0.751|0.641|

The mean F1 gap between Stacking and Voting was 0.012. Compare this with the fold variability in the table. The ranking is a selection rule and does not establish statistical superiority. The highest observed test F1 belonged to Gradient Boosting (0.828). Choosing again using this observation would turn the test set into another validation set.

The three largest random forest impurity contributions were Response_Time, Data_Transferred, Failed_Attempts. These features reflect changes in service latency, traffic or resource conditions. The importance values describe only the forest, not the other nine models.

**Stacking** at threshold 0.2 detected 26 of 30 anomalies, missed 4 and raised 11 false alerts among 70 normal events. Its false positive rate was 15.7% and false negative rate was 13.3%. Test scores do not change the selection. Reports include fold metrics, classification reports, prediction scores and charts. Train_s includes inner selection and any refit or pre-training. Predict_ms measures a whole batch including transformation, excluding disk loading. Cold imports and hardware affect timings.

## System architecture

The generator writes a CSV. Training writes serialized models, matching transformations, thresholds and reports. Streamlit validates a JSON object, manual fields or a CSV, loads a cached artifact and shows decisions. Separate heuristic indicators suggest investigation steps. SQLite stores session-specific metadata. The simulator generates independent events in memory.

## Limitations

Only 30 positive test examples are available. One extra miss changes recall by 3.33 percentage points. Sampling windows are independent and synthetic. The simulator cannot reproduce operational drift, real incident dependencies or deployment prevalence. Small validation subsets make thresholds unstable. Scores are uncalibrated. Feature importance may favor continuous measurements. No results establish production readiness.

## Conclusion

Stacking was selected under the declared F1 criterion. The test confusion counts quantify its alert burden and missed incidents on this generator. More complex models should be justified by measured performance and operational costs.

## Future enhancements

Evaluate with permissioned, anonymized events using incident groups and chronological splits. Measure drift, calibrate scores on separate data, and compare alert thresholds against analyst costs.

## Verified references

- [Scikit-learn, cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)
- [Scikit-learn, ensemble methods](https://scikit-learn.org/stable/modules/ensemble.html)
- [Keras, MobileNetV2](https://keras.io/api/applications/mobilenet/)
- [Keras, EarlyStopping](https://keras.io/api/callbacks/early_stopping/)
