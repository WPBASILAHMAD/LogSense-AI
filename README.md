# LogSense AI

[Class presentation (10-slide PDF)](output/pdf/LogSense-AI.pdf) · [Project report](docs/PROJECT_REPORT.md) · [Viva questions](docs/VIVA_QUESTIONS.md)

**[Open the live application](https://logsense-ai-basil.streamlit.app/)**  
Streamlit Community Cloud runs the full ten-model version from this repository's main branch.

## Try a prediction in one minute

1. Open **Single Log Detector** in the sidebar. Leave **Stacking** selected.
2. Click **Load normal sample**, then **Analyze log**. Read the decision and score.
3. Click **Load anomalous sample**, then **Analyze log** again. Compare the score to the model's decision threshold.
4. Open **History** to compare both predictions. A sample label describes the simulated scenario. A model may disagree.
5. For a live demonstration, open **Live Simulation**, press **Start**, then **Pause** to discuss the events.

For bulk predictions, download the template in **Bulk Log Analysis**, upload the CSV and press **Analyze batch**. Use synthetic examples only on public deployments.

**Log Anomaly Detection Using Machine Learning, Ensemble Learning and Deep Learning**

An offline Python 3.11 university project. The bundled 500-row dataset is entirely synthetic. It contains 350 normal windows and 150 anomalies. The app predicts a binary label with a trained model. Category hints are separate rules.

## Run on Windows

From this folder with 64-bit Python 3.11 installed, use PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r dev.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If the supplied local .venv is already available, run just the last command. Open http://localhost:8501. Use the Single Log Detector samples, then compare model decisions and inspect History. For local disk history set $env:LOGSENSE_LOCAL = "1" before launch. The default is session-private in-memory SQLite.

## Reproduce the experiment

The local build used uv to provision Python 3.11 alongside an existing Python 3.12 installation. On a fresh machine with Python but no 3.11 launcher, the following is an alternative to the venv and pip installation steps above.

```powershell
python -m pip install uv
python -m uv venv --python 3.11 .venv
python -m uv pip install --python .venv/Scripts/python.exe -r dev.txt
```

```powershell
.\.venv\Scripts\python.exe logs.py
.\.venv\Scripts\python.exe train_all.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m notebook notebooks/Log_Anomaly_Detection.ipynb
```

Training creates the CSV when absent, validates its schema and class counts, then fits all ten candidates. Run either the script or the notebook at a time. Each full run refreshes models and reports. In the notebook choose the project Python kernel and Run All. Python 3.11 dependencies must be installed before going offline. Only use trusted saved models.

## Where to look

- [Experimental report](docs/PROJECT_REPORT.md) and [algorithm notes](docs/ALGORITHM_EXPLANATIONS.md)
- [Data dictionary](docs/DATASET_DESCRIPTION.md) and [fixed CSV](data/logs_dataset.csv)
- [User manual and input format](docs/USER_MANUAL.md)
- [Viva questions and Roman Urdu review](docs/VIVA_QUESTIONS.md)
- [Deployment and lightweight setup](docs/DEPLOYMENT.md)
- [Validation means and standard deviations](reports/comparison.csv), [held-out metrics](reports/test.csv) and [reference benchmark](reports/reference.json)

Model IDs 0–9 follow the order in inference.py. Each Joblib file for 0–7 is a complete estimator. For 8 and 9 use both the numbered Joblib transformation and Keras classifier. Use metadata.json for thresholds, selection, training curves and reload checks.

```text
LogSense-AI/
├── app.py                     Streamlit pages
├── logs.py                    Generator, parser, validation and feature pipeline
├── learn.py                   Estimators, nested tuning, fitting and metrics
├── train_all.py               Full experiment
├── inference.py               Common scoring and artifact loading
├── monitor.py                 Simulation, explanations and SQLite
├── graphics.py, report.py     Chart and report generation
├── requirements.txt, lite.txt, dev.txt
├── .gitignore, .streamlit/config.toml
├── data/logs_dataset.csv
├── notebooks/Log_Anomaly_Detection.ipynb
├── models/
│   ├── 0.joblib … 9.joblib
│   ├── 8.keras, 9.keras, mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96_no_top.h5
│   └── metadata.json
├── reports/
│   ├── baseline.csv, ensemble.csv, comparison.csv, folds.csv, folds.json
│   ├── scores.csv, test.csv, test.json, reference.json, importance.csv
│   ├── baseline.png, ensemble.png, comparison.png, importance.png
│   ├── Accuracy.png, Precision.png, Recall.png, F1.png
│   └── ROC.png, PR.png, matrices.png, learning8.png, learning9.png
├── tests/test_project.py
├── README.md
└── docs/
    ├── PROJECT_REPORT.md, DATASET_DESCRIPTION.md, USER_MANUAL.md
    └── ALGORITHM_EXPLANATIONS.md, VIVA_QUESTIONS.md, DEPLOYMENT.md
```

## Ten models in the classroom comparison

The four baselines are Logistic Regression, KNN, Decision Tree and Random Forest. The four ensembles are Bagging, Gradient Boosting, Stacking and Voting. The neural models are an ANN and ImageNet-pretrained MobileNetV2. Training and inference use local files after setup. The synthetic CSV is the only source of server logs. The [weight provenance](docs/MOBILENET.md) explains the separate image pretraining step.

DefaultF1 and related columns report the same outer predictions at 0.5. F1 uses thresholds chosen inside each training partition. Changing the threshold changes decisions without changing the scores. The original experiment already used this test split, so independent replication would require new unseen events.

## Interpretation

The winner is fixed by mean five-fold validation F1, then anomaly recall. Each outer fold has its own inner selection split. Test results are reported only after freezing decisions. Time measurements include tuning and may vary widely with CPU contention and cold TensorFlow imports. Results describe the synthetic process only. The dashboard never retrains on uploads.
