# Local and hosted deployment

Use Python 3.11 x64. Install from the project root in Windows PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r dev.txt
.\.venv\Scripts\python.exe train_all.py
.\.venv\Scripts\python.exe -m pytest -q
$env:LOGSENSE_LOCAL = "1"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Training is optional when using the supplied artifacts. For inference only, install requirements.txt. To work offline, install dependencies first. Launch Jupyter with .\.venv\Scripts\python.exe -m notebook and select the project kernel. Run training and the notebook separately because both write results. Restart Streamlit after replacing artifacts.

Default history lives in an in-memory SQLite database per session. LOGSENSE_LOCAL=1 stores only timestamps, source, model, score, decision and random session ID in history.sqlite. Each session sees its own rows. A browser reset loses access to previous rows, which remain on disk until purged locally. Leave this variable unset on shared hosts. No authentication or long-term user accounts are included.

## GitHub and Streamlit Community Cloud

1. Initialize Git in the project folder if needed. Review git status and include app.py, Python modules, requirements.txt, lite.txt, .streamlit/config.toml, data, docs, reports and models including all Joblib, Keras and JSON files. Exclude local history, logs, secrets and .venv. Only load trusted artifacts. Push to your chosen GitHub repository.
2. At [Community Cloud](https://share.streamlit.io/) create an app, select the repository and branch, set app.py as entrypoint and choose Python 3.11 in advanced settings. Use the root requirements.txt. Keep LOGSENSE_LOCAL unset. See the [official deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
3. Check build logs and try both input modes after deployment. Confirm that a separate private window starts with empty history. No training command belongs in startup.

Cloud capacity and filesystem persistence are limited. CPU training and TensorFlow imports can exhaust memory. The app loads models on demand. For a smaller branch replace requirements.txt with the contents of lite.txt using Copy-Item lite.txt requirements.txt and deploy into a fresh environment without TensorFlow. The selector then offers eight classical models, defaulting to the highest ranked available model. Historical comparisons still show all ten. Retain the full branch for training and tests.

On Windows, a missing TensorFlow DLL may require the Microsoft Visual C++ x64 runtime. Use a short project path if Windows path length causes installation errors. Recreate a matching environment for version mismatch warnings. Avoid committing raw production logs.
