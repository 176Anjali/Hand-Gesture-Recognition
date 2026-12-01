# HAND GESTURE AI

Local Streamlit dashboard for collecting MediaPipe hand landmarks, managing gesture datasets, training a Random Forest classifier, and predicting gestures from a webcam.

## Requirements

- Windows 10/11
- Python 3.10 (64-bit recommended)
- A webcam for live collection and prediction

## Install and launch

From PowerShell in the project directory:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, use the interpreter directly:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Streamlit prints the local browser URL (normally `http://localhost:8501`). Grant camera access to the browser and close other applications using the webcam if it cannot be opened.

If PowerShell says `streamlit` is not recognized, install into the project environment and launch Streamlit as a Python module. For the existing `venv` folder:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m streamlit run app.py
```

Use `app.py` as the entry point; `yourscript.py` is only a placeholder. Running `python -m streamlit` also avoids relying on the `streamlit.exe` command being on `PATH`.

## Pages

- **Overview:** dataset counts, class balance, model readiness, and saved evaluation accuracy.
- **Dataset Management:** validate/import CSVs or collect one webcam sample per click. New labels can be created in the interface.
- **Dataset Explorer:** filter, inspect, export, and delete selected samples after explicit confirmation.
- **Model Training:** configure the Random Forest and view actual test metrics, class report, and confusion matrix.
- **Live Prediction:** run the existing classifier on live MediaPipe landmarks; low-confidence predictions are shown as `Unknown`.
- **Model Information:** inspect the loaded artifact and its saved training metadata.

## Dataset format

CSV files must contain one `label` column and the 63 numerical columns `f0` through `f62`. An optional `session_id` column identifies the webcam collection session. The feature order is 21 MediaPipe landmarks in XYZ order. Preprocessing matches the existing scripts: subtract the wrist landmark from every point, normalize by the largest absolute coordinate, then flatten.

CSV upload accepts landmark features only. Raw images are not CSV samples; extract their 21 MediaPipe hand landmarks using a compatible preprocessing step before importing them. Invalid rows are reported and are not saved unless you explicitly accept importing only valid rows.

The existing dataset and model directories remain ignored by Git, so they are not removed or overwritten by installation. Keep backups before replacing or deleting samples. Legacy CSVs without `session_id` remain readable and trainable; they cannot support leakage-safe test metrics because their capture sessions are unknown. Use **Fit all rows without evaluation** to create a model from such data, or collect/import samples from multiple distinct sessions per gesture to enable a session-held-out evaluation.

New webcam samples include a session ID. For reliable evaluation, collect every gesture in at least two different camera sessions. The trainer uses grouped stratification and refuses to present a row-random split as leakage-safe.

## Legacy scripts

`collect_data.py`, `train_model.py`, and `main.py` remain available. The standalone collector retains its original five shortcut labels; the dashboard allows arbitrary labels. The standalone trainer now uses the same session-aware training logic and writes the model to `model/gesture_model.pkl`.

## Local test

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
