# FailureRadar

Local CPU prototype for **DOOMSNIGHT 2026 — The Incursion Tier 2, Problem 01: Prediction of System Failures**, built on the NASA Ames PCoE C-MAPSS FD001 turbofan degradation simulation dataset.

> **Simulation Notice:** All trajectories in C-MAPSS FD001 are simulated. FailureRadar is an AI-assisted local prototype for early-warning evaluation only and is **not** intended or validated for operational aircraft or flight-safety decisions.

## Demo Video

- **Recorded Walkthrough (Streamlit Replay):** https://youtu.be/37TRbSfJuUQ

---

## Windows Setup & Run Commands

Run from PowerShell inside the project root (`Prediction of System Failure`):

```powershell
# 1. Create and activate a project-local Python 3.12 virtual environment
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CPU dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Verify/download FD001, train models, tune threshold on validation, and evaluate holdout once
python -m src.train_eval

# 4. Run unit + Streamlit AppTest tests
pytest -v

# 5. Launch the FailureRadar Streamlit replay app
streamlit run app.py
```

Default local URL: `http://localhost:8501`

---

## Dataset Attribution & Verification

- **Dataset:** NASA Ames Prognostics Center of Excellence (PCoE) Commercial Modular Aero-Propulsion System Simulation (**C-MAPSS**), subset **FD001**.
- **Source:** Zenodo Record `15346912` (`https://zenodo.org/records/15346912`, `CMAPSSData.zip`, MD5 `79a22f36e80606c69d0e9e4da5bb2b7a`, CC-BY-4.0).
- **Verified Local File Counts (`data/`):**
  - `train_FD001.txt`: **20,631** rows, **100** complete run-to-failure engines (26 columns, 0 missing values).
  - `test_FD001.txt`: **13,096** rows, **100** truncated test engines (26 columns, 0 missing values).
  - `RUL_FD001.txt`: **100** rows (remaining useful life after final observed test cycle, range 7–145 cycles).

---

## Label, Causality & Split Methodology

- **Warning Target:** On complete trajectories (`train_FD001.txt`), each operating cycle $t$ is labeled **positive (`1`)** when failure occurs within the next **1–20 operating cycles** ($1 \le \text{failure\_cycle} - t \le 20$). The **failure cycle itself** ($\text{cycles\_to\_failure} = 0$) is excluded from training and evaluation.
- **Whole-Engine Split (Seed 42):**
  - **Train:** 60 engines (12,250 non-failure cycles)
  - **Validation:** 20 engines (4,197 non-failure cycles)
  - **Untouched Holdout:** 20 engines (4,084 non-failure cycles)
  - Zero engine overlap across splits.
- **Strictly Causal Features (90 features from 15 active sensors):**
  - Constant/near-constant sensors ($\text{std} \le 10^{-5}$ on train non-failure cycles) are excluded using train data only, leaving 15 active sensors (`sensor_2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21`).
  - Inputs use **only** current sensor readings and per-engine causal rolling statistics (`rolling(5).mean/std`, `rolling(15).mean/std`, and `current - rolling(15).mean`, all with `center=False, min_periods=1`).
  - Engine ID, cycle index, operating settings, remaining life, and final cycle are never used as model inputs. Preprocessing (`StandardScaler` for Logistic Regression) is fit on train only.
- **Model Selection & Frozen Threshold:**
  - Models compared on validation: single-sensor threshold baseline (`sensor_11`), Logistic Regression, and `HistGradientBoostingClassifier`.
  - The tree model was promoted because it improved validation Average Precision (`0.9550` vs `0.9481` for Logistic Regression and `0.8320` for the single-sensor baseline).
  - Alert threshold (`0.350`) was selected on validation (maximizing F1 among candidates with 0 missed validation engines), frozen, and evaluated once on the 20 untouched holdout engines.

---

## Measured Results (Untouched Holdout, 20 Engines / 4,084 Cycles)

| Model | Val AP | Frozen Threshold | Holdout Precision | Holdout Recall | Holdout AP | Engines Missed | False Alerts / Engine | Median First-Alert Lead Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Single-sensor baseline (`sensor_11`) | 0.8320 | `>= 47.9100` | 0.7168 | 0.8100 | 0.8128 | 0 / 20 | 6.40 cyc | 19.0 cyc |
| Logistic Regression | 0.9481 | `0.725` | 0.9362 | 0.8075 | 0.9658 | 0 / 20 | 1.10 cyc | 17.0 cyc |
| **HistGradientBoosting (selected)** | **0.9550** | **`0.350`** | **0.8269** | **0.9075** | **0.9613** | **0 / 20** | **3.80 cyc** | **19.0 cyc** |

- **False-Alert Definition:** Total alert cycles outside the 1–20 cycle warning window ($\text{cycles\_to\_failure} > 20$) divided by the number of engines in the split (`76 / 20 = 3.80` false-alert cycles/engine; `1.20` contiguous false-alert episodes/engine across 12 of 20 engines).
- **Lead-Time Definition:** Median of `failure_cycle - first_window_alert_cycle` across detected engines inside the 1–20 cycle warning window.
- **Concrete Holdout Examples:**
  - **Detected failure (clean):** Holdout Engine `42` (actual failure at cycle `196`) first crossed threshold at cycle `181` (**15-cycle lead time**, peak warning risk `0.9947`, `0` pre-window false-alert cycles).
  - **False-alarm example:** Holdout Engine `86` (actual failure at cycle `278`) triggered early alerts starting at cycle `239` (**39 cycles before failure**, 19 cycles ahead of the 20-cycle warning window; `18` pre-window false-alert cycles, peak pre-window risk `0.9588` at cycle `256`).
  - **Missed engines:** None (`0 / 20`).

---

## Limitations

- Single operating condition & single fault mode (**FD001** simulation only); performance on multi-regime/multi-fault sets (FD002–FD004) or real turbine telemetry is untested.
- Held-out evaluation uses 20 complete engines from `train_FD001.txt` rather than right-censored `test_FD001.txt` trajectories (because `test_FD001.txt` stops before failure and cannot measure missed-engine failure events directly).
- `HistGradientBoostingClassifier` at threshold `0.350` achieved higher recall (`0.9075` vs `0.8075`) and validation AP (`0.9550` vs `0.9481`) than Logistic Regression, at the trade-off of higher pre-window false-alert cycles per engine (`3.80` vs `1.10`).
- Local prototype only; not calibrated or certified for real-world aviation maintenance or flight decisions.

---

## Transparent AI-Assistance Notes

- This local prototype (`src/`, `app.py`, `tests/`, and `README.md`) was developed with AI coding assistance (Antigravity / Gemini) under local execution and verification in this workspace.
- All dataset counts, model metrics, and test results were directly measured by running `src.train_eval`, `pytest`, and Streamlit runtime checks locally on CPU.
- Public GitHub repository and recorded YouTube demo (`https://youtu.be/37TRbSfJuUQ`) are linked for evaluation; no cloud deployment was created.
