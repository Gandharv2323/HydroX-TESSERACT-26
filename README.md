<div align="center">

# 🏆 HydroX
## Real-Time Industrial Pump Health Digital Twin — 1st Place, Tesseract'26 Hackathon

[![Winner](https://img.shields.io/badge/Tesseract'26-1st%20Place%20Winner%20(240%2B%20teams)-gold.svg)](#)
[![Latency](https://img.shields.io/badge/Inference-2.09%20ms%20avg%20%7C%203.53%20ms%20p95-success.svg)](#-verified-benchmarks)
[![PyTorch](https://img.shields.io/badge/PyTorch-BiGRU%20%2B%20BiLSTM%20RUL-red.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/Streaming-FastAPI%20%2B%20WebSocket-009688.svg)](https://fastapi.tiangolo.com/)
[![Unity](https://img.shields.io/badge/3D%20Twin-Unity%20Bridge-black.svg)](unity_bridge/integration.md)

**227-Dim Hybrid Representation (`Time/FFT` + `Phase` + `BiGRU Latent`) · Calibrated Multi-Model Fusion · Real-Time Unity 3D Telemetry**

[Highlights](#-highlights) • [Pipeline](#-ml--runtime-pipeline) • [Benchmarks](#-verified-benchmarks) • [Known Gaps](#-honest-validation--open-gaps) • [Full Documentation](#smart-pump-health-digital-twin)

</div>

---

## 🌟 Highlights

- **1st Place — TESSERACT'26 Hackathon** (`240+` competing teams, full prototype built in 24 hours)
- **2.09 ms Average Inference Latency** (`3.53 ms` p95, `4.69 ms` max across `N=500` calls vs. `350 ms` target)
- **0.9996 Real-Data Isolation Forest AUC** on `220,320` industrial pump sensor rows (`pump-sensor-data.csv`)
- **Production-Grade Safeguards**: Missingness masks, max-gap error handling, open-set `"unknown"` fallback (`<0.60` confidence), consistency capping, and hysteresis state machine
- **Live 3D Digital Twin**: FastAPI WebSocket streaming (`/ws`, `/unity`) powering both a Chart.js operator dashboard and a C# Unity 3D scene

## 🏗️ ML &amp; Runtime Pipeline

```text
7 Pump Sensors → Gap/Bounds Validation → 50×7 Sliding Window
   ↓
227-Dim Hybrid Vector [ 84 Time/FFT │ 15 FFT Phase │ 128 BiGRU Shared Latent ]
   ↓
Isolation Forest (p95 thresh) + Isotonic 5-Class RF + SE-BiLSTM RUL (MC Dropout)
   ↓
PCA(8) + LogisticRegression Meta-Fusion → Consistency Constraints → Hysteresis
   ↓
FastAPI WebSocket (/ws) + Unity C# Bridge (/unity) + Operator Dashboard
```

## 📈 Verified Benchmarks

| Component / Suite | Verified Metric | Context |
| :--- | :---: | :--- |
| **Runtime Latency (`N=500`)** | **`2.09 ms` avg · `3.53 ms` p95** | `4.69 ms` max (target `< 450 ms`) |
| **Real-Data Isolation Forest** | **`val_auc_roc = 0.9996`** | `220,320` rows (`154k/33k/33k` split) |
| **Synthetic Holdout (IF/RF/Fusion)** | **`ROC-AUC = 1.0 · Macro-F1 = 1.0`** | 5-fold CV `accuracy_mean = 1.0` |
| **Phase 6 Validation Suite** | **IF · Hysteresis · Fusion · 4/4 Scenarios PASS** | End-to-end drift/spike/dropout tests |

## 🔬 Honest Validation &amp; Open Gaps

- **RUL Conformal Coverage (`validate_rul_coverage.py`, `n=800`)**: Empirical 90% coverage reached **`86.8%`** (`MAE = 52.45 h`, `avg width = 218.8 h`) vs. the strict `88%–92%` target band — openly tracked in `PHASE6_LOCKIN_REPORT_2026-04-05.md` rather than relaxed.

---

# Smart Pump Health Digital Twin

> **Winner — Tesseract'26 Hackathon**

Organization: Trimiti Innovations  
Project: Hackathon P-09  
Achievement: Winner, Tesseract'26 Hackathon  
Version: 2.x (updated pipeline)

## Overview

HydroX is a real-time digital twin for industrial pump monitoring. It combines:

- Sensor simulation across multiple operating/fault modes
- Real-time anomaly detection and fault classification
- Health scoring (subsystem + overall)
- RUL estimation
- FastAPI REST + WebSocket streaming for dashboard/Unity clients

The repository now contains both:

- Legacy detector path (`ml_model.py`) used in the main state payload
- Advanced production-style pipeline (`pipeline/`) with sliding-window features, Isolation Forest, 5-class Random Forest, and LSTM-based RUL

---

## Applied Architecture Upgrade (Logged)

This repository now includes an applied implementation of the representation-consistent upgrade plan.

- Shared latent encoder + multi-task heads (`models/shared_latent.py`)
- Hybrid representation (`[z || phase || h]`) in training and runtime
- RF probability calibration (isotonic)
- IF threshold calibration from normal-score quantile (95th percentile)
- Learned fusion model `y = f(if, rf, h)` with fallback weighted fusion
- Runtime consistency constraints and contradiction telemetry

Implementation details and gap-by-gap mapping are documented in:

- `IMPLEMENTATION_LOG.md`
- `HARDENING_LOG_2026-04-04.md`

---

## Current Architecture

### Runtime flow (`main.py`)

1. Generate or replay sensor readings (`sensor_sim.py` / `replay.json`)
2. Run legacy anomaly detector (`ml_model.py`)
3. Compute health, NPSH, and pump-curve metrics (`health_engine.py`)
4. Run advanced inference pipeline (`pipeline/inference_engine.py`)
5. Broadcast unified state over WebSocket and serve via REST endpoints

### Advanced ML pipeline (`pipeline/inference_engine.py`)

`sensor_dict -> validation -> sliding window (50x7) -> feature extraction (84 dims) -> IF anomaly -> RF fault class -> LSTM RUL -> decision JSON`

Feature vector rationale:

- The 84-dimensional vector is built from 7 sensors using time-domain and FFT-derived descriptors.
- It captures both stationary statistics and non-stationary transients, allowing detection of persistent drift and impulsive degradation.

Returned advanced fields include:

- `anomaly_score` (1 = worst, 0 = healthy in advanced pipeline output)
- `fault_class` (`normal`, `bearing_fault`, `cavitation`, `dry_run`, `misalignment`)
- `RUL` (hours)
- `confidence`
- `state` (`normal`, `anomalous`, `buffering`, `sensor_error`)

---

## Key Components

- `main.py`: FastAPI server, broadcast loop, API routes, dashboard serving
- `main_train.py`: One-command training entrypoint
- `main_infer.py`: Real-time inference/latency demo across scenarios
- `training/generate_data.py`: Balanced synthetic labeled data generation
- `training/train_all.py`: Trains IF, RF (5-class), and LSTM; saves artifacts
- `pipeline/features.py`: Time + frequency-domain feature extraction (84 features)
- `pipeline/fault_classifier.py`: 5-class Random Forest classifier
- `pipeline/rul_lstm.py`: LSTM-based RUL predictor
- `evaluation/report.py`: Evaluation report generation (IF/RF/LSTM)
- `models/`: Saved model artifacts

---

## Quick Start

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Train advanced models (creates `models/` artifacts)

```bash
python main_train.py
```

This generates:

- `models/isolation_forest.pkl`
- `models/fault_classifier.pkl`
- `models/rul_lstm.pt`
- `models/shared_latent.pt`
- `models/fusion_meta.pkl`
- `configs/threshold.json`

### 3) Start backend server

```bash
python main.py
```

API docs: `http://localhost:8000/docs`  
WebSocket: `ws://localhost:8000/ws`

### 4) Run standalone inference benchmark/demo (optional)

```bash
python main_infer.py
```

### 5) Generate evaluation report (optional)

```bash
python evaluation/report.py
```

---

## API Summary

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Dashboard UI (`dashboard.html`) |
| GET | `/ping` | Liveness + mode + connected client count |
| GET | `/state` | Full current state snapshot |
| GET | `/poll` | Same as `/state` |
| POST | `/scenario` | Set simulator mode (`normal`, `cavitation`, `bearing_wear`, `dry_run`) |
| POST | `/reset` | Reset simulator to `normal` |
| PATCH | `/config` | Update `broadcast_hz` and `noise_pct` at runtime |
| GET | `/unity` | Structured Unity-friendly payload |
| POST | `/throttle` | Set flow throttle factor (`0.0` to `1.5`) |
| GET | `/history` | Last 60 state snapshots |
| WS | `/ws` | Real-time full-state stream |
| POST | `/api/chat` | AI diagnostic response (Anthropic if key set, otherwise mock) |

---

## Training and Evaluation Notes

- Isolation Forest is trained unsupervised on normal-class features.
  It does not explicitly learn a manifold; it models normal operating regions implicitly through recursive random partitioning, where anomalous points require fewer splits to isolate.
- The anomaly score is based on ensemble path-length behavior and is normalized for runtime decisioning.
- Random Forest is a supervised 5-class classifier on extracted window features.
  Class probabilities are posterior estimates derived from tree-vote distributions across the ensemble.
- LSTM predicts RUL from sequential sensor windows.
  The architecture uses channel-wise sensor gating and temporal attention to emphasize diagnostically salient signals and timesteps.
- `evaluation/report.py` reports:
  - IF: ROC-AUC, average precision
  - RF: accuracy, macro-F1, confusion matrix
  - LSTM: MAE/RMSE (hours)

### Fault Signature Notes (precision)

- Cavitation is treated as broadband spectral excitation with elevated mid/high-frequency energy from bubble-collapse dynamics; it is not modeled as ideal white noise.
- Misalignment is characterized by strong 1x and 2x shaft-frequency harmonics, with possible higher-order harmonics as severity increases.

### Why Hybrid Instead of Monolithic

The system decomposes the problem into orthogonal tasks:

- Unsupervised anomaly detection (Isolation Forest)
- Supervised fault typing (Random Forest)
- Temporal prognostics (LSTM RUL)

This modular design improves interpretability, reduces dependence on fully labeled fault histories, and allows independent tuning and validation of each subsystem.

### Model Identity and Portability

Recommended deployable model identity:

- `HydroX Advanced ML Pipeline`

Legacy compatibility model:

- `Legacy PumpAnomalyDetector` (`ml_model.py` + `pump_model.pkl`)

For production-like deployment, use the advanced pipeline artifacts below.

Required files to run the model on another machine:

- Code entrypoint: `main.py` (API runtime) or `main_infer.py` (direct inference demo)
- Python dependencies: `requirements.txt`
- Runtime config: `config.json`
- Threshold config: `configs/threshold.json`
- Advanced model artifacts:
  - `models/isolation_forest.pkl`
  - `models/fault_classifier.pkl`
  - `models/rul_lstm.pt`
  - `models/shared_latent.pt`
  - `models/fusion_meta.pkl`

### Single-File Distribution Option

There is no single monolithic model weight file in the current architecture. The system is an ensemble by design (IF + RF + LSTM + latent encoder + fusion), so artifacts are stored separately.

To make deployment easier, package these files into one distributable bundle (for example, `hydrox_model_bundle.zip`) and load from that bundle at startup. This preserves modular training while providing a one-file handoff for external environments.

Create the bundle:

```bash
python model_bundle.py pack --output hydrox_model_bundle.zip
```

Extract the bundle on another machine (inside repo root):

```bash
python model_bundle.py unpack --bundle hydrox_model_bundle.zip
```

Startup behavior:

- If advanced model files are missing and `hydrox_model_bundle.zip` exists in repo root, `main.py` automatically extracts and loads it.
- You can override bundle path with env var `HYDROX_MODEL_BUNDLE`.

---

## Project Structure

```text
.
|- main.py
|- main_train.py
|- main_infer.py
|- sensor_sim.py
|- health_engine.py
|- ml_model.py
|- pipeline/
|  |- inference_engine.py
|  |- features.py
|  |- buffer.py
|  |- fault_classifier.py
|  '- rul_lstm.py
|- training/
|  |- generate_data.py
|  '- train_all.py
|- evaluation/
|  |- report.py
|  '- ablation_study.py
|- models/
|- dashboard.html
|- config.json
'- requirements.txt
```

---

## Deployment Notes

- Run `main_train.py` at least once before relying on advanced pipeline outputs.
- If `models/` artifacts are missing, `main.py` continues with fallback behavior where applicable.
- `REPLAY_MODE=1` can be used with `replay.json` for deterministic demonstrations.
- For external sharing, prefer shipping one bundle that includes model artifacts + `configs/threshold.json` + `config.json`.
