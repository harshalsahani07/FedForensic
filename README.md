# FedForensic

> **Privacy-Preserving Federated Network Forensics & Attack Timeline Reconstruction for IoT Networks**
> Centralized RF and Federated + DP · Wire-Level DPI (MQTT/CoAP/HTTP) · Local Ollama AI · Unified FastAPI SOC Dashboard

[![Python](https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-SOC%20Dashboard-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-f89422?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.x-189fdd)](https://xgboost.readthedocs.io)
[![Dataset](https://img.shields.io/badge/Dataset-CIC--IoT%202023-blue)](https://www.kaggle.com/datasets/mdabdulalemo/cic-iot-dataset2023-updated-2024-10-08)
[![SDG](https://img.shields.io/badge/SDG-9%20%7C%2016-4CAF50)](https://sdgs.un.org)

---

## What This Tool Does

1. **Ingest** — Upload a `.pcap` / `.pcapng` raw packet capture OR a pre-computed `.csv` flow file
2. **Parse** — PCAP files are automatically reconstructed into network flows with 35 ML-ready features (matching CIC-IoT 2023 format)
3. **Detect** — Choose Centralized RF or Federated + DP to classify flows. Calibration flags unsupported or uncertain predictions for review.
4. **Map** — Detected threats are mapped onto the **Lockheed Martin Cyber Kill Chain** (6 stages)
5. **Federate** — Training runs across 5 Non-IID IoT edge nodes over HTTP using **Class-Aware FedAvg + Laplace DP** — 0 raw rows ever leave the edge device
6. **Explain & Report** — Unified FastAPI SOC dashboard (`http://localhost:8000`) shows Kill Chain, Chart.js graphs, DPI payload table, **local Ollama AI attack explanation**, Federated Learning comparison, and PDF/CSV export

---

## System Architecture

```
Raw Network Traffic
      │
      ├─── .pcap / .pcapng ──▶  src/parser.py
      │                           Flow Reconstruction
      │                           35-Feature Extraction
      │
      └─── .csv (CICFlowMeter) ──▶  Direct load
                    │
                    ▼
         src/features.py  (StandardScaler)
                    │
                    ▼
        Centralized RF or Federated + DP
        Calibration and review checks
                    │
                    ▼
         Kill Chain Mapper (6 stages)
         Attack Narrative Generator
                    │
                    ▼
         dashboard/server.py + dashboard/web/  (Unified SOC Dashboard :8000)
         ┌────────────────────────────────────────────┐
         │  Kill Chain + 4 Interactive Charts         │
         │  DPI Decoded IoT Frames (MQTT/CoAP/HTTP)   │
         │  Alert Table (#alerts) & Incident Narrative│
         │  Local Ollama AI Attack Explainer          │
         │  Non-IID Federated Learning + DP Metrics   │
         │  PDF / CSV Export                          │
         └────────────────────────────────────────────┘
```

---

## Federated Learning Architecture

**Core thesis:** Raw IoT network traffic never leaves the edge device. Only DP-noised model weights are shared across HTTP.

### Non-IID Heterogeneous Edge Profiles (Why Federation Is Required)
In real deployments, each gateway sees different attacks:
- **Node 1 (Smart Home Router):** `Benign`, `C2_Botnet`, `DDoS` → Local-only Acc: **42.79%**
- **Node 2 (Web DMZ Gateway):** `Benign`, `Reconnaissance`, `WebAttack` → Local-only Acc: **38.10%**
- **Node 3 (Industrial Factory LAN):** `Benign`, `Exfiltration`, `LateralMovement` → Local-only Acc: **37.83%**
- **Node 4 (Smart Campus Edge):** `Benign`, `DDoS`, `Reconnaissance` → Local-only Acc: **40.86%**
- **Node 5 (Hospital IoT Segment):** `Benign`, `C2_Botnet`, `Exfiltration`, `LateralMovement`, `WebAttack` → Local-only Acc: **63.31%**

No individual edge node can detect all 7 threat categories alone (**44.58%** average accuracy). By running **Class-Aware FedAvg (Forest Fusion)** with **Laplace Differential Privacy (ε=2.0)** across **3 HTTP communication rounds** (`src/fl_server.py` + 5× `src/fl_client.py`):

| Metric | Avg Isolated Node | Non-IID Federated + DP (HTTP) | Centralized Upper Bound |
|---|---|---|---|
| Accuracy | 44.58% | **84.98%** (**+40.40%** gain) | 88.20% |
| Weighted F1 | — | **85.11%** | 88.37% |
| Raw rows sent to server | — | **0 rows (183.93 MB kept on edge)** | 280,000 rows |
| Model weights uploaded | — | **35.58 MB total across 3 rounds** | — |

The dashboard uses the bundled `models/model_federated.joblib` for **Federated + DP** inference. To rerun the benchmark or the HTTP training demo, first place the [CIC-IoT 2023 source CSVs](#dataset) directly in `data/raw/CIC(iot)/`, or copy the matching `X_train.csv`, `X_test.csv`, `y_train.csv`, and `y_test.csv` into `data/processed/`.

Run these commands from the repository root after installing the dependencies:

```powershell
.\venv\Scripts\python src\features.py           # Run this if starting from source CSVs
.\venv\Scripts\python src\federated.py          # Train the model and generate the five client CSVs
.\venv\Scripts\python src\run_federated_demo.py # Optional: rerun training over HTTP on port 8001
```

The dashboard's **Run 5-Node FedAvg + DP** control works on a fresh clone. It trains on a small, reproducible dataset labeled **Synthetic demo** and uses held-out synthetic rows to calculate the scores. When all five client CSVs and both held-out test CSVs are available locally, the control uses those files for the **CIC-IoT 2023** simulation. The dashboard keeps the latest simulation results until the server restarts.

After retraining with `src/federated.py`, follow the calibration instructions under [Model reliability](#model-reliability) before using the new model in the dashboard. If you regenerated the scaler with `src/features.py`, also rerun `src/models.py` so the centralized classifier uses the same preprocessing.

*(You can also connect a real local PCAP capture as a node: `python src\fl_client.py --node 6 --pcap path\to\capture.pcap`)*

---

## Quick Start

### 1. Clone & Set Up

```powershell
git clone https://github.com/harshalsahani07/FedForensic.git
cd FedForensic

# Create a Python 3.11 virtual environment
py -3.11 -m venv venv

# Install dependencies
.\venv\Scripts\python -m pip install -r requirements.txt
```

### 2. Run the Unified SOC Dashboard

```powershell
.\venv\Scripts\python -m uvicorn dashboard.server:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** in your browser (API docs at **http://localhost:8000/api/docs**).

Select **Federated + DP** and click **Upload File** to try the pretrained model with either sample. `/api/health` reports `federated_loaded: true` when it is ready.

- [IoT sample PCAP](data/processed/demo_iot_attack.pcap) for wire-level MQTT, CoAP, and HTTP inspection.
- [CIC-IoT sample CSV](test_traffic_for_upload.csv) for model alerts, the Kill Chain, and classifier comparison.

For the AI panel, run `ollama list` to check that a model is installed. Start Ollama with `ollama serve` if it is offline. In the dashboard, click **Check Connection**, select an installed model, and click **Explain Attack** after loading evidence.

### Model reliability

The two Random Forest classifiers were trained on CIC-IoT 2023 feature rows. The packet parser computes per-flow measurements with different definitions for several columns. Matching column names alone cannot make a Windows capture equivalent to the training data.

The dashboard calibrates the models' scores and applies a cutoff chosen on held-out CIC-IoT rows. Inputs outside the training ranges, below the cutoff, or from an unvalidated capture source are **Inconclusive**. Candidate labels and raw scores are available in the CSV export. Wire-decoded DPI remains available for captures and does not automatically create model alerts.

The audit partition contained 23,334 balanced CIC-IoT CSV rows reserved from calibration and cutoff selection. Alert precision requires the predicted attack category to match the label. Coverage is the fraction of rows that received a model verdict.

| Classifier | Alert precision before → after | Benign false alert rate before → after | Coverage after |
|---|---:|---:|---:|
| Centralized RF | 92.55% → 95.30% | 10.74% → 7.11% | 95.93% |
| Federated + DP | 87.74% → 94.80% | 7.23% → 2.46% | 84.32% |

These results apply to the balanced CSV benchmark. Measuring PCAP classification accuracy requires labeled captures processed by the same packet extractor. After replacing a model or its scaler, rebuild the calibration profile from the matching datasets with `.\venv\Scripts\python -m src.model_assessment` and restart the dashboard.

### 3. Analyze a PCAP File (CLI)

```powershell
# Extract 35 ML features from a raw PCAP capture
python src\parser.py path\to\capture.pcap

# Output: data/processed/pcap_features.csv (includes capture timestamps)
```

---

## Dashboard Usage

| Action | How |
|---|---|
| **Upload File** | Click **Upload File** → select `.csv` (CICFlowMeter) or `.pcap`/`.pcapng` (auto DPI + ML) |
| **View Kill Chain & Alerts** | Interactive 6-stage Kill Chain, 4 Chart.js charts, and `#alerts` sortable table |
| **Explain with Ollama** | Pick your local model and click **Explain Attack**, **Mitigations**, or **DPI & IoT Risk** |
| **Federated Metrics** | Open **Federated Learning** from the dashboard to inspect Non-IID isolated node vs Global DP-FedAvg results |
| **Run a Federated Simulation** | Select an ε value and click **Run 5-Node FedAvg + DP** to train five simulated nodes over three rounds |
| **Export Report / CSV** | Export full incident report (Print-to-PDF) or download alert events CSV |

---

## Dataset

| Field | Detail |
|---|---|
| **Name** | CIC-IoT 2023 (Kaggle, updated 2024-10-08) |
| **Source** | [Kaggle Link](https://www.kaggle.com/datasets/mdabdulalemo/cic-iot-dataset2023-updated-2024-10-08) |
| **Size** | 169 CSV files, ~13GB, ~47M rows |
| **Features** | 47 columns per row; 35 selected for ML |
| **Labels** | 34 unique attack types → 7 threat categories |

---

## 7 Threat Categories & Kill Chain Mapping

| Stage | Threat Category | ML Model | Algorithm |
|---|---|---|---|
| 1 | 🔍 Reconnaissance | model_recon | Random Forest |
| 2 | 🌐 Web Attack | model_web | XGBoost |
| 3 | 📡 C2 / Botnet | model_c2 | Isolation Forest |
| 4 | ↔️ Lateral Movement | model_lateral | Random Forest |
| 5 | 📤 Exfiltration | model_exfil | XGBoost |
| 6 | 💥 DDoS / DoS | model_ddos | Random Forest |
| — | 🦠 Malware | model_malware | Isolation Forest |
| — | ✅ Benign | — | — |

---

## Model Performance (Master Classifier)

Evaluated on **70,000 held-out test flows** (10,000 per class):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Benign | 0.843 | 0.891 | 0.866 |
| C2_Botnet | **1.000** | 0.996 | **0.998** |
| DDoS | **1.000** | 0.997 | **0.999** |
| Exfiltration | 0.894 | 0.860 | 0.877 |
| LateralMovement | 0.946 | 0.830 | 0.885 |
| Reconnaissance | 0.929 | 0.826 | 0.874 |
| WebAttack | 0.814 | 0.994 | 0.895 |
| **Overall** | **0.918** | **0.914** | **0.913** |

**Accuracy: 91.4% | F1 (weighted): 91.3%**

---

## 35 ML Features

```
Variance, ack_flag_number, Tot size, Header_Length, Covariance,
flow_duration, Rate, Srate, Drate, IAT, Number, Weight, Radius, Magnitue,
fin_flag_number, syn_flag_number, rst_flag_number, psh_flag_number,
ece_flag_number, cwr_flag_number, ack_count, syn_count, fin_count, rst_count,
TCP, UDP, ICMP, HTTP, DNS, HTTPS, Tot sum, Min, Max, AVG, Std
```

---

## Project Structure

```
network-forensics/
│
├── venv/                          ← Python virtual environment
├── data/
│   ├── raw/
│   │   └── CIC(iot)/              ← 169 CSV source files (~13GB)
│   └── processed/                 ← ML-ready data, plots, events
├── models/                        ← Saved model files (.joblib)
│   ├── model_master.joblib        ← Master 7-class RF (413MB)
│   ├── model_ddos.joblib
│   ├── model_recon.joblib
│   ├── model_c2.joblib
│   ├── model_lateral.joblib
│   ├── model_exfil.joblib
│   ├── model_web.joblib
│   ├── model_malware.joblib
│   ├── scaler.joblib
│   └── label_encoder.joblib
├── src/
│   ├── parser.py                  ← PCAP → flow features + wire-level DPI (MQTT/CoAP/HTTP)
│   ├── llm_analyst.py             ← Local Ollama AI attack explainer (offline/private)
│   ├── features.py                ← Feature engineering pipeline
│   ├── models.py                  ← 7 ML model training scripts
│   ├── timeline.py                ← Kill chain + timeline reconstruction
│   ├── federated.py               ← Non-IID Class-Aware FedAvg + Laplace DP engine
│   ├── fl_server.py               ← FastAPI FL aggregation server (port 8001)
│   ├── fl_client.py               ← Independent edge client node (CSV or PCAP)
│   └── run_federated_demo.py      ← Launches 1 FL server + 5 isolated HTTP client processes
├── dashboard/
│   ├── server.py                  ← Unified FastAPI SOC backend (port 8000)
│   └── web/                       ← HTML/CSS/JS SOC frontend (DPI, Ollama, FL)
├── tests/                         ← Automated pytest suite (pipeline, API, federated, DPI, Ollama)
├── Dockerfile                     ← Multi-stage container build (port 8000)
├── docker-compose.yml             ← Runs unified SOC service on port 8000
├── generate_report.py             ← Markdown project report generator
├── generate_test_csv.py           ← Synthetic CSV generator for testing
├── test_traffic_for_upload.csv    ← Ready-to-upload test file (1,700 flows)
├── requirements.txt
└── Project.md                     ← Live project brain / status tracker
```

---

## Tech Stack

| Category | Tool |
|---|---|
| Language | Python 3.11 |
| Packet parsing | scapy |
| Data processing | pandas, numpy |
| ML | scikit-learn, xgboost |
| Visualization | Chart.js, matplotlib, seaborn |
| Dashboard / API | FastAPI, Uvicorn, Vanilla JS |
| Local AI | Ollama (`http://localhost:11434`) |
| Model saving | joblib |

---

## SDG Alignment

- **SDG 9** — Industry, Innovation & Infrastructure: applying AI to strengthen cybersecurity infrastructure
- **SDG 16** — Peace, Justice & Strong Institutions: enabling detection of malicious network activity

---

## RAM / Hardware Notes

- Trained on Windows, RTX 5060 Ti 16GB VRAM, 16GB DDR5
- Dataset loaded in batches of 5 files (~350MB/batch) — never loads all 169 files at once
- The dashboard loads the centralized and federated classifiers. Specialist models are evaluation artifacts from `src/models.py`.
- Inference on 1,700 flows takes < 2 seconds

---

## Author

**Harshal** — FedForensic Project, 2026
