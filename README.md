# FedForensic

> **Privacy-Preserving Federated Network Forensics & Attack Timeline Reconstruction for IoT Networks**
> 7 specialist ML models · Non-IID FedAvg + Differential Privacy · Wire-Level DPI (MQTT/CoAP/HTTP) · Local Ollama AI · Unified FastAPI SOC Dashboard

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
3. **Detect** — 8 ML models classify every flow into one of 7 threat categories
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
        ┌───────────────────────┐
        │   8 ML Models         │
        │  ┌─────────────────┐  │
        │  │ Master RF (7-class) │  ← primary classifier
        │  │ model_ddos      │  │  ← Random Forest
        │  │ model_recon     │  │  ← Random Forest
        │  │ model_c2        │  │  ← Isolation Forest
        │  │ model_lateral   │  │  ← Random Forest
        │  │ model_exfil     │  │  ← XGBoost
        │  │ model_web       │  │  ← XGBoost
        │  │ model_malware   │  │  ← Isolation Forest
        │  └─────────────────┘  │
        └───────────────────────┘
                    │
                    ▼
         src/timeline.py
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

Run the standalone Non-IID simulation OR the live 6-process HTTP server + 5 client demo:
```powershell
venv\Scripts\activate
python src\federated.py             # Generates isolated data/clients/*.csv + Non-IID benchmark
python src\run_federated_demo.py    # Starts FastAPI FL server (:8001) + 5 HTTP edge clients
```

*(You can also connect a real local PCAP capture as a node: `python src\fl_client.py --node 6 --pcap path\to\capture.pcap`)*

---

## Quick Start

### 1. Clone & Set Up

```powershell
git clone <repo-url>
cd network-forensics

# Create virtual environment
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Unified SOC Dashboard

```powershell
# Optional: ensure Ollama is running locally for AI attack explanations
ollama serve

venv\Scripts\activate
uvicorn dashboard.server:app --host 0.0.0.0 --port 8000 --reload
```

Open **http://localhost:8000** in your browser (API docs at **http://localhost:8000/api/docs**).

> The dashboard auto-loads demo data. Upload your own `.pcap` or `.csv` to analyze live traffic with full DPI and Ollama AI explanations.

### 3. Analyze a PCAP File (CLI)

```powershell
# Extract 35 ML features from a raw PCAP capture
python src\parser.py path\to\capture.pcap

# Output: data/processed/pcap_features.csv (ready for model input)
```

---

## Dashboard Usage

| Action | How |
|---|---|
| **Upload File** | Click **Upload File** → select `.csv` (CICFlowMeter) or `.pcap`/`.pcapng` (auto DPI + ML) |
| **View Kill Chain & Alerts** | Interactive 6-stage Kill Chain, 4 Chart.js charts, and `#alerts` sortable table |
| **Explain with Ollama** | Pick your local model and click **Explain Attack**, **Mitigations**, or **DPI & IoT Risk** |
| **Federated Metrics** | Scroll to `#federated` to inspect Non-IID isolated node vs Global DP-FedAvg results |
| **Export Report / CSV** | Export full incident report (Print-to-PDF) or download alert events CSV |

> **No data uploaded?** The dashboard displays a pre-analyzed demo showing a 6/6 Kill Chain attack scenario.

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
│   ├── run_federated_demo.py      ← Launches 1 FL server + 5 isolated HTTP client processes
│   └── sniffer.py                 ← Live packet sniffer + real-time classification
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
- Dashboard model loading: ~500MB RAM for all models combined
- Inference on 1,700 flows takes < 2 seconds

---

## Author

**Harshal** — FedForensic Project, 2026
