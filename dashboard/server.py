# dashboard/server.py
# FedForensic — FastAPI REST Backend
# Start: uvicorn dashboard.server:app --host 0.0.0.0 --port 8000 --reload
# Web SOC UI:  http://localhost:8000
# Streamlit:   http://localhost:8501  (run separately: streamlit run dashboard/app.py)

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

ROOT          = Path(__file__).resolve().parent.parent
MODELS_DIR    = ROOT / "models"
PROCESSED_DIR = ROOT / "data" / "processed"
WEB_DIR       = Path(__file__).resolve().parent / "web"

sys.path.insert(0, str(ROOT))
from src.parser import pcap_to_ml_features, get_pcap_summary, ML_FEATURES  # noqa: E402
from src.model_assessment import INCONCLUSIVE, assess_predictions, load_detection_profiles  # noqa: E402
from src.llm_analyst import (  # noqa: E402
    OllamaStreamError,
    get_ollama_status,
    build_forensic_context,
    explain_attack_with_ollama,
    stream_explain_with_ollama,
)
from src.federated import (  # noqa: E402
    CLASS_NAMES,
    EDGE_NODE_PROFILES,
    EPSILON,
    ROUND_TREES,
    TREES_PER_CLIENT,
    FederatedForestClassifier,
    add_dp_noise_to_forest,
    fedavg_random_forest,
    load_federated_model,
    split_into_clients,
    train_local_model,
)
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, classification_report  # noqa: E402
from pydantic import BaseModel  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Domain knowledge: class names, kill chain metadata
# ─────────────────────────────────────────────────────────────────────────────
KILL_CHAIN_META = {
    "Reconnaissance":  {"stage": 1, "icon": "🔍", "color": "#f59e0b", "short": "Recon",    "severity": 3},
    "WebAttack":       {"stage": 2, "icon": "🌐", "color": "#ec4899", "short": "Web Atk",  "severity": 6},
    "C2_Botnet":       {"stage": 3, "icon": "📡", "color": "#8b5cf6", "short": "C2/Botnet","severity": 8},
    "LateralMovement": {"stage": 4, "icon": "↔",  "color": "#f97316", "short": "Lateral",  "severity": 7},
    "Exfiltration":    {"stage": 5, "icon": "📤", "color": "#3b82f6", "short": "Exfil",    "severity": 9},
    "DDoS":            {"stage": 6, "icon": "💥", "color": "#ef4444", "short": "DDoS",     "severity": 5},
    "Benign":          {"stage": 0, "icon": "✓",  "color": "#10b981", "short": "Benign",   "severity": 0},
}

app = FastAPI(title="FedForensic API", version="1.0.0", docs_url="/api/docs")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def _no_cache_frontend(request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response

# ─────────────────────────────────────────────────────────────────────────────
# Model cache — loaded once on startup, shared for all requests
# ─────────────────────────────────────────────────────────────────────────────
_models: dict = {}
ModelMode = Literal["master", "federated"]


def _load_models() -> dict:
    global _models
    if _models:
        return _models
    try:
        models = {
            "master":  joblib.load(MODELS_DIR / "model_master.joblib"),
            "scaler":  joblib.load(MODELS_DIR / "scaler.joblib"),
            "encoder": joblib.load(MODELS_DIR / "label_encoder.joblib"),
        }
        federated_path = MODELS_DIR / "model_federated.joblib"
        if federated_path.exists():
            try:
                models["federated"] = load_federated_model(federated_path)
            except Exception as exc:
                print(f"[FedForensic] Warning: Federated model could not be loaded ({exc}).")

        modes = [mode for mode in ("master", "federated") if mode in models]
        models["detection_profiles"] = load_detection_profiles(PROCESSED_DIR, MODELS_DIR, modes)
        print("[FedForensic] Classifiers ready:", ", ".join(modes))
        _models = models
        return _models
    except Exception as exc:
        raise RuntimeError(f"Model load failed: {exc}") from exc


@app.on_event("startup")
async def on_startup():
    _load_models()


# ─────────────────────────────────────────────────────────────────────────────
# Core inference pipeline
# ─────────────────────────────────────────────────────────────────────────────
def _get_feature_list() -> list[str]:
    feat_path = PROCESSED_DIR / "features_used.txt"
    if feat_path.exists():
        return [l.strip() for l in feat_path.read_text().splitlines() if l.strip()]
    return ML_FEATURES


def _infer(df: pd.DataFrame, models: dict, model_mode: ModelMode = "master") -> pd.DataFrame:
    if model_mode not in ("master", "federated") or model_mode not in models:
        raise ValueError(f"Classifier mode '{model_mode}' is unavailable.")

    scaler = models["scaler"]
    feature_list = list(scaler.feature_names_in_) if hasattr(scaler, "feature_names_in_") else _get_feature_list()
    available = [c for c in feature_list if c in df.columns]
    if len(available) < 5:
        raise ValueError(f"Only {len(available)} recognized feature columns found (need ≥5). "
                         "Make sure you're uploading a CIC-IoT 2023 formatted CSV.")

    X = df[available].copy()
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(0, inplace=True)

    # Keep as DataFrame so sklearn receives named features → no UserWarning
    X_sc       = pd.DataFrame(scaler.transform(X), columns=available)
    classifier = models[model_mode]
    y_proba    = classifier.predict_proba(X_sc)
    y_pred     = (classifier.classes_[y_proba.argmax(axis=1)]
                  if isinstance(classifier, FederatedForestClassifier) else classifier.predict(X_sc))
    model_scores = y_proba.max(axis=1)
    candidates = [CLASS_NAMES[p] for p in y_pred]
    confidence = model_scores
    reasons = np.full(len(df), "", dtype=object)
    if "detection_profiles" in models:
        input_kind = "capture" if "_flow_start_epoch" in df.columns else "csv"
        confidence, reasons = assess_predictions(
            X_sc, model_scores, models["detection_profiles"].get(model_mode), input_kind=input_kind
        )
    categories = [INCONCLUSIVE if reason else candidate for reason, candidate in zip(reasons, candidates)]

    if "_flow_start_epoch" in df.columns:
        timestamps = [
            datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(timespec="milliseconds")
            for epoch in df["_flow_start_epoch"]
        ]
    else:
        base_time = datetime.now().replace(microsecond=0)
        timestamps = [(base_time + timedelta(seconds=i * 0.5)).isoformat() for i in range(len(df))]

    events = pd.DataFrame({
        "timestamp":  timestamps,
        "predicted":  categories,
        "confidence": np.where(reasons == "", confidence, 0.0).round(4).tolist(),
        "severity":   [KILL_CHAIN_META.get(c, {}).get("severity", 0) for c in categories],
        "stage":      [KILL_CHAIN_META.get(c, {}).get("stage", 0) for c in categories],
        "color":      [KILL_CHAIN_META.get(c, {}).get("color", "#888") for c in categories],
        "icon":       [KILL_CHAIN_META.get(c, {}).get("icon", "?") for c in categories],
    })
    if "detection_profiles" in models:
        events["candidate"] = candidates
        events["model_score"] = model_scores.round(4)
        events["assessment_reason"] = reasons
    events.attrs["model_mode"] = model_mode
    other_mode = "federated" if model_mode == "master" else "master"
    if other_mode in models:
        other_predictions = models[other_mode].predict(X_sc)
        events.attrs["federated_agreement_pct"] = round(float(np.mean(y_pred == other_predictions)) * 100, 2)
    return events


def _generate_narrative(kc: dict, total: int, attacks: int, threat_level: str,
                        inconclusive: int = 0) -> str:
    """Build a plain-text narrative for the analysis — used when no saved file exists."""
    ts   = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    pct  = round(attacks / total * 100, 1) if total else 0
    lines = [
        f"FedForensic — Incident Analysis Report",
        f"Generated  : {ts}",
        f"",
        f"THREAT LEVEL   : {threat_level}",
        f"Flows analyzed : {total:,}",
        f"Model alerts   : {attacks:,} ({pct}% of flows)",
        f"Inconclusive   : {inconclusive:,}",
        f"Kill chain     : {len(kc)} of 6 stages detected",
        "",
        "─" * 44,
        "  STAGE-BY-STAGE BREAKDOWN",
        "─" * 44,
    ]
    if inconclusive:
        lines.extend(["", "Review inconclusive flows against packet evidence and the host's normal traffic."])
    for cat, info in sorted(kc.items(), key=lambda x: x[1]["stage"]):
        lines += [
            "",
            f"  [{info['stage']}] {info['icon']}  {cat}",
            f"      Events     : {info['count']:,}",
            f"      Confidence : {info['confidence'] * 100:.1f}%",
            f"      Severity   : {'█' * info['severity']}{'░' * (10 - info['severity'])} {info['severity']}/10",
        ]
    lines += [
        "",
        "─" * 44,
        "  RECOMMENDED ACTIONS",
        "─" * 44,
    ]
    actions = {
        "Reconnaissance":  "  • Block scanning IPs — review firewall ingress rules",
        "WebAttack":       "  • Patch exposed web services — review WAF policies",
        "C2_Botnet":       "  • ISOLATE affected endpoints immediately",
        "LateralMovement": "  • Segment internal networks — rotate credentials",
        "Exfiltration":    "  • Block outbound to identified destinations",
        "DDoS":            "  • Activate rate-limiting — contact upstream provider",
    }
    for cat in kc:
        if cat in actions:
            lines.append(actions[cat])
    lines += ["", "─" * 44, "  END OF REPORT", "─" * 44]
    return "\n".join(lines)


def _build_response(events: pd.DataFrame, source: str, pcap_info=None,
                    *, evidence_sha256: str | None = None,
                    filename: str | None = None) -> dict:
    attack = events[events["predicted"].isin(CLASS_NAMES[1:])]
    inconclusive = events[events["predicted"] == INCONCLUSIVE]

    # Build kill chain summary from events
    kc_out: dict = {}
    for cat, meta in KILL_CHAIN_META.items():
        if cat == "Benign":
            continue
        rows = attack[attack["predicted"] == cat]
        if rows.empty:
            continue
        kc_out[cat] = {
            "stage":      meta["stage"],
            "icon":       meta["icon"],
            "color":      meta["color"],
            "short":      meta["short"],
            "count":      int(len(rows)),
            "confidence": round(float(rows["confidence"].mean()), 4),
            "severity":   meta["severity"],
        }
    kc_out = dict(sorted(kc_out.items(), key=lambda x: x[1]["stage"]))

    max_sev = max((v["severity"] for v in kc_out.values()), default=0)
    threat_level = (
        "CRITICAL" if max_sev >= 8 else
        "HIGH"     if max_sev >= 6 else
        "MEDIUM"   if max_sev >= 4 else
        "REVIEW"   if not kc_out and len(inconclusive) else
        "LOW"
    )
    avg_conf  = round(float(attack["confidence"].mean()), 4) if len(attack) else 0.0
    total     = int(len(events))
    atk_count = int(len(attack))

    # Top alerts (highest severity first, cap at 500 for JSON size)
    events_sorted = pd.concat([attack.nlargest(500, "severity"), inconclusive,
                               events[events["predicted"] == "Benign"]]).head(500)
    events_out    = events_sorted.to_dict(orient="records")

    return {
        "source":          source,
        "filename":        filename,
        "evidence_sha256": evidence_sha256,
        "model_mode":      events.attrs.get("model_mode", "master"),
        "federated_agreement_pct": events.attrs.get("federated_agreement_pct"),
        "threat_level":    threat_level,
        "total_flows":     total,
        "attack_count":    atk_count,
        "benign_count":    int((events["predicted"] == "Benign").sum()),
        "inconclusive_count": len(inconclusive),
        "review_reasons":  inconclusive["assessment_reason"].value_counts().to_dict()
                           if "assessment_reason" in inconclusive else {},
        "avg_confidence":  avg_conf,
        "stages_detected": len(kc_out),
        "kill_chain":      kc_out,
        "events":          events_out,
        "narrative":       _generate_narrative(kc_out, total, atk_count, threat_level, len(inconclusive)),
        "pcap_info":       pcap_info,
        "analyzed_at":     datetime.now().isoformat(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# API Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    models = _models
    return {
        "status":           "ok" if models else "degraded",
        "master_loaded":    "master" in models,
        "federated_loaded": "federated" in models,
        "calibrated_models": sorted(models.get("detection_profiles", {})),
        "total_models":     sum(mode in models for mode in ("master", "federated")),
    }


@app.post("/api/analyze")
async def analyze_csv(file: UploadFile = File(...), model_mode: ModelMode = "master"):
    """Analyze an uploaded CSV of network flow features."""
    filename = file.filename or ""
    if not filename.lower().endswith(".csv"):
        raise HTTPException(400, "Only .csv files accepted here.")

    models = _models_for_mode(model_mode)
    content = await file.read()

    try:
        df = pd.read_csv(io.BytesIO(content))
        events = _infer(df, models, model_mode)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Analysis error: {exc}")

    return _build_response(events, "csv", filename=filename,
                           evidence_sha256=hashlib.sha256(content).hexdigest())


@app.post("/api/analyze/pcap")
async def analyze_pcap(file: UploadFile = File(...), model_mode: ModelMode = "master"):
    """Analyze a raw PCAP capture — reconstructs flows, extracts features, runs models."""
    filename = file.filename or ""
    if not filename.lower().endswith((".pcap", ".pcapng", ".cap")):
        raise HTTPException(400, "Only .pcap / .pcapng / .cap files accepted here.")

    models = _models_for_mode(model_mode)
    return _analyze_pcap_bytes(await file.read(), filename, models, model_mode)


def _models_for_mode(model_mode: ModelMode) -> dict:
    models = _load_models()
    if model_mode not in models:
        raise HTTPException(503, "The selected classifier is unavailable on this server.")
    return models


def _analyze_pcap_bytes(content: bytes, filename: str, models: dict, model_mode: ModelMode) -> dict:
    suffix = "." + filename.lower().rsplit(".", 1)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        tmp_path = tmp.name

    try:
        df_feat   = pcap_to_ml_features(tmp_path)
        pcap_info = get_pcap_summary(df_feat)
    except Exception as exc:
        raise HTTPException(400, f"PCAP parsing error: {exc}")
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    try:
        events = _infer(df_feat, models, model_mode)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    return _build_response(events, "pcap", pcap_info=pcap_info, filename=filename,
                           evidence_sha256=hashlib.sha256(content).hexdigest())


@app.get("/api/federated")
def federated_summary():
    """Return the latest simulation or the bundled benchmark and HTTP audit."""
    latest_simulation = getattr(app.state, "federated_simulation", None)
    if latest_simulation is not None:
        return latest_simulation

    fed_path = PROCESSED_DIR / "federated_results.json"
    if not fed_path.exists():
        raise HTTPException(404, "Federated results not found. Run `python src/federated.py` first.")

    data = json.loads(fed_path.read_text(encoding="utf-8"))
    http_path = PROCESSED_DIR / "fl_http_summary.json"
    data["http_audit"] = (
        json.loads(http_path.read_text(encoding="utf-8")) if http_path.exists() else None
    )
    plot_path = PROCESSED_DIR / "plot_11_federated_comparison.png"
    data["plot_url"] = "/api/federated/plot" if plot_path.exists() else None
    data["dataset"] = "cic_iot_2023"
    return data


@app.get("/api/federated/plot")
def federated_plot():
    """Serve the Federated Learning comparison chart PNG."""
    plot_path = PROCESSED_DIR / "plot_11_federated_comparison.png"
    if not plot_path.exists():
        raise HTTPException(404, "Federated comparison plot not found.")
    return FileResponse(str(plot_path), media_type="image/png")


class FederatedSimRequest(BaseModel):
    epsilon: float = EPSILON


def _federated_demo_data():
    """Generate repeatable feature rows with overlapping classes and a held-out split."""
    rng = np.random.default_rng(42)
    centers = np.zeros((len(CLASS_NAMES), len(ML_FEATURES)))
    centers[:, :8] = rng.normal(scale=1.4, size=(len(CLASS_NAMES), 8))

    y_train = pd.Series(np.repeat(np.arange(len(CLASS_NAMES)), 180))
    y_test = pd.Series(np.repeat(np.arange(len(CLASS_NAMES)), 70))
    X_train = pd.DataFrame(
        centers[y_train] + rng.normal(size=(len(y_train), len(ML_FEATURES))), columns=ML_FEATURES,
    )
    X_test = pd.DataFrame(
        centers[y_test] + rng.normal(size=(len(y_test), len(ML_FEATURES))), columns=ML_FEATURES,
    )
    return split_into_clients(X_train, y_train, verbose=False), X_test, y_test


def _federated_scores(y_test, predictions):
    report = classification_report(
        y_test, predictions, labels=range(len(CLASS_NAMES)), target_names=CLASS_NAMES,
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "per_class": {name: round(float(report[name]["f1-score"]), 4) for name in CLASS_NAMES},
    }


def _federated_baselines(clients, X_test, y_test):
    X_train = pd.concat([X for X, _ in clients], ignore_index=True)
    y_train = pd.concat([y for _, y in clients], ignore_index=True)
    central_model = RandomForestClassifier(
        n_estimators=len(clients) * TREES_PER_CLIENT, max_depth=15,
        class_weight="balanced", n_jobs=-1, random_state=42,
    ).fit(X_train, y_train)

    local_nodes = []
    for prof, (X_c, y_c) in zip(EDGE_NODE_PROFILES, clients):
        model = train_local_model(prof["node_id"], X_c, y_c, round_idx=0, verbose=False)
        predictions = model.predict(X_test)
        known = set(y_c.unique())
        local_nodes.append({
            "node_id": prof["node_id"],
            "name": prof["name"],
            "desc": prof["desc"],
            "n_rows": len(X_c),
            "known_classes": [name for i, name in enumerate(CLASS_NAMES) if i in known],
            "unseen_classes": [name for i, name in enumerate(CLASS_NAMES) if i not in known],
            "local_only_accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "local_only_f1": round(float(f1_score(y_test, predictions, average="weighted", zero_division=0)), 4),
        })

    return _federated_scores(y_test, central_model.predict(X_test)), local_nodes


@app.post("/api/federated/simulate")
def federated_simulate(req: FederatedSimRequest):
    """Run three rounds of Non-IID FedAvg + Laplace DP on local or demo data."""
    if not 0.01 <= req.epsilon <= 20:
        raise HTTPException(400, "epsilon must be between 0.01 and 20.0")

    clients_dir = ROOT / "data" / "clients"
    x_test_path = PROCESSED_DIR / "X_test.csv"
    y_test_path = PROCESSED_DIR / "y_test.csv"
    client_paths = [clients_dir / f"{prof['slug']}.csv" for prof in EDGE_NODE_PROFILES]
    base_data = {}
    if all(path.is_file() for path in [x_test_path, y_test_path, *client_paths]):
        dataset = "cic_iot_2023"
        X_test = pd.read_csv(x_test_path)
        y_test = pd.read_csv(y_test_path).iloc[:, 0]
        clients = []
        for path in client_paths:
            frame = pd.read_csv(path)
            clients.append((frame.drop(columns=["label"]), frame["label"].astype(int)))

        fed_path = PROCESSED_DIR / "federated_results.json"
        if fed_path.is_file():
            base_data = json.loads(fed_path.read_text(encoding="utf-8"))
    else:
        dataset = "synthetic_demo"
        clients, X_test, y_test = _federated_demo_data()

    centralized = base_data.get("centralized")
    local_nodes = base_data.get("local_nodes")
    if not centralized or not local_nodes:
        centralized, local_nodes = _federated_baselines(clients, X_test, y_test)

    global_model = None
    round_history = []
    for r_idx, nt in enumerate(ROUND_TREES, start=1):
        noisy_batch = []
        for prof, (X_c, y_c) in zip(EDGE_NODE_PROFILES, clients):
            m = train_local_model(prof["node_id"], X_c, y_c, n_trees=nt, round_idx=r_idx, verbose=False)
            noisy_batch.append(
                add_dp_noise_to_forest(m, epsilon=req.epsilon, seed=1000 * r_idx + prof["node_id"])
            )
        global_model = fedavg_random_forest(noisy_batch, existing_global=global_model, n_classes=len(CLASS_NAMES))
        predictions = global_model.predict(X_test)
        round_history.append({
            "round": r_idx,
            "total_trees": global_model.n_estimators,
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "f1": round(float(f1_score(y_test, predictions, average="weighted", zero_division=0)), 4),
        })

    federated = _federated_scores(y_test, predictions)
    accuracy_delta = federated["accuracy"] - centralized["accuracy"]
    avg_local = float(np.mean([node["local_only_accuracy"] for node in local_nodes]))
    results = {
        "dataset": dataset,
        "config": {
            **base_data.get("config", {}),
            "epsilon": req.epsilon,
            "n_clients": len(clients),
            "n_rounds": len(ROUND_TREES),
            "trees_per_client": TREES_PER_CLIENT,
            "total_trees": global_model.n_estimators,
        },
        "centralized": centralized,
        "federated": federated,
        "local_nodes": local_nodes,
        "round_history": round_history,
        "privacy_accuracy_tradeoff": {
            "accuracy_delta": round(accuracy_delta, 4),
            "f1_delta": round(federated["f1"] - centralized["f1"], 4),
            "privacy_cost_pct": round(abs(accuracy_delta) * 100, 2),
            "avg_local_acc": round(avg_local, 4),
            "federation_gain_pct": round((federated["accuracy"] - avg_local) * 100, 2),
        },
        "generated_at": datetime.now().isoformat(),
        "http_audit": None,
        "plot_url": None,
    }
    app.state.federated_simulation = results
    return results


class AIExplainRequest(BaseModel):
    model: str | None = None
    question: str | None = None
    threat_level: str = "UNKNOWN"
    total_flows: int = 0
    attack_count: int = 0
    inconclusive_count: int = 0
    avg_confidence: float = 0.0
    kill_chain: dict = {}
    events: list = []
    pcap_info: dict | None = None


@app.get("/api/ai/status")
def ai_status():
    """Check whether local Ollama daemon is online and return installed models."""
    return get_ollama_status()


def _resolve_ollama_model(model: str | None) -> str:
    if model and model.strip():
        return model.strip()
    status = get_ollama_status()
    if not status["online"]:
        raise HTTPException(503, "Ollama is offline. Start it with ollama serve.")
    if not status["models"]:
        raise HTTPException(503, "Ollama is online. Install a local model before requesting an explanation.")
    return status["models"][0]


@app.post("/api/ai/explain")
def ai_explain(req: AIExplainRequest):
    """Use local Ollama LLM to explain the current attack, DPI & FL telemetry."""
    fed_path = PROCESSED_DIR / "federated_results.json"
    fed_info = json.loads(fed_path.read_text(encoding="utf-8")) if fed_path.exists() else None

    context = build_forensic_context(
        kill_chain=req.kill_chain,
        total_flows=req.total_flows,
        attack_count=req.attack_count,
        inconclusive_count=req.inconclusive_count,
        threat_level=req.threat_level,
        avg_confidence=req.avg_confidence,
        top_alerts=req.events[:6],
        pcap_info=req.pcap_info,
        federated_info=fed_info,
    )
    result = explain_attack_with_ollama(
        model=_resolve_ollama_model(req.model),
        context=context,
        question=req.question,
    )
    if not result.get("ok"):
        raise HTTPException(503, result.get("error", "Ollama unavailable"))
    return result


@app.post("/api/ai/explain/stream")
def ai_explain_stream(req: AIExplainRequest):
    """Stream Ollama tokens live to the browser so responses appear immediately."""
    fed_path = PROCESSED_DIR / "federated_results.json"
    fed_info = json.loads(fed_path.read_text(encoding="utf-8")) if fed_path.exists() else None

    context = build_forensic_context(
        kill_chain=req.kill_chain,
        total_flows=req.total_flows,
        attack_count=req.attack_count,
        inconclusive_count=req.inconclusive_count,
        threat_level=req.threat_level,
        avg_confidence=req.avg_confidence,
        top_alerts=req.events[:6],
        pcap_info=req.pcap_info,
        federated_info=fed_info,
    )
    model = _resolve_ollama_model(req.model)

    def stream():
        try:
            for token in stream_explain_with_ollama(model=model, context=context, question=req.question):
                yield json.dumps({"text": token}, ensure_ascii=False) + "\n"
        except OllamaStreamError as exc:
            yield json.dumps({"error": str(exc)}, ensure_ascii=False) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


# Serve the frontend — must be mounted LAST so API routes take priority
app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="static")


if __name__ == "__main__":
    uvicorn.run("dashboard.server:app", host="0.0.0.0", port=8000, reload=True, reload_dirs=[str(ROOT)])
