# src/fl_server.py
# Phase 7 — Real Federated Aggregation Server (FastAPI, Port 8001)
# Goal: Receive DP-noised local models from independent IoT edge clients over HTTP,
#       aggregate them via Class-Aware FedAvg (Forest Fusion), evaluate global
#       accuracy, and NEVER touch or receive raw client network traffic.
#
# Run standalone:
#   uvicorn src.fl_server:app --host 127.0.0.1 --port 8001
#
# Author: Harshal

import io
import os
import sys
import threading
import warnings
from datetime import datetime

import joblib
import pandas as pd
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings('ignore')

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BASE not in sys.path:
    sys.path.insert(0, _BASE)

from src.federated import CLASS_NAMES, fedavg_random_forest

app = FastAPI(title="FedForensic FL Aggregation Server", version="1.0.0")

_LOCK = threading.Lock()
_TEST_DATA = None


def _get_test_data():
    """Lazy-load global held-out test set for server-side round evaluation."""
    global _TEST_DATA
    if _TEST_DATA is not None:
        return _TEST_DATA

    x_path = os.path.join(_BASE, 'data', 'processed', 'X_test.csv')
    y_path = os.path.join(_BASE, 'data', 'processed', 'y_test.csv')
    if os.path.exists(x_path) and os.path.exists(y_path):
        X_test = pd.read_csv(x_path)
        y_test = pd.read_csv(y_path).squeeze()
        _TEST_DATA = (X_test, y_test)
    return _TEST_DATA


def _new_state(expected_clients: int = 5) -> dict:
    return {
        'expected_clients': expected_clients,
        'current_round': 1,
        'round_updates': {},          # node_id -> local_model
        'global_model': None,
        'round_history': [],
        'bytes_weights_received': 0,
        'bytes_raw_kept_private': {},  # node_id -> raw csv size on edge
        'raw_rows_received': 0,        # ALWAYS 0 by protocol design
    }


STATE = _new_state(expected_clients=5)


@app.get("/health")
def health():
    with _LOCK:
        last = STATE['round_history'][-1] if STATE['round_history'] else None
        return {
            'status': 'ok',
            'current_round': STATE['current_round'],
            'expected_clients': STATE['expected_clients'],
            'received_this_round': len(STATE['round_updates']),
            'global_trees': STATE['global_model'].n_estimators if STATE['global_model'] else 0,
            'last_accuracy': last['accuracy'] if last else None,
        }


@app.get("/status")
def status():
    with _LOCK:
        total_private_mb = sum(STATE['bytes_raw_kept_private'].values()) / (1024 ** 2)
        weights_mb = STATE['bytes_weights_received'] / (1024 ** 2)
        return {
            'current_round': STATE['current_round'],
            'expected_clients': STATE['expected_clients'],
            'clients_submitted_this_round': sorted(STATE['round_updates'].keys()),
            'global_trees': STATE['global_model'].n_estimators if STATE['global_model'] else 0,
            'round_history': STATE['round_history'],
            'privacy_audit': {
                'raw_rows_transmitted': STATE['raw_rows_received'],
                'raw_data_kept_on_edge_mb': round(total_private_mb, 2),
                'model_weights_received_mb': round(weights_mb, 2),
            },
        }


@app.post("/reset")
def reset(expected_clients: int = 5):
    if expected_clients < 1:
        raise HTTPException(400, "expected_clients must be >= 1")
    with _LOCK:
        global STATE
        STATE = _new_state(expected_clients=expected_clients)
    return {'status': 'reset', 'expected_clients': expected_clients}


def _process_update(
    node_id: int,
    round_idx: int,
    n_samples: int,
    raw_data_bytes: int,
    epsilon: float,
    payload: bytes,
) -> dict:
    """Validate serialized client weights, aggregate round on quorum, return status."""
    try:
        local_model = joblib.load(io.BytesIO(payload))
    except Exception as exc:
        raise HTTPException(400, f"Invalid serialized model payload: {exc}")

    if not hasattr(local_model, 'estimators_') or not hasattr(local_model, 'predict_proba'):
        raise HTTPException(400, "Uploaded object is not a fitted tree ensemble.")

    with _LOCK:
        if round_idx != STATE['current_round']:
            raise HTTPException(
                409,
                f"Round mismatch: server is on round {STATE['current_round']}, got {round_idx}.",
            )

        STATE['round_updates'][node_id] = local_model
        STATE['bytes_weights_received'] += len(payload)
        STATE['bytes_raw_kept_private'][node_id] = max(
            STATE['bytes_raw_kept_private'].get(node_id, 0), int(raw_data_bytes)
        )

        received = len(STATE['round_updates'])
        expected = STATE['expected_clients']
        aggregated = False
        round_summary = None

        if received >= expected:
            models_batch = [STATE['round_updates'][k] for k in sorted(STATE['round_updates'])]
            STATE['global_model'] = fedavg_random_forest(
                models_batch,
                existing_global=STATE['global_model'],
                n_classes=len(CLASS_NAMES),
            )

            acc, f1 = None, None
            test_data = _get_test_data()
            if test_data is not None:
                X_test, y_test = test_data
                y_pred = STATE['global_model'].predict(X_test)
                acc = round(float(accuracy_score(y_test, y_pred)), 4)
                f1 = round(float(f1_score(y_test, y_pred, average='weighted', zero_division=0)), 4)

            round_summary = {
                'round': STATE['current_round'],
                'participating_nodes': sorted(STATE['round_updates'].keys()),
                'total_trees': STATE['global_model'].n_estimators,
                'accuracy': acc,
                'f1': f1,
                'epsilon': epsilon,
                'completed_at': datetime.now().isoformat(),
            }
            STATE['round_history'].append(round_summary)
            STATE['round_updates'] = {}
            STATE['current_round'] += 1
            aggregated = True

            out_model = os.path.join(_BASE, 'models', 'model_federated.joblib')
            joblib.dump(STATE['global_model'], out_model)

        return {
            'accepted': True,
            'node_id': node_id,
            'round_idx': round_idx,
            'payload_kb': round(len(payload) / 1024.0, 1),
            'received_this_round': expected if aggregated else received,
            'expected_clients': expected,
            'round_aggregated': aggregated,
            'round_summary': round_summary,
        }


@app.post("/submit-update")
async def submit_update(
    node_id: int = Form(...),
    round_idx: int = Form(...),
    n_samples: int = Form(...),
    raw_data_bytes: int = Form(0),
    epsilon: float = Form(1.0),
    file: UploadFile = File(...),
):
    """
    Accept a DP-noised local Random Forest from an edge client.
    Notice there is NO parameter or endpoint anywhere on this server for raw traffic rows.
    """
    payload = await file.read()
    return _process_update(
        node_id=node_id,
        round_idx=round_idx,
        n_samples=n_samples,
        raw_data_bytes=raw_data_bytes,
        epsilon=epsilon,
        payload=payload,
    )


if __name__ == "__main__":
    uvicorn.run("src.fl_server:app", host="127.0.0.1", port=8001, reload=False)
