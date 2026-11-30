# src/fl_client.py
# Phase 7 — Independent IoT Edge Client for Distributed Federated Learning
# Goal: Run on a single edge node (separate OS process). Reads ONLY its own
#       private local CSV (or local PCAP capture), trains a local Random Forest,
#       applies Laplace Differential Privacy locally, and uploads ONLY model
#       weights to src/fl_server.py over HTTP.
#
# Run manually (one terminal per IoT edge node):
#   python src/fl_client.py --node 1 --data data/clients/node_1_smart_home.csv
#   python src/fl_client.py --node 6 --pcap capture.pcap --server http://127.0.0.1:8001
#
# Author: Harshal

import argparse
import glob
import io
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import requests

warnings.filterwarnings('ignore')

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BASE not in sys.path:
    sys.path.insert(0, _BASE)

from src.federated import add_dp_noise_to_forest, train_local_model
from src.parser import ML_FEATURES, pcap_to_ml_features


def load_node_data(data_path: str = None, pcap_path: str = None, node_id: int = 1):
    """
    Load strictly this node's private local dataset.
    Supports either:
      - Pre-partitioned edge CSV (`data/clients/node_X_*.csv`)
      - Raw local `.pcap` / `.pcapng` capture (converted on-device via src/parser.py)
    """
    if pcap_path:
        df_pcap = pcap_to_ml_features(pcap_path)
        scaler_path = os.path.join(_BASE, 'models', 'scaler.joblib')
        scaler = joblib.load(scaler_path)
        X_raw = df_pcap[ML_FEATURES].astype(float)
        X_local = pd.DataFrame(scaler.transform(X_raw), columns=ML_FEATURES)
        # Local benign/capture traffic labeled 0 unless pre-labeled
        y_local = pd.Series(np.zeros(len(X_local), dtype=int))
        raw_bytes = os.path.getsize(pcap_path)
        return X_local, y_local, raw_bytes

    if not data_path:
        pattern = os.path.join(_BASE, 'data', 'clients', f'node_{node_id}_*.csv')
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise FileNotFoundError(
                f"No client CSV found matching {pattern}. Run `python src/federated.py` first."
            )
        data_path = matches[0]

    df = pd.read_csv(data_path)
    y_local = df['label'].astype(int)
    X_local = df.drop(columns=['label'])
    raw_bytes = os.path.getsize(data_path)
    return X_local, y_local, raw_bytes


def wait_for_round(server_url: str, target_round: int, timeout_s: int = 120):
    """Poll server /health until it advances to `target_round`."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        resp = requests.get(f"{server_url}/health", timeout=10)
        resp.raise_for_status()
        info = resp.json()
        if info['current_round'] >= target_round:
            return info
        time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for FL server to reach round {target_round}")


def run_client(
    node_id: int,
    server_url: str = "http://127.0.0.1:8001",
    data_path: str = None,
    pcap_path: str = None,
    round_trees: list = None,
    epsilon: float = 2.0,
):
    if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    if round_trees is None:
        round_trees = [15, 15, 10]

    X_local, y_local, raw_bytes = load_node_data(
        data_path=data_path, pcap_path=pcap_path, node_id=node_id
    )
    print(
        f"[Node {node_id}] Loaded private data: {len(X_local):,} rows "
        f"({raw_bytes / (1024**2):.1f} MB) | classes={sorted(y_local.unique().tolist())}"
    )

    for r_idx, n_trees in enumerate(round_trees, start=1):
        wait_for_round(server_url, target_round=r_idx)

        local_rf = train_local_model(
            node_id, X_local, y_local, n_trees=n_trees, round_idx=r_idx, verbose=False
        )
        dp_rf = add_dp_noise_to_forest(
            local_rf, epsilon=epsilon, seed=1000 * r_idx + node_id
        )

        buf = io.BytesIO()
        joblib.dump(dp_rf, buf)
        buf.seek(0)

        files = {
            'file': (f'node_{node_id}_r{r_idx}.joblib', buf.getvalue(), 'application/octet-stream')
        }
        form_data = {
            'node_id': str(node_id),
            'round_idx': str(r_idx),
            'n_samples': str(len(X_local)),
            'raw_data_bytes': str(raw_bytes),
            'epsilon': str(epsilon),
        }
        resp = requests.post(f"{server_url}/submit-update", data=form_data, files=files, timeout=60)
        resp.raise_for_status()
        res = resp.json()
        print(
            f"[Node {node_id}] Round {r_idx} uploaded DP-noised model "
            f"({res['payload_kb']} KB weights, 0 raw rows sent)"
        )
        if res.get('round_aggregated') and res.get('round_summary'):
            rs = res['round_summary']
            print(
                f"   >>> Server aggregated Round {rs['round']}: "
                f"{rs['total_trees']} trees | Global Acc={rs['accuracy']} | F1={rs['f1']}"
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="FedForensic Independent FL Edge Client")
    parser.add_argument('--node', type=int, required=True, help="Edge node ID (1..5)")
    parser.add_argument('--server', type=str, default="http://127.0.0.1:8001", help="FL server URL")
    parser.add_argument('--data', type=str, default=None, help="Path to local node CSV")
    parser.add_argument('--pcap', type=str, default=None, help="Optional local PCAP source")
    parser.add_argument('--trees', type=str, default="15,15,10", help="Comma-separated trees per round")
    parser.add_argument('--epsilon', type=float, default=2.0, help="Laplace DP budget")
    args = parser.parse_args()

    tree_schedule = [int(t.strip()) for t in args.trees.split(',') if t.strip()]
    run_client(
        node_id=args.node,
        server_url=args.server,
        data_path=args.data,
        pcap_path=args.pcap,
        round_trees=tree_schedule,
        epsilon=args.epsilon,
    )
