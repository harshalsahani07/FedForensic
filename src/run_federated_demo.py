# src/run_federated_demo.py
# Phase 7 — Multi-Process Distributed FL Orchestrator
# Goal: Launch the real FastAPI aggregation server (src/fl_server.py) and
#       spawn 5 independent edge client OS processes (src/fl_client.py) that
#       train on isolated data/clients/*.csv files and communicate ONLY model
#       weights over HTTP.
#
# Run standalone:
#   python src/run_federated_demo.py
#
# Author: Harshal

import json
import os
import subprocess
import sys
import time
import requests

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    py = sys.executable
    server_url = "http://127.0.0.1:8001"

    print("=" * 65)
    print("  FedForensic — Distributed HTTP Federated Learning Demo")
    print("  1 Aggregation Server + 5 Isolated Edge Client Processes")
    print("=" * 65)

    print("\n[1/4] Starting FL Aggregation Server on http://127.0.0.1:8001 ...")
    server_proc = subprocess.Popen(
        [py, "-m", "uvicorn", "src.fl_server:app", "--host", "127.0.0.1", "--port", "8001"],
        cwd=_BASE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        for _ in range(40):
            try:
                r = requests.get(f"{server_url}/health", timeout=2)
                if r.status_code == 200:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError("FL server failed to start within 20s.")

        requests.post(f"{server_url}/reset?expected_clients=5", timeout=5).raise_for_status()
        print("  ✅  Server ready and listening")

        print("\n[2/4] Spawning 5 independent IoT edge client processes...")
        client_procs = []
        for node_id in range(1, 6):
            p = subprocess.Popen(
                [py, os.path.join("src", "fl_client.py"), "--node", str(node_id), "--server", server_url],
                cwd=_BASE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            client_procs.append((node_id, p))
            print(f"  🚀  Spawned Edge Node {node_id} (PID {p.pid})")

        print("\n[3/4] Waiting for 3 HTTP FedAvg rounds to complete...")
        for node_id, p in client_procs:
            out, _ = p.communicate(timeout=180)
            print(f"\n  ── Edge Node {node_id} log ──")
            for line in out.strip().splitlines():
                print(f"    {line}")
            if p.returncode != 0:
                raise RuntimeError(f"Client Node {node_id} exited with code {p.returncode}")

        final_status = requests.get(f"{server_url}/status", timeout=10).json()
        out_path = os.path.join(_BASE, 'data', 'processed', 'fl_http_summary.json')
        with open(out_path, 'w') as f:
            json.dump(final_status, f, indent=2)

        print("\n[4/4] Distributed FL Summary (from HTTP server audit):")
        audit = final_status['privacy_audit']
        last_round = final_status['round_history'][-1]
        print(f"  ✅  Rounds completed         : {len(final_status['round_history'])}")
        print(f"  ✅  Global trees fused       : {final_status['global_trees']}")
        print(f"  ✅  Global Test Accuracy     : {last_round['accuracy']} | Weighted F1: {last_round['f1']}")
        print(f"  🔒  Raw rows sent to server  : {audit['raw_rows_transmitted']} (ZERO)")
        print(f"  🔒  Raw data kept on edges   : {audit['raw_data_kept_on_edge_mb']} MB")
        print(f"  📡  Weights transferred      : {audit['model_weights_received_mb']} MB")
        print(f"  💾  Saved HTTP audit JSON    : data/processed/fl_http_summary.json")

    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
        print("\n  🛑  FL Aggregation Server stopped cleanly.")


if __name__ == '__main__':
    main()
