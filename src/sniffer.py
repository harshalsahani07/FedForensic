# src/sniffer.py
# Phase 7 — Live Network Packet Sniffer & Real-Time Forensics
# Goal: Capture live packets from a network interface, group them into flows,
#       extract the 35 CIC-IoT ML features (reusing src/parser.py), classify
#       threats using the trained Master model, and stream alerts to CSV.
#
# Usage:
#   python src/sniffer.py                          # default interface, 30s capture
#   python src/sniffer.py --duration 60            # capture for 60 seconds
#   python src/sniffer.py --iface "Wi-Fi" --count 500
#
# Note on Windows:
#   Live packet sniffing requires Npcap (https://npcap.com) and Administrator
#   privileges. Offline batch testing via analyze_packet_batch() works anywhere.
#
# Author: Harshal

import argparse
import os
import sys
import time
import warnings
from collections import defaultdict
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BASE not in sys.path:
    sys.path.insert(0, _BASE)

from src.parser import ML_FEATURES, compute_flow_features

# ── Config ────────────────────────────────────────────────────────────────────
MODELS_PATH = os.path.join(_BASE, 'models')
DEFAULT_OUT = os.path.join(_BASE, 'data', 'processed', 'live_capture.csv')

CLASS_NAMES = [
    'Benign', 'C2_Botnet', 'DDoS', 'Exfiltration',
    'LateralMovement', 'Reconnaissance', 'WebAttack',
]

KILL_CHAIN_STAGE = {
    'Reconnaissance':  1,
    'WebAttack':       2,
    'C2_Botnet':       3,
    'LateralMovement': 4,
    'Exfiltration':    5,
    'DDoS':            6,
    'Benign':          0,
}

SEVERITY_SCORE = {
    'Reconnaissance':  3,
    'WebAttack':       6,
    'C2_Botnet':       8,
    'LateralMovement': 7,
    'Exfiltration':    9,
    'DDoS':            5,
    'Benign':          0,
}


# ── Step 1: Load ML Artifacts ─────────────────────────────────────────────────

def load_sniffer_models(models_dir: str = MODELS_PATH) -> dict:
    """Load scaler and master classifier needed for real-time flow classification."""
    return {
        'master': joblib.load(os.path.join(models_dir, 'model_master.joblib')),
        'scaler': joblib.load(os.path.join(models_dir, 'scaler.joblib')),
    }


# ── Step 2: Packet -> Flow Conversion ─────────────────────────────────────────

def packet_to_flow_record(pkt):
    """
    Convert a single Scapy packet to (flow_key, pkt_dict) matching src/parser.py.
    Returns None for non-IP packets.
    """
    from scapy.all import IP, TCP, UDP, ICMP

    if not pkt.haslayer(IP):
        return None

    src_ip = pkt[IP].src
    dst_ip = pkt[IP].dst
    proto = int(pkt[IP].proto or 0)
    pkt_time = float(pkt.time)
    pkt_size = len(pkt)

    src_port = 0
    dst_port = 0
    flags = 0
    hdr_len = int(pkt[IP].ihl or 5) * 4
    payload = b''

    if pkt.haslayer(TCP):
        src_port = int(pkt[TCP].sport)
        dst_port = int(pkt[TCP].dport)
        flags = int(pkt[TCP].flags)
        hdr_len += int(pkt[TCP].dataofs or 5) * 4
        if pkt[TCP].payload:
            payload = bytes(pkt[TCP].payload)[:512]
    elif pkt.haslayer(UDP):
        src_port = int(pkt[UDP].sport)
        dst_port = int(pkt[UDP].dport)
        hdr_len += 8
        if pkt[UDP].payload:
            payload = bytes(pkt[UDP].payload)[:512]
    elif pkt.haslayer(ICMP):
        hdr_len += 8
        if pkt[ICMP].payload:
            payload = bytes(pkt[ICMP].payload)[:256]

    if (src_ip, src_port) <= (dst_ip, dst_port):
        key = (src_ip, dst_ip, proto, src_port, dst_port)
        direction = 'fwd'
    else:
        key = (dst_ip, src_ip, proto, dst_port, src_port)
        direction = 'bwd'

    return key, {
        'time':      pkt_time,
        'size':      pkt_size,
        'header':    hdr_len,
        'flags':     flags,
        'direction': direction,
        'payload':   payload,
    }


# ── Step 3: Batch Feature Extraction & Inference ──────────────────────────────

def analyze_packet_batch(packets, models: dict = None) -> pd.DataFrame:
    """
    Group a list of captured Scapy packets into flows, extract the 35 ML
    features via compute_flow_features(), and classify each flow.

    Returns a DataFrame containing ML features, metadata, predicted threat,
    confidence, kill chain stage, and severity. Returns empty DataFrame if no
    IP flows are present.
    """
    flows = defaultdict(list)
    for pkt in packets:
        parsed = packet_to_flow_record(pkt)
        if parsed is not None:
            key, pkt_dict = parsed
            flows[key].append(pkt_dict)

    if not flows:
        return pd.DataFrame()

    records = []
    for key, pkt_list in flows.items():
        try:
            records.append(compute_flow_features(key, pkt_list))
        except Exception:
            continue

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    for col in ML_FEATURES:
        if col not in df.columns:
            df[col] = 0.0

    if models is None:
        models = load_sniffer_models()

    X_raw = df[ML_FEATURES].astype(float)
    X_scaled = pd.DataFrame(models['scaler'].transform(X_raw), columns=ML_FEATURES)

    preds = models['master'].predict(X_scaled)
    if hasattr(models['master'], 'predict_proba'):
        probas = models['master'].predict_proba(X_scaled)
        confs = probas.max(axis=1)
    else:
        confs = np.ones(len(preds))

    pred_labels = [
        CLASS_NAMES[int(p)] if 0 <= int(p) < len(CLASS_NAMES) else 'Unknown'
        for p in preds
    ]

    df['timestamp'] = [
        datetime.now().strftime('%Y-%m-%d ') + str(t)
        for t in df['_flow_start']
    ]
    df['predicted'] = pred_labels
    df['confidence'] = np.round(confs, 4)
    df['kill_chain_stage'] = [KILL_CHAIN_STAGE.get(lbl, 0) for lbl in pred_labels]
    df['severity'] = [SEVERITY_SCORE.get(lbl, 0) for lbl in pred_labels]

    return df


# ── Step 4: Live Interface Capture Loop ───────────────────────────────────────

def start_live_capture(interface: str = None, duration: int = 30,
                       packet_count: int = 0, window_seconds: int = 5,
                       output_csv: str = DEFAULT_OUT) -> pd.DataFrame:
    """
    Capture live packets on `interface` in rolling windows of `window_seconds`,
    classify detected flows, and save/append results to `output_csv`.
    """
    try:
        from scapy.all import sniff
    except ImportError as exc:
        raise ImportError("scapy is required for live capture. Run: pip install scapy") from exc

    if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    print("=" * 65)
    print("  FedForensic — Phase 7: Live Packet Sniffer")
    print("=" * 65)
    print(f"  [1/3] Loading ML models from {MODELS_PATH}...")
    models = load_sniffer_models()
    print("  ✅  Master model and scaler ready")

    print(f"  [2/3] Starting capture | iface={interface or 'default'} | "
          f"duration={duration}s | window={window_seconds}s")

    all_frames = []
    start_ts = time.time()
    remaining_pkts = packet_count

    while True:
        elapsed = time.time() - start_ts
        if duration > 0 and elapsed >= duration:
            break

        slice_timeout = window_seconds
        if duration > 0:
            slice_timeout = min(window_seconds, max(1, int(duration - elapsed)))

        sniff_kwargs = {'timeout': slice_timeout, 'store': True}
        if interface:
            sniff_kwargs['iface'] = interface
        if remaining_pkts > 0:
            sniff_kwargs['count'] = remaining_pkts

        try:
            pkts = sniff(**sniff_kwargs)
        except PermissionError as exc:
            raise PermissionError(
                "Packet capture requires elevated privileges (Run as Administrator on Windows / sudo on Linux)."
            ) from exc
        except OSError as exc:
            raise RuntimeError(
                f"Live capture failed ({exc}). Ensure Npcap/libpcap is installed and interface name is valid."
            ) from exc

        if pkts:
            df_batch = analyze_packet_batch(pkts, models=models)
            if len(df_batch) > 0:
                all_frames.append(df_batch)
                threats = df_batch[df_batch['predicted'] != 'Benign']
                iot_cnt = int(df_batch['_is_mqtt'].sum() + df_batch['_is_coap'].sum())
                print(f"  📡  Captured {len(pkts)} pkts → {len(df_batch)} flows | "
                      f"Threats: {len(threats)} | IoT flows: {iot_cnt}")
                for _, row in threats.head(5).iterrows():
                    print(f"       🚨  {row['predicted']:<16} {row['_src_ip']} -> {row['_dst_ip']} "
                          f"(conf {row['confidence']:.1%}, sev {row['severity']}/10)")

                combined = pd.concat(all_frames, ignore_index=True)
                combined.to_csv(output_csv, index=False)

        if packet_count > 0:
            remaining_pkts = max(0, remaining_pkts - len(pkts))
            if remaining_pkts == 0:
                break

    print(f"  [3/3] Capture finished.")
    if all_frames:
        final_df = pd.concat(all_frames, ignore_index=True)
        final_df.to_csv(output_csv, index=False)
        print(f"  ✅  Saved {len(final_df)} live flows to {output_csv}")
        return final_df

    print("  ℹ️  No IP packets captured during window.")
    return pd.DataFrame()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="FedForensic Live Network Sniffer")
    parser.add_argument('--iface', type=str, default=None, help="Network interface name")
    parser.add_argument('--duration', type=int, default=30, help="Capture duration in seconds")
    parser.add_argument('--count', type=int, default=0, help="Max packet count (0 = unlimited)")
    parser.add_argument('--window', type=int, default=5, help="Analysis window in seconds")
    parser.add_argument('--out', type=str, default=DEFAULT_OUT, help="Output CSV path")
    args = parser.parse_args()

    try:
        start_live_capture(
            interface=args.iface,
            duration=args.duration,
            packet_count=args.count,
            window_seconds=args.window,
            output_csv=args.out,
        )
    except Exception as err:
        print(f"\n  ❌  {err}")
        sys.exit(1)
