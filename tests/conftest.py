# tests/conftest.py
# FedForensic — pytest shared configuration
# Author: Harshal

import os
import sys
import warnings

# ── Ensure project root is on Python path ────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ── Suppress noisy third-party warnings during test runs ─────────────────────
# (joblib parallel, XGBoost version, scapy interface warnings)
def pytest_configure(config):
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    warnings.filterwarnings("ignore", category=FutureWarning, module="xgboost")
    warnings.filterwarnings("ignore", message=".*n_jobs.*")
    warnings.filterwarnings("ignore", message=".*Wireshark.*")
    warnings.filterwarnings("ignore", message=".*Interface.*")
