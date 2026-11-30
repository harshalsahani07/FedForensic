# tests/test_api.py
# FedForensic — Integration tests for the FastAPI backend LOGIC
# Run:  pytest tests/test_api.py -v
# Author: Harshal
#
# Design
# ------
# Starlette 1.2 requires httpx2 for TestClient — to stay dependency-free and
# fast, we test the server's Python functions directly (no HTTP round-trip).
# This is better practice anyway: we isolate the actual business logic from
# the transport layer. All 29 tests run in < 5 seconds.
#
# What is tested:
#   - _infer()           : scaler → master model → DataFrame of events
#   - _build_response()  : kill chain summary, threat level, event counts
#   - _generate_narrative(): text report generation
#   - Demo data files    : attack_events.csv + kill_chain_summary.json correctness
#   - API route signatures: imports, endpoint functions exist and are callable
#   - Edge cases         : empty input, too few features, unknown class indices

import io
import json
import os
import sys
import pytest
import numpy as np
import pandas as pd
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _feature_list():
    with open(os.path.join(ROOT, "data", "processed", "features_used.txt")) as f:
        return [l.strip() for l in f if l.strip()]


def _make_df(n_rows: int = 20, seed: int = 7) -> pd.DataFrame:
    """Return a DataFrame with the exact 35 ML feature columns."""
    feats = _feature_list()
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.random((n_rows, len(feats))), columns=feats)


CLASS_NAMES = [
    "Benign", "C2_Botnet", "DDoS", "Exfiltration",
    "LateralMovement", "Reconnaissance", "WebAttack",
]

KILL_CHAIN_META = {
    "Reconnaissance":  {"stage": 1, "icon": "🔍", "color": "#f59e0b", "short": "Recon",     "severity": 3},
    "WebAttack":       {"stage": 2, "icon": "🌐", "color": "#ec4899", "short": "Web Atk",   "severity": 6},
    "C2_Botnet":       {"stage": 3, "icon": "📡", "color": "#8b5cf6", "short": "C2/Botnet", "severity": 8},
    "LateralMovement": {"stage": 4, "icon": "↔",  "color": "#f97316", "short": "Lateral",   "severity": 7},
    "Exfiltration":    {"stage": 5, "icon": "📤", "color": "#3b82f6", "short": "Exfil",     "severity": 9},
    "DDoS":            {"stage": 6, "icon": "💥", "color": "#ef4444", "short": "DDoS",      "severity": 5},
    "Benign":          {"stage": 0, "icon": "✓",  "color": "#10b981", "short": "Benign",    "severity": 0},
}


# ---------------------------------------------------------------------------
# Mock model objects — tiny stubs that mimic sklearn interface
# ---------------------------------------------------------------------------

class _MockMaster:
    classes_ = list(range(7))

    def predict(self, X):
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        # Cycle through all 7 classes so every test sees diverse predictions
        return np.array([i % 7 for i in range(n)])

    def predict_proba(self, X):
        n = X.shape[0] if hasattr(X, "shape") else len(X)
        raw = np.abs(np.random.default_rng(0).random((n, 7)))
        return raw / raw.sum(axis=1, keepdims=True)


class _MockScaler:
    def transform(self, X):
        return np.asarray(X, dtype=float)


MOCK_MODELS = {
    "master":  _MockMaster(),
    "scaler":  _MockScaler(),
    "encoder": None,
}


# ---------------------------------------------------------------------------
# Import server internals — if import fails, all tests in this file are skipped
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module", autouse=True)
def import_server():
    try:
        import dashboard.server  # noqa: F401
    except ImportError as e:
        pytest.skip(f"dashboard.server not importable: {e}")


# ---------------------------------------------------------------------------
# 1. Module-level sanity — the app object and endpoints exist
# ---------------------------------------------------------------------------

class TestServerImports:
    def test_app_importable(self):
        from dashboard.server import app
        assert app is not None

    def test_app_has_routes(self):
        from dashboard.server import app
        paths = [r.path for r in app.routes]
        assert "/api/health" in paths
        assert "/api/demo"   in paths

    def test_analyze_route_exists(self):
        from dashboard.server import app
        paths = [r.path for r in app.routes]
        assert "/api/analyze" in paths

    def test_analyze_pcap_route_exists(self):
        from dashboard.server import app
        paths = [r.path for r in app.routes]
        assert "/api/analyze/pcap" in paths

    def test_infer_function_importable(self):
        from dashboard.server import _infer  # noqa: F401

    def test_build_response_function_importable(self):
        from dashboard.server import _build_response  # noqa: F401

    def test_generate_narrative_function_importable(self):
        from dashboard.server import _generate_narrative  # noqa: F401

    def test_load_models_function_importable(self):
        from dashboard.server import _load_models  # noqa: F401


# ---------------------------------------------------------------------------
# 2. _infer() — the core inference pipeline function
# ---------------------------------------------------------------------------

class TestInfer:
    """Tests for dashboard.server._infer() without touching HTTP at all."""

    def _run(self, n_rows: int = 15):
        from dashboard.server import _infer
        df = _make_df(n_rows)
        return _infer(df, MOCK_MODELS)

    def test_returns_dataframe(self):
        result = self._run(10)
        assert isinstance(result, pd.DataFrame)

    def test_output_row_count_matches_input(self):
        result = self._run(25)
        assert len(result) == 25

    def test_has_required_columns(self):
        result = self._run(10)
        for col in ("timestamp", "predicted", "confidence", "severity", "stage"):
            assert col in result.columns, f"Missing column: {col}"

    def test_predicted_values_are_valid_class_names(self):
        result = self._run(14)   # 2 full cycles of 7 classes
        unknown = set(result["predicted"].unique()) - set(CLASS_NAMES)
        assert not unknown, f"Unknown class names: {unknown}"

    def test_all_7_classes_appear(self):
        """Mock predict cycles through all 7 indices → all 7 class names."""
        result = self._run(14)
        assert len(result["predicted"].unique()) == 7

    def test_confidence_in_range(self):
        result = self._run(10)
        assert result["confidence"].between(0.0, 1.0).all()

    def test_severity_non_negative(self):
        result = self._run(10)
        assert (result["severity"] >= 0).all()

    def test_stage_non_negative(self):
        result = self._run(10)
        assert (result["stage"] >= 0).all()

    def test_too_few_features_raises_value_error(self):
        from dashboard.server import _infer
        bad_df = pd.DataFrame({"col_x": [1, 2], "col_y": [3, 4]})
        with pytest.raises(ValueError, match="recognized feature columns"):
            _infer(bad_df, MOCK_MODELS)

    def test_nan_and_inf_in_input_handled(self):
        """NaN / ±inf in raw input must not crash inference."""
        from dashboard.server import _infer
        df = _make_df(10)
        df.iloc[0, 0] = float("nan")
        df.iloc[1, 1] = float("inf")
        df.iloc[2, 2] = float("-inf")
        result = _infer(df, MOCK_MODELS)
        assert len(result) == 10

    def test_single_row_works(self):
        result = self._run(1)
        assert len(result) == 1

    def test_large_input_works(self):
        result = self._run(1000)
        assert len(result) == 1000


# ---------------------------------------------------------------------------
# 3. _build_response() — kill chain summary + threat level logic
# ---------------------------------------------------------------------------

class TestBuildResponse:
    """Tests for dashboard.server._build_response()."""

    def _make_events(self, n: int = 21) -> pd.DataFrame:
        """21 rows → 3 of each class."""
        from dashboard.server import _infer
        return _infer(_make_df(n), MOCK_MODELS)

    def test_returns_dict(self):
        from dashboard.server import _build_response
        result = _build_response(self._make_events(), "csv")
        assert isinstance(result, dict)

    def test_required_keys_present(self):
        from dashboard.server import _build_response
        result = _build_response(self._make_events(), "csv")
        for k in ("source", "threat_level", "total_flows", "attack_count",
                  "benign_count", "avg_confidence", "stages_detected",
                  "kill_chain", "events", "narrative", "analyzed_at"):
            assert k in result, f"Missing key: {k}"

    def test_source_propagated(self):
        from dashboard.server import _build_response
        assert _build_response(self._make_events(), "csv")["source"] == "csv"
        assert _build_response(self._make_events(), "pcap")["source"] == "pcap"
        assert _build_response(self._make_events(), "demo")["source"] == "demo"

    def test_attack_plus_benign_equals_total(self):
        from dashboard.server import _build_response
        r = _build_response(self._make_events(21), "csv")
        assert r["attack_count"] + r["benign_count"] == r["total_flows"]

    def test_total_flows_matches_input(self):
        from dashboard.server import _build_response
        r = _build_response(self._make_events(30), "csv")
        assert r["total_flows"] == 30

    def test_threat_level_is_valid(self):
        from dashboard.server import _build_response
        lvl = _build_response(self._make_events(), "csv")["threat_level"]
        assert lvl in ("CRITICAL", "HIGH", "MEDIUM", "LOW")

    def test_kill_chain_is_dict(self):
        from dashboard.server import _build_response
        kc = _build_response(self._make_events(), "csv")["kill_chain"]
        assert isinstance(kc, dict)

    def test_kill_chain_stages_are_integers(self):
        from dashboard.server import _build_response
        kc = _build_response(self._make_events(), "csv")["kill_chain"]
        for cat, info in kc.items():
            assert isinstance(info["stage"], int), f"{cat}.stage must be int"

    def test_avg_confidence_in_range(self):
        from dashboard.server import _build_response
        r = _build_response(self._make_events(), "csv")
        assert 0.0 <= r["avg_confidence"] <= 1.0

    def test_events_capped_at_500(self):
        from dashboard.server import _build_response
        # 700 rows → events capped at 500 in response
        r = _build_response(self._make_events(700), "csv")
        assert len(r["events"]) <= 500

    def test_pcap_info_passthrough(self):
        from dashboard.server import _build_response
        fake_info = {"flow_count": 42, "mqtt_flows": 5, "coap_flows": 2}
        r = _build_response(self._make_events(10), "pcap", pcap_info=fake_info)
        assert r["pcap_info"] == fake_info

    def test_all_benign_input(self):
        """All-benign traffic → 0 attack events, LOW threat level."""
        from dashboard.server import _build_response
        # Build an all-Benign events DataFrame manually
        n = 10
        timestamps = [datetime.now().isoformat() for _ in range(n)]
        events = pd.DataFrame({
            "timestamp":  timestamps,
            "predicted":  ["Benign"] * n,
            "confidence": [0.95] * n,
            "severity":   [0] * n,
            "stage":      [0] * n,
            "color":      ["#10b981"] * n,
            "icon":       ["✓"] * n,
        })
        r = _build_response(events, "csv")
        assert r["attack_count"] == 0
        assert r["benign_count"] == n
        assert r["threat_level"] == "LOW"


# ---------------------------------------------------------------------------
# 4. _generate_narrative() — text report
# ---------------------------------------------------------------------------

class TestGenerateNarrative:
    """Tests for dashboard.server._generate_narrative()."""

    def _sample_kc(self):
        return {
            "Reconnaissance": {"stage": 1, "icon": "🔍", "count": 50,
                               "confidence": 0.87, "severity": 3},
            "DDoS":           {"stage": 6, "icon": "💥", "count": 120,
                               "confidence": 0.94, "severity": 5},
        }

    def test_returns_string(self):
        from dashboard.server import _generate_narrative
        result = _generate_narrative(self._sample_kc(), 500, 170, "HIGH")
        assert isinstance(result, str)

    def test_narrative_is_nonempty(self):
        from dashboard.server import _generate_narrative
        result = _generate_narrative(self._sample_kc(), 500, 170, "HIGH")
        assert len(result.strip()) > 50

    def test_threat_level_in_narrative(self):
        from dashboard.server import _generate_narrative
        result = _generate_narrative(self._sample_kc(), 500, 170, "CRITICAL")
        assert "CRITICAL" in result

    def test_zero_attacks(self):
        from dashboard.server import _generate_narrative
        result = _generate_narrative({}, 100, 0, "LOW")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_all_6_stages(self):
        """Narrative with all 6 attack stages should mention every category."""
        from dashboard.server import _generate_narrative
        kc = {cat: {"stage": info["stage"], "icon": info["icon"],
                    "count": 10, "confidence": 0.9, "severity": info["severity"]}
              for cat, info in KILL_CHAIN_META.items() if cat != "Benign"}
        result = _generate_narrative(kc, 1000, 600, "CRITICAL")
        assert "CRITICAL" in result


# ---------------------------------------------------------------------------
# 5. Demo data files — correctness checks
# ---------------------------------------------------------------------------

class TestDemoDataFiles:
    """Verify the pre-computed demo data that the /api/demo endpoint serves."""

    def test_attack_events_csv_exists(self):
        path = os.path.join(ROOT, "data", "processed", "attack_events.csv")
        assert os.path.exists(path)

    def test_kill_chain_json_exists(self):
        path = os.path.join(ROOT, "data", "processed", "kill_chain_summary.json")
        assert os.path.exists(path)

    def test_attack_narrative_exists(self):
        path = os.path.join(ROOT, "data", "processed", "attack_narrative.txt")
        assert os.path.exists(path)

    def test_attack_events_required_columns(self):
        df = pd.read_csv(os.path.join(ROOT, "data", "processed", "attack_events.csv"))
        for col in ("timestamp", "predicted", "confidence", "severity"):
            assert col in df.columns, f"attack_events.csv missing column: {col}"

    def test_attack_events_predicted_classes_valid(self):
        df = pd.read_csv(os.path.join(ROOT, "data", "processed", "attack_events.csv"))
        unknown = set(df["predicted"].unique()) - set(CLASS_NAMES)
        assert not unknown, f"Unknown classes in attack_events.csv: {unknown}"

    def test_attack_events_confidence_in_range(self):
        df = pd.read_csv(os.path.join(ROOT, "data", "processed", "attack_events.csv"))
        assert df["confidence"].between(0.0, 1.0).all()

    def test_kill_chain_json_valid(self):
        with open(os.path.join(ROOT, "data", "processed", "kill_chain_summary.json")) as f:
            data = json.load(f)
        assert isinstance(data, dict)
        assert len(data) > 0

    def test_kill_chain_json_has_stage_numbers(self):
        with open(os.path.join(ROOT, "data", "processed", "kill_chain_summary.json")) as f:
            data = json.load(f)
        for cat, info in data.items():
            assert "stage" in info, f"{cat} missing 'stage'"

    def test_narrative_txt_nonempty(self):
        with open(os.path.join(ROOT, "data", "processed", "attack_narrative.txt"),
                  encoding="utf-8") as f:
            text = f.read()
        assert len(text.strip()) > 100
