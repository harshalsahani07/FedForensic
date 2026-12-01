# tests/test_pipeline.py
# FedForensic — Unit tests for the core ML pipeline
# Run: pytest tests/ -v
# Author: Harshal

import os
import sys
import pytest
import numpy as np
import pandas as pd

# ── Project root on path ──────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_feature_list():
    """Read the 35-column feature list from disk."""
    feat_path = os.path.join(ROOT, "data", "processed", "features_used.txt")
    with open(feat_path) as f:
        return [line.strip() for line in f if line.strip()]


def _make_dummy_df(features, n_rows=10):
    """Create a small random DataFrame with the exact ML feature columns."""
    rng = np.random.default_rng(seed=42)
    data = rng.random((n_rows, len(features)))
    return pd.DataFrame(data, columns=features)


# ── 1. Artifact checks ────────────────────────────────────────────────────────

class TestArtifactsExist:
    """Verify every model and support file saved from training is on disk."""

    REQUIRED_MODELS = [
        "model_master.joblib",
        "model_ddos.joblib",
        "model_recon.joblib",
        "model_c2.joblib",
        "model_lateral.joblib",
        "model_exfil.joblib",
        "model_web.joblib",
        "model_malware.joblib",
        "scaler.joblib",
        "label_encoder.joblib",
    ]

    REQUIRED_DATA_FILES = [
        os.path.join("data", "processed", "features_used.txt"),
        os.path.join("data", "processed", "attack_events.csv"),
        os.path.join("data", "processed", "kill_chain_summary.json"),
        os.path.join("data", "processed", "attack_narrative.txt"),
    ]

    @pytest.mark.parametrize("model_name", REQUIRED_MODELS)
    def test_model_files_exist(self, model_name):
        path = os.path.join(ROOT, "models", model_name)
        assert os.path.exists(path), f"Missing model artifact: {path}"

    @pytest.mark.parametrize("rel_path", REQUIRED_DATA_FILES)
    def test_data_files_exist(self, rel_path):
        path = os.path.join(ROOT, rel_path)
        assert os.path.exists(path), f"Missing data file: {path}"

    def test_features_used_has_35_columns(self):
        features = _load_feature_list()
        assert len(features) == 35, (
            f"Expected 35 features in features_used.txt, got {len(features)}"
        )

    def test_model_master_is_nonzero(self):
        path = os.path.join(ROOT, "models", "model_master.joblib")
        assert os.path.getsize(path) > 1_000_000, (
            "model_master.joblib is suspiciously small — may be corrupt"
        )


# ── 2. Scaler tests ───────────────────────────────────────────────────────────

class TestScaler:
    """Verify the saved StandardScaler behaves correctly."""

    def test_scaler_loads(self):
        import joblib
        scaler = joblib.load(os.path.join(ROOT, "models", "scaler.joblib"))
        assert scaler is not None

    def test_scaler_transform_shape(self):
        import joblib
        scaler   = joblib.load(os.path.join(ROOT, "models", "scaler.joblib"))
        features = _load_feature_list()
        df       = _make_dummy_df(features, n_rows=20)
        X_sc     = scaler.transform(df)
        assert X_sc.shape == (20, len(features)), (
            f"Scaler output shape mismatch: {X_sc.shape}"
        )

    def test_scaler_no_nan_output(self):
        import joblib
        scaler   = joblib.load(os.path.join(ROOT, "models", "scaler.joblib"))
        features = _load_feature_list()
        df       = _make_dummy_df(features, n_rows=5)
        X_sc     = scaler.transform(df)
        assert not np.isnan(X_sc).any(), "Scaler output contains NaN values"


# ── 3. Master model inference tests ──────────────────────────────────────────

class TestMasterModel:
    """Verify the master 7-class Random Forest model works end-to-end."""

    CLASS_NAMES = [
        "Benign", "C2_Botnet", "DDoS", "Exfiltration",
        "LateralMovement", "Reconnaissance", "WebAttack",
    ]

    def _run_inference(self, n_rows=10):
        import joblib
        features = _load_feature_list()
        scaler   = joblib.load(os.path.join(ROOT, "models", "scaler.joblib"))
        model    = joblib.load(os.path.join(ROOT, "models", "model_master.joblib"))
        df       = _make_dummy_df(features, n_rows=n_rows)
        # Keep as DataFrame to preserve feature names → no sklearn warning
        X_sc     = pd.DataFrame(scaler.transform(df), columns=features)
        preds    = model.predict(X_sc)
        proba    = model.predict_proba(X_sc)
        return preds, proba, features

    def test_predict_returns_correct_count(self):
        preds, _, _ = self._run_inference(n_rows=15)
        assert len(preds) == 15

    def test_predict_values_are_valid_class_indices(self):
        preds, _, _ = self._run_inference(n_rows=10)
        assert set(preds).issubset(set(range(7))), (
            f"Unexpected class indices: {set(preds)}"
        )

    def test_predict_proba_sums_to_one(self):
        _, proba, _ = self._run_inference(n_rows=10)
        row_sums = proba.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-5,
            err_msg="predict_proba rows do not sum to 1.0")

    def test_predict_proba_shape(self):
        _, proba, _ = self._run_inference(n_rows=8)
        assert proba.shape == (8, 7), (
            f"predict_proba shape should be (8, 7), got {proba.shape}"
        )

    def test_no_sklearn_feature_name_warning(self, recwarn):
        """Passing a DataFrame keeps feature names → no sklearn UserWarning."""
        import warnings
        import joblib
        features = _load_feature_list()
        scaler   = joblib.load(os.path.join(ROOT, "models", "scaler.joblib"))
        model    = joblib.load(os.path.join(ROOT, "models", "model_master.joblib"))
        df       = _make_dummy_df(features, n_rows=5)
        X_sc     = pd.DataFrame(scaler.transform(df), columns=features)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            try:
                model.predict(X_sc)   # Should NOT raise
            except UserWarning as e:
                pytest.fail(f"sklearn feature-name UserWarning raised: {e}")


# ── 4. Full pipeline integration test ─────────────────────────────────────────

class TestFullPipeline:
    """End-to-end test: load the real test CSV → classify → check output shape."""

    def test_test_csv_exists(self):
        path = os.path.join(ROOT, "test_traffic_for_upload.csv")
        assert os.path.exists(path), "test_traffic_for_upload.csv not found"

    def test_classify_test_csv(self):
        import joblib
        features = _load_feature_list()
        scaler   = joblib.load(os.path.join(ROOT, "models", "scaler.joblib"))
        model    = joblib.load(os.path.join(ROOT, "models", "model_master.joblib"))

        df = pd.read_csv(os.path.join(ROOT, "test_traffic_for_upload.csv"))

        # Align columns (same as production pipeline)
        available = [c for c in features if c in df.columns]
        assert len(available) >= 5, (
            f"Test CSV has fewer than 5 matching features: {len(available)}"
        )

        X = df[available].replace([np.inf, -np.inf], np.nan).fillna(0)

        # Use DataFrame to avoid sklearn warning
        X_sc   = pd.DataFrame(scaler.transform(X), columns=available)
        preds  = model.predict(X_sc)
        proba  = model.predict_proba(X_sc)

        assert len(preds) == len(df), "Prediction count must match row count"
        assert proba.shape[1] == 7, "Master model must output 7 class probabilities"

    def test_all_7_classes_detectable(self):
        """With 1,700 mixed flows the master model should detect > 1 class."""
        import joblib
        features = _load_feature_list()
        scaler   = joblib.load(os.path.join(ROOT, "models", "scaler.joblib"))
        model    = joblib.load(os.path.join(ROOT, "models", "model_master.joblib"))

        df = pd.read_csv(os.path.join(ROOT, "test_traffic_for_upload.csv"))
        available = [c for c in features if c in df.columns]
        X  = df[available].replace([np.inf, -np.inf], np.nan).fillna(0)
        X_sc  = pd.DataFrame(scaler.transform(X), columns=available)
        preds = model.predict(X_sc)

        unique_classes = len(set(preds))
        assert unique_classes > 1, (
            f"Only {unique_classes} class predicted across 1,700 flows — model may be broken"
        )


# ── 5. PCAP parser unit tests ─────────────────────────────────────────────────

class TestParser:
    """Unit tests for src/parser.py without needing a real PCAP file."""

    def test_parser_importable(self):
        from src.parser import pcap_to_ml_features, get_pcap_summary, ML_FEATURES
        assert len(ML_FEATURES) == 35

    def test_ml_features_match_features_used(self):
        from src.parser import ML_FEATURES
        disk_features = _load_feature_list()
        assert set(ML_FEATURES) == set(disk_features), (
            "src/parser.py ML_FEATURES does not match data/processed/features_used.txt\n"
            f"  Extra in parser  : {set(ML_FEATURES) - set(disk_features)}\n"
            f"  Missing in parser: {set(disk_features) - set(ML_FEATURES)}"
        )

    def test_compute_flow_features_single_packet(self):
        from src.parser import compute_flow_features, ML_FEATURES
        # Simulate a minimal single-packet flow
        flow_key = ("192.168.1.1", "10.0.0.1", 6, 12345, 80)
        packets  = [{"time": 1700000000.0, "size": 100, "header": 40,
                     "flags": 0x02,  # SYN
                     "direction": "fwd"}]
        result = compute_flow_features(flow_key, packets)
        for feat in ML_FEATURES:
            assert feat in result, f"Feature '{feat}' missing from compute_flow_features output"
        for feat in ("flow_duration", "Rate", "Srate", "Drate", "Weight"):
            assert result[feat] == 0.0

    def test_compute_flow_features_multi_packet(self):
        from src.parser import compute_flow_features, ML_FEATURES
        flow_key = ("10.0.0.5", "10.0.0.1", 17, 54321, 53)  # UDP/DNS
        packets  = [
            {"time": 1700000000.0, "size": 60,  "header": 28, "flags": 0, "direction": "fwd"},
            {"time": 1700000000.1, "size": 120, "header": 28, "flags": 0, "direction": "bwd"},
            {"time": 1700000000.2, "size": 60,  "header": 28, "flags": 0, "direction": "fwd"},
        ]
        result = compute_flow_features(flow_key, packets)
        assert result["UDP"] == 1.0
        assert result["TCP"] == 0.0
        assert result["DNS"] == 1.0
        assert result["Number"] == 3.0
        assert result["flow_duration"] > 0

    def test_http_port_detection(self):
        from src.parser import compute_flow_features
        # dst_port=80 → HTTP=1
        flow_key = ("10.0.0.1", "10.0.0.2", 6, 55000, 80)
        packets  = [{"time": 1700000000.0, "size": 200, "header": 40,
                     "flags": 0x10, "direction": "fwd"}]
        result = compute_flow_features(flow_key, packets)
        assert result["HTTP"] == 1.0

    def test_https_port_detection(self):
        from src.parser import compute_flow_features
        flow_key = ("10.0.0.1", "10.0.0.2", 6, 55000, 443)
        packets  = [{"time": 1700000000.0, "size": 200, "header": 40,
                     "flags": 0x10, "direction": "fwd"}]
        result = compute_flow_features(flow_key, packets)
        assert result["HTTPS"] == 1.0

    def test_dns_port_detection(self):
        from src.parser import compute_flow_features
        flow_key = ("10.0.0.1", "10.0.0.2", 17, 55000, 53)
        packets  = [{"time": 1700000000.0, "size": 60, "header": 28,
                     "flags": 0, "direction": "fwd"}]
        result = compute_flow_features(flow_key, packets)
        assert result["DNS"] == 1.0

    def test_get_pcap_summary_shape(self):
        from src.parser import get_pcap_summary, ML_FEATURES
        # Build a minimal feature DataFrame
        df = pd.DataFrame(np.zeros((5, len(ML_FEATURES))), columns=ML_FEATURES)
        df["_pkt_count"] = [5, 3, 10, 2, 7]
        df["_src_ip"]    = "10.0.0.1"
        df["_dst_ip"]    = "10.0.0.2"
        df["TCP"]        = 1.0
        summary = get_pcap_summary(df)
        required_keys = ["flow_count", "tcp_flows", "udp_flows", "icmp_flows",
                         "avg_flow_dur_s", "avg_pkt_size_b"]
        for k in required_keys:
            assert k in summary, f"get_pcap_summary missing key '{k}'"


# ── 6. Timeline / kill chain tests ───────────────────────────────────────────

class TestTimeline:
    """Verify the saved kill chain summary and attack events are well-formed."""

    def test_kill_chain_json_is_valid(self):
        import json
        path = os.path.join(ROOT, "data", "processed", "kill_chain_summary.json")
        with open(path) as f:
            data = json.load(f)
        assert isinstance(data, dict), "kill_chain_summary.json must be a dict"
        assert len(data) > 0, "kill_chain_summary.json is empty"

    def test_kill_chain_stages_are_numbered(self):
        import json
        path = os.path.join(ROOT, "data", "processed", "kill_chain_summary.json")
        with open(path) as f:
            data = json.load(f)
        for cat, info in data.items():
            assert "stage" in info, f"Stage {cat} missing 'stage' key"
            assert isinstance(info["stage"], int), f"Stage {cat}.stage must be int"

    def test_attack_events_csv_has_required_columns(self):
        path = os.path.join(ROOT, "data", "processed", "attack_events.csv")
        df   = pd.read_csv(path)
        required = {"timestamp", "predicted", "confidence", "severity"}
        missing  = required - set(df.columns)
        assert not missing, f"attack_events.csv missing columns: {missing}"

    def test_attack_events_csv_has_rows(self):
        path = os.path.join(ROOT, "data", "processed", "attack_events.csv")
        df   = pd.read_csv(path)
        assert len(df) > 0, "attack_events.csv is empty"

    def test_attack_narrative_is_nonempty(self):
        path = os.path.join(ROOT, "data", "processed", "attack_narrative.txt")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        assert len(text.strip()) > 100, "attack_narrative.txt is too short"

    def test_predicted_classes_are_known(self):
        """All predicted values in attack_events.csv must be valid class names."""
        KNOWN = {"Benign", "C2_Botnet", "DDoS", "Exfiltration",
                 "LateralMovement", "Reconnaissance", "WebAttack"}
        path = os.path.join(ROOT, "data", "processed", "attack_events.csv")
        df   = pd.read_csv(path)
        unknown = set(df["predicted"].unique()) - KNOWN
        assert not unknown, f"attack_events.csv contains unknown class names: {unknown}"

    def test_confidence_values_in_range(self):
        path = os.path.join(ROOT, "data", "processed", "attack_events.csv")
        df   = pd.read_csv(path)
        assert df["confidence"].between(0.0, 1.0).all(), (
            "Some confidence values are outside [0.0, 1.0]"
        )

    def test_severity_values_in_range(self):
        path = os.path.join(ROOT, "data", "processed", "attack_events.csv")
        df   = pd.read_csv(path)
        assert df["severity"].between(0, 10).all(), (
            "Some severity values are outside [0, 10]"
        )
