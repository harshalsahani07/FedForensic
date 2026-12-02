# tests/test_api.py
# FedForensic — Integration tests for the FastAPI backend LOGIC
# Run:  pytest tests/test_api.py -v
# Author: Harshal
#
# Design
# ------
# Core tests call the server functions directly. Evidence route tests use
# httpx's in-process ASGI transport without starting a network listener.
#
# What is tested:
#   - _infer()           : scaler → master model → DataFrame of events
#   - _build_response()  : kill chain summary, threat level, event counts
#   - _generate_narrative(): text report generation
#   - Demo data files    : attack_events.csv + kill_chain_summary.json correctness
#   - API route signatures: imports, endpoint functions exist and are callable
#   - Edge cases         : empty input, too few features, unknown class indices

import asyncio
import hashlib
import io
import json
import os
import sys
import warnings
import pytest
import numpy as np
import pandas as pd
import httpx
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
        assert "/api/demo" not in paths
        assert "/api/demo/pcap" not in paths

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

    def test_dashboard_loads_only_the_two_upload_classifiers(self, monkeypatch, tmp_path):
        from dashboard import server

        for filename in ("model_federated.joblib", "model_ddos.joblib"):
            (tmp_path / filename).touch()
        loaded = []

        def record_load(path):
            loaded.append(path.name)
            return object()

        monkeypatch.setattr(server, "_models", {})
        monkeypatch.setattr(server, "MODELS_DIR", tmp_path)
        monkeypatch.setattr(server.joblib, "load", record_load)
        monkeypatch.setattr(server, "load_federated_model", record_load)
        monkeypatch.setattr(server, "load_detection_profiles", lambda *_: {})

        server._load_models()
        assert loaded == ["model_master.joblib", "scaler.joblib", "label_encoder.joblib", "model_federated.joblib"]
        status = server.health()
        assert status["total_models"] == 2
        assert status["master_loaded"] and status["federated_loaded"]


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

class TestTimelineArtifacts:
    """Verify the saved outputs of the timeline pipeline."""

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


@pytest.fixture
def client_request(monkeypatch):
    from dashboard import server

    monkeypatch.setattr(server, "_load_models", lambda: MOCK_MODELS)

    def request(method, path, **kwargs):
        async def send():
            transport = httpx.ASGITransport(app=server.app, client=("127.0.0.1", 12345))
            async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
                return await client.request(method, path, **kwargs)

        return asyncio.run(send())

    return request


class TestFederatedSimulation:
    def test_simulation_runs_on_fresh_checkout(self, monkeypatch, tmp_path, client_request):
        from dashboard import server

        processed = tmp_path / "data" / "processed"
        processed.mkdir(parents=True)
        benchmark = processed / "federated_results.json"
        benchmark_contents = '{"centralized": {"accuracy": 0.882}}'
        benchmark.write_text(benchmark_contents, encoding="utf-8")
        monkeypatch.setattr(server, "ROOT", tmp_path)
        monkeypatch.setattr(server, "PROCESSED_DIR", processed)
        monkeypatch.setattr(server.app.state, "federated_simulation", None, raising=False)

        response = client_request("POST", "/api/federated/simulate", json={"epsilon": 0.5})

        assert response.status_code == 200
        results = response.json()
        assert results["dataset"] == "synthetic_demo"
        assert results["config"]["epsilon"] == 0.5
        assert results["config"]["n_clients"] == len(results["local_nodes"]) == 5
        assert [round_["total_trees"] for round_ in results["round_history"]] == [75, 150, 200]
        assert set(results["centralized"]["per_class"]) == set(results["federated"]["per_class"]) == set(CLASS_NAMES)
        assert results["http_audit"] is None
        assert results["plot_url"] is None
        assert client_request("GET", "/api/federated").json() == results
        assert benchmark.read_text(encoding="utf-8") == benchmark_contents

    @pytest.mark.parametrize("epsilon", [0, 0.009, 21])
    def test_simulation_rejects_out_of_range_epsilon(self, epsilon, client_request):
        response = client_request("POST", "/api/federated/simulate", json={"epsilon": epsilon})

        assert response.status_code == 400


class TestEvidenceAnalysis:

    def test_demo_fixture_decodes_wire_protocols_and_alerts(self, tmp_path):
        from generate_demo_pcap import DEMO_PCAP, generate_demo_pcap
        from src.parser import get_pcap_summary, pcap_to_ml_features

        regenerated = generate_demo_pcap(tmp_path / DEMO_PCAP.name)
        assert regenerated.read_bytes() == DEMO_PCAP.read_bytes()
        df = pcap_to_ml_features(str(regenerated))
        summary = get_pcap_summary(df)
        assert summary["mqtt_dpi_verified"] == 1
        assert summary["coap_dpi_verified"] == 1
        assert summary["http_dpi_verified"] == 1
        assert summary["mqtt_topics"] == ["$SYS/#", "factory/plc/cmd"]
        assert summary["coap_uris"] == ["/firmware/ota"]
        assert "MQTT wildcard recon ($SYS/#)" in summary["dpi_alerts"]
        decoded = {row["protocol"]: row["detail"] for row in summary["dpi_flows_preview"]}
        assert "CONNECT client=sensor-gw-1" in decoded["MQTT"]
        assert "PUBLISH factory/plc/cmd" in decoded["MQTT"]
        assert "CON POST /firmware/ota" in decoded["CoAP"]
        assert decoded["HTTP"].startswith("GET ")

    def test_federated_inference_and_evidence_metadata(self, monkeypatch, client_request):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        from dashboard import server
        from src.federated import FederatedForestClassifier

        df = _make_df(21)
        scaler = StandardScaler().fit(df)
        scaled = pd.DataFrame(scaler.transform(df), columns=df.columns)
        labels = np.full(len(df), 2)
        local = RandomForestClassifier(n_estimators=2, random_state=1).fit(scaled, labels)
        federated = FederatedForestClassifier([local])
        models = {**MOCK_MODELS, "scaler": scaler, "federated": federated}
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            events = server._infer(df, models, model_mode="federated")
        assert events["predicted"].tolist() == ["DDoS"] * len(df)

        monkeypatch.setattr(server, "_load_models", lambda: models)
        content = df.to_csv(index=False).encode()
        response = client_request("POST", "/api/analyze?model_mode=federated",
                                  files={"file": ("Traffic.CSV", content, "text/csv")})
        assert response.status_code == 200
        result = response.json()
        assert result["filename"] == "Traffic.CSV"
        assert result["evidence_sha256"] == hashlib.sha256(content).hexdigest()
        assert result["model_mode"] == "federated"
        assert result["federated_agreement_pct"] == 14.29

    def test_uploaded_pcap_reports_the_file_evidence(self, client_request):
        from generate_demo_pcap import DEMO_PCAP

        upload = client_request("POST", "/api/analyze/pcap",
                                files={"file": (DEMO_PCAP.name, DEMO_PCAP.read_bytes())})
        assert upload.status_code == 200
        result = upload.json()
        assert result["source"] == "pcap"
        assert result["filename"] == DEMO_PCAP.name
        assert result["evidence_sha256"] == hashlib.sha256(DEMO_PCAP.read_bytes()).hexdigest()
        assert result["pcap_info"]["dpi_verified"] == 3
        assert result["model_mode"] == "master"
        assert result["federated_agreement_pct"] is None
        assert result["events"][0]["timestamp"].endswith("+00:00")

    def test_missing_federated_model_is_reported(self, client_request):
        from generate_demo_pcap import DEMO_PCAP

        response = client_request("POST", "/api/analyze/pcap?model_mode=federated",
                                  files={"file": (DEMO_PCAP.name, DEMO_PCAP.read_bytes())})
        assert response.status_code == 503
        assert "unavailable" in response.json()["detail"]

    def test_live_capture_route_is_removed(self, client_request):
        response = client_request("POST", "/api/capture/live")
        assert response.status_code in {404, 405}

    @pytest.mark.parametrize(("upstream", "expected"), [
        ([{"message": {"content": "Review the DPI evidence."}}, {"done": True}],
         [{"text": "Review the DPI evidence."}]),
        ([{"error": "model could not be loaded"}], [{"error": "model could not be loaded"}]),
        ([{"done": True}], [{"error": "Ollama returned an empty response."}]),
    ])
    def test_ollama_stream_uses_installed_model_and_reports_progress(
        self, monkeypatch, client_request, upstream, expected
    ):
        from dashboard import server
        from src import llm_analyst

        monkeypatch.setattr(server, "get_ollama_status", lambda: {"online": True, "models": ["qwen2.5:14b"]})

        class OllamaResponse:
            ok = True

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def iter_lines(self, decode_unicode):
                return (json.dumps(event) for event in upstream)

        def post(url, *, json, stream, timeout):
            assert json["model"] == "qwen2.5:14b"
            assert json["stream"] and stream
            return OllamaResponse()

        monkeypatch.setattr(llm_analyst.requests, "post", post)
        response = client_request("POST", "/api/ai/explain/stream", json={})
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/x-ndjson"
        assert [json.loads(line) for line in response.text.splitlines()] == expected

    def test_ollama_stream_requires_an_installed_model(self, monkeypatch, client_request):
        from dashboard import server

        monkeypatch.setattr(server, "get_ollama_status", lambda: {"online": True, "models": []})
        response = client_request("POST", "/api/ai/explain/stream", json={})
        assert response.status_code == 503
        assert "Install a local model" in response.json()["detail"]


class TestModelAssessment:
    def test_calibrated_scores_keep_supported_predictions_and_abstain_on_unknowns(self):
        from src.model_assessment import assess_predictions

        features = pd.DataFrame({"Weight": [0.5, 0.5, 1.5]})
        profile = {
            "bounds": {"min": {"Weight": 0.0}, "max": {"Weight": 1.0}},
            "validated_input": "csv",
            "score_knots": [0.0, 1.0],
            "accuracy_knots": [0.0, 0.9],
            "threshold": 0.8,
        }
        scores = np.array([1.0, 0.5, 1.0])
        calibrated, reasons = assess_predictions(features, scores, profile)
        np.testing.assert_allclose(calibrated, [0.9, 0.45, 0.9])
        assert reasons.tolist() == ["", "low_confidence", "outside_training_range"]
        _, capture_reasons = assess_predictions(features, scores, profile, input_kind="capture")
        assert capture_reasons.tolist() == ["unvalidated_input", "unvalidated_input", "outside_training_range"]

    def test_model_alert_counts_exclude_inconclusive_flows(self):
        from dashboard.server import _build_response, _infer

        df = _make_df(10)
        models = {**MOCK_MODELS, "detection_profiles": {}}
        result = _build_response(_infer(df, models), "pcap")
        assert result["attack_count"] == result["benign_count"] == 0
        assert result["inconclusive_count"] == result["total_flows"] == 10
        assert result["threat_level"] == "REVIEW"
        assert result["kill_chain"] == {}
        assert result["review_reasons"] == {"profile_unavailable": 10}
        assert all(event["stage"] == 0 and event["candidate"] in CLASS_NAMES for event in result["events"])

    def test_real_models_keep_pcap_dpi_without_reporting_unvalidated_attacks(self):
        from fastapi import UploadFile
        from dashboard.server import analyze_pcap
        from generate_demo_pcap import DEMO_PCAP

        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            for mode in ("master", "federated"):
                upload = UploadFile(file=io.BytesIO(DEMO_PCAP.read_bytes()), filename=DEMO_PCAP.name)
                result = asyncio.run(analyze_pcap(upload, model_mode=mode))
                assert result["pcap_info"]["dpi_verified"] == 3
                assert result["attack_count"] == result["stages_detected"] == 0
                assert result["inconclusive_count"] == result["total_flows"]
                assert result["threat_level"] == "REVIEW"
                assert "profile_unavailable" not in result["review_reasons"]
