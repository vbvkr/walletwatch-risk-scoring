"""Tests for the API and the data split. Run: python -m pytest -v

They use a tiny fake model in a temporary folder, never the real data or model.
"""
import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from xgboost import XGBClassifier

import common
import explain

FEATURES = ["amount_total", "amount_max", "count_total", "age_days"]
GROUPS = {"amount": ("amount_",), "activity": ("count_",), "age": ("age_",)}


@pytest.fixture(scope="module")
def api(tmp_path_factory):
    """Train a tiny model, save it in a temporary folder and load the API from there."""
    folder = tmp_path_factory.mktemp("models")
    rng = np.random.default_rng(0)
    table = pd.DataFrame(rng.random((200, 4)), columns=FEATURES)
    model = XGBClassifier(n_estimators=10, max_depth=2, random_state=0)
    model.fit(table, (table["amount_total"] > 0.7).astype(int))

    table.insert(0, common.ADDRESS, [f"wallet_{i}" for i in range(200)])
    table["seen_in_training"] = [i < 100 for i in range(200)]
    table.to_parquet(folder / "wallets.parquet", index=False)
    joblib.dump({"model": model, "columns": FEATURES, "threshold": 0.5, "fake_data": True},
                folder / "model.joblib")

    # api.py reads these when it is imported, so change them first
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(common, "MODEL_FILE", folder / "model.joblib")
        patch.setattr(common, "WALLETS_FILE", folder / "wallets.parquet")
        patch.setattr(explain, "GROUPS", GROUPS)
        import api
        yield api


@pytest.fixture(scope="module")
def client(api):
    return TestClient(api.app)


def post(client, addresses):
    return client.post("/score/batch", json={"addresses": addresses})


# ---------- /health ----------

def test_health_is_ok_and_reports_a_fake_data_model(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "wallets_loaded": 200, "trained_on_fake_data": True}


def test_health_reports_a_real_data_model(api, client, monkeypatch):
    monkeypatch.setitem(api.bundle, "fake_data", False)
    assert client.get("/health").json()["trained_on_fake_data"] is False


# ---------- GET /score/{address} ----------

def test_single_score(client):
    response = client.get("/score/wallet_1")
    assert response.status_code == 200
    body = response.json()
    assert body["address"] == "wallet_1"
    assert 0 <= body["risk_score"] <= 1
    assert len(body["reasons"]) == 3
    assert body["seen_in_training"] is True
    assert body["trained_on_fake_data"] is True


def test_unknown_wallet_gets_404(client):
    assert client.get("/score/wallet_999").status_code == 404


def test_longest_valid_id_is_accepted(client):
    assert client.get("/score/" + "a" * 64).status_code == 404  # valid, but not in the data


BAD_IDS = ["a" * 65, "has space", "semi;colon", "<b>", "dash-ed", "é", "wallet_1\n"]


@pytest.mark.parametrize("bad_id", BAD_IDS)
def test_invalid_id_gets_422(client, bad_id):
    assert client.get(f"/score/{bad_id}".replace("\n", "%0A")).status_code == 422


def test_verdict_wording(api, client):
    body = post(client, [f"wallet_{i}" for i in range(100)]).json()
    verdicts = {r["verdict"] for r in body["results"]}
    assert verdicts == {"high risk, needs review", "no strong warning signs"}
    for r in body["results"]:
        assert (r["verdict"] == "high risk, needs review") == (r["risk_score"] >= 0.5)


# ---------- POST /score/batch ----------

def test_batch_keeps_the_order_sent(client):
    body = post(client, ["wallet_9", "wallet_2", "wallet_150"]).json()
    assert [r["address"] for r in body["results"]] == ["wallet_9", "wallet_2", "wallet_150"]


def test_batch_returns_duplicates_once_in_first_seen_order(client):
    sent = ["wallet_5", "nope_b", "wallet_3", "wallet_5", "nope_a", "nope_b", "wallet_3"]
    body = post(client, sent).json()
    assert [r["address"] for r in body["results"]] == ["wallet_5", "wallet_3"]
    assert body["not_found"] == ["nope_b", "nope_a"]


def test_batch_of_only_unknown_wallets(client):
    response = post(client, ["nope_a"])
    assert response.status_code == 200
    assert response.json()["results"] == []
    assert response.json()["not_found"] == ["nope_a"]


def test_batch_says_if_each_wallet_was_seen_in_training(client):
    body = post(client, ["wallet_99", "wallet_100", "wallet_0"]).json()
    assert [r["seen_in_training"] for r in body["results"]] == [True, False, True]


def test_batch_matches_single_scores(client):
    ids = [f"wallet_{i}" for i in range(0, 200, 10)]
    for from_batch in post(client, ids).json()["results"]:
        single = client.get(f"/score/{from_batch['address']}").json()
        single.pop("inference_ms")
        assert single == from_batch


def test_batch_uses_one_model_call_and_one_shap_call(api, client, monkeypatch):
    calls = []
    predict, explain_rows = api.model.predict_proba, api.explainer.shap
    monkeypatch.setattr(api.model, "predict_proba", lambda x: calls.append("model") or predict(x))
    monkeypatch.setattr(api.explainer, "shap", lambda x: calls.append("shap") or explain_rows(x))
    post(client, [f"wallet_{i}" for i in range(50)])
    assert sorted(calls) == ["model", "shap"]


@pytest.mark.parametrize("size, status", [(0, 422), (1, 200), (100, 200), (101, 422)])
def test_batch_size_limits(client, size, status):
    assert post(client, [f"wallet_{i}" for i in range(size)]).status_code == status


@pytest.mark.parametrize("bad_id", ["", *BAD_IDS])
def test_one_invalid_id_rejects_the_batch(client, bad_id):
    assert post(client, ["wallet_1", bad_id]).status_code == 422


@pytest.mark.parametrize("body", [{}, {"addresses": "wallet_1"}, {"addresses": [1]}, {"addresses": None}])
def test_batch_with_the_wrong_shape_gets_422(client, body):
    assert client.post("/score/batch", json=body).status_code == 422


# ---------- reasons and data split ----------

def test_reasons_add_up_to_the_raw_score(api):
    rows = api.wallets[FEATURES]
    _, by_group = api.explainer.group_effects(rows)
    raw = api.model.predict(rows, output_margin=True)
    base = float(np.ravel(api.explainer.shap.expected_value)[0])
    assert np.allclose(by_group.sum(axis=1) + base, raw, atol=1e-4)


def test_each_wallet_is_used_once_and_in_one_split():
    table = pd.DataFrame({
        common.ADDRESS: ["a", "a", "b", "b", "c", "d", "e"],
        common.TIME: [40, 5, 10, 30, 28, 35, 3],
        common.LABEL: [1, 1, 2, 2, 1, 2, common.UNKNOWN],
    })
    parts = common.split_by_time(common.one_row_per_wallet(table))
    ids = [list(part[common.ADDRESS]) for part in parts]
    # "a" goes to test because its last step is 40; "e" has no label, so it is left out
    assert [sorted(i) for i in ids] == [["c"], ["b"], ["a", "d"]]
