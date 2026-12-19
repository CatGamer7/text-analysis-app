import csv
import io
import json
import time

from fastapi.testclient import TestClient

from app.main import app


MODELS = ["rubert-sentiment-conversational", "ner-wikineural-multi", "rubert-emotion-ru"]
TEXT = "Анна Петрова приехала в Москву и очень рада посетить МГУ."


def test_three_bundled_models_and_entities():
    with TestClient(app) as client:
        health = client.get("/api/v1/health").json()
        assert set(MODELS) <= set(health["bundled_models"])
        response = client.post("/api/v1/probe/multi", json={"text": TEXT, "model_ids": MODELS})
        assert response.status_code == 200
        results = response.json()["results"]
        assert [result["model_id"] for result in results] == MODELS
        assert all(not result["is_mock"] for result in results)
        entities = results[1]["entities"]
        assert {"PER", "LOC"} <= {entity["label"] for entity in entities}
        assert all(TEXT[entity["start"]:entity["end"]] == entity["text"] for entity in entities)


def test_multi_rejects_duplicate_and_unknown_models():
    with TestClient(app) as client:
        for model_ids, expected in [([], 422), ([MODELS[0], MODELS[0]], 422), (["unknown"], 404)]:
            response = client.post("/api/v1/probe/multi", json={"text": TEXT, "model_ids": model_ids})
            assert response.status_code == expected


def test_select_two_real_sentiment_models():
    with TestClient(app) as client:
        selected = ["rubert-sentiment-conversational", "rubert-tiny2-sentiment"]
        health = client.get("/api/v1/health").json()
        assert set(selected) <= set(health["bundled_models"])
        response = client.post("/api/v1/probe/multi", json={
            "text": "Отличный проект, я очень доволен результатом!",
            "model_ids": selected,
        })
        assert response.status_code == 200
        results = response.json()["results"]
        assert [result["model_id"] for result in results] == selected
        assert all(not result["is_mock"] for result in results)


def test_ner_csv_has_entities_and_progress():
    with TestClient(app) as client:
        source = io.StringIO()
        writer = csv.writer(source)
        writer.writerow(["text"])
        writer.writerow([TEXT])
        response = client.post(
            "/api/v1/files/process",
            files={"file": ("sample.csv", source.getvalue().encode("utf-8"), "text/csv")},
            data={"model_id": MODELS[1]},
        )
        assert response.status_code == 202
        task = f"/api/v1/files/tasks/{response.json()['task_id']}"
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            status = client.get(task).json()
            if status["status"] in {"completed", "failed"}:
                break
            time.sleep(0.1)
        assert status["status"] == "completed", status
        assert status["processed_rows"] == status["model_rows"] == 1
        export = client.get(task + "/download")
        assert export.status_code == 200
        rows = list(csv.DictReader(io.StringIO(export.content.decode("utf-8-sig"))))
        assert {"PER", "LOC"} <= {entity["label"] for entity in json.loads(rows[0]["entities_json"])}
