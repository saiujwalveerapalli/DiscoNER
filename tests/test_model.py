"""The language model integration, against a fake Ollama server (tests/fake_ollama.py)."""
import json
import time

import pytest
from fastapi.testclient import TestClient

from backend import app as app_module, llm
from tests import fake_ollama

client = TestClient(app_module.app)


@pytest.fixture()
def ollama(monkeypatch):
    server, url = fake_ollama.start()
    monkeypatch.setattr(llm, "OLLAMA_URL", url)
    fake_ollama.Handler.requests.clear()
    yield fake_ollama.Handler
    server.shutdown()


def upload(name, text, collection):
    r = client.post("/api/documents?wait=true", files=[("files", (name, text.encode()))], data={"collection": collection})
    return r.json()["created"][0]["id"]


def test_model_unavailable_is_reported(monkeypatch):
    monkeypatch.setattr(llm, "OLLAMA_URL", "http://127.0.0.1:9")
    assert client.get("/api/model").json()["llm"]["available"] is False
    doc = upload("x.txt", "Lipitor gave me pain.", "NoModel")
    r = client.post(f"/api/documents/{doc}/predict", json={"model": "llm"})
    assert r.status_code == 503 and "ollama" in r.json()["detail"].lower()


def test_predict_any_language_with_discontinuous(ollama):
    texts = {"en.txt": "After Lipitor she had severe pain in her legs and arms.",
             "it.txt": "Dopo il Lipitor ho avuto un forte dolore alle gambe e alle braccia.",
             "zh.txt": "服用立普妥两周后，我的腿和手臂都很疼。",
             "hi.txt": "लिपिटर लेने के बाद मेरे पैरों और बाहों में तेज़ दर्द था।"}
    for name, text in texts.items():
        doc = upload(name, text, "Model langs")
        r = client.post(f"/api/documents/{doc}/predict?wait=true", json={"model": "llm", "examples_from": None})
        assert r.json()["status"] == "done", r.json()
        p = client.get(f"/api/documents/{doc}/prediction").json()
        found = {(e["type"], tuple(text[s:t] for s, t in e["spans"])) for e in p["entities"]}
        disc = [f for _, f in found if len(f) > 1]
        assert any(t == "Drug" for t, _ in found) and disc, (name, found)
        assert p["info"]["n_dropped"] == 1                      # the invented entity is not in the text


def test_examples_come_from_user_annotations(ollama):
    col_doc = upload("annotated.txt", "Voltaren gave me stomach pain and pain in my arms.", "Few-shot")
    t = "Voltaren gave me stomach pain and pain in my arms."
    client.put(f"/api/documents/{col_doc}", json={"status": "done", "entities": [
        {"id": "T1", "type": "Drug", "spans": [[0, 8]]},
        {"id": "T2", "type": "ADR", "spans": [[t.index("pain in"), t.index("pain in") + 4], [t.index("arms"), t.index("arms") + 4]]}]})
    new_doc = upload("new.txt", "Lipitor gave me stomach pain.", "Few-shot")
    client.post(f"/api/documents/{new_doc}/predict?wait=true", json={"model": "llm", "examples_from": "same", "k": 2})
    msgs = ollama.requests[-1]["messages"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    shot = json.loads(msgs[2]["content"])
    assert {"type": "ADR", "fragments": ["pain", "arms"]} in shot["entities"]
    assert client.get(f"/api/documents/{new_doc}/prediction").json()["info"]["examples"] == 1


def test_predict_whole_collection_in_background(ollama):
    for i in range(3):
        upload(f"c{i}.txt", "After Lipitor I had pain in my legs and arms.", "Batch")
    col = next(c["id"] for c in client.get("/api/collections").json() if c["name"] == "Batch")
    r = client.post(f"/api/collections/{col}/predict", json={"model": "llm", "examples_from": None}).json()
    assert r["documents"] == 3
    for _ in range(200):
        job = client.get(f"/api/jobs/{r['job_id']}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.05)
    assert job["status"] == "done" and job["result"] == {"documents": 3, "failed": 0}
    again = client.post(f"/api/collections/{col}/predict", json={"model": "llm", "examples_from": None}).json()
    assert again["documents"] == 0                              # only documents without a prediction


def test_chunks_and_locate():
    text = "First sentence here. " * 100
    pieces = llm.chunks(text, 300)
    assert pieces[0][0] == 0 and pieces[-1][1] == len(text) and all(b - a <= 300 for a, b in pieces)
    assert all(pieces[i][1] == pieces[i + 1][0] for i in range(len(pieces) - 1))
    t = "I had pain in my legs and arms."
    assert llm.locate(t, ["pain", "arms"]) == [[6, 10], [26, 30]]
    assert llm.locate(t, ["PAIN", "Arms"]) == [[6, 10], [26, 30]]
    assert llm.locate(t, ["legs  and"]) == [[17, 25]]
    assert llm.locate(t, ["knees"]) is None
