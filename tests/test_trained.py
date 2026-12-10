"""The trained model (backend/w2ner.py): word splitting, label encoding/decoding, and the server
running a saved model. A tiny random transformer stands in for XLM-RoBERTa (no download)."""
import pytest
from fastapi.testclient import TestClient

from backend import app as app_module, w2ner

TYPES = ["ADR", "Drug", "Disease", "Symptom", "Finding"]


def test_words_in_four_languages():
    t = "Lipitor gave me pain, then स्वास्थ्य and 我的腿疼."
    ws = [t[s:e] for s, e in w2ner.words(t)]
    assert ws[:5] == ["Lipitor", "gave", "me", "pain", ","]
    assert "स्वास्थ्य" in ws                                  # vowel signs and virama stay inside the word
    assert ws[-5:] == ["我", "的", "腿", "疼", "."]             # Chinese: one character per word


def test_labels_decode_back_to_the_same_entities():
    text = "Patient reports productive cough with white or bloody sputum. Then Lipitor."
    i = text.index
    ents = [{"type": "Symptom", "spans": [[i("cough"), i("cough") + 5], [i("white"), i("white") + 5], [i("sputum"), i("sputum") + 6]]},
            {"type": "Symptom", "spans": [[i("cough"), i("cough") + 5], [i("bloody"), i("sputum") + 6]]},
            {"type": "Drug", "spans": [[i("Lipitor"), i("Lipitor") + 7]]}]
    exs, lost = w2ner.make_examples(text, ents, TYPES)
    assert lost == 0 and len(exs) == 2
    found = []
    for ex in exs:
        for t, idx in w2ner.decode(w2ner.grid_from_cells(ex["cells"], len(ex["words"])), len(ex["words"])):
            found.append((TYPES[t], w2ner.words_to_spans(ex["spans"], idx)))
    assert sorted(found) == sorted((e["type"], e["spans"]) for e in ents)


def test_canonical_scoring_merges_adjacent_fragments():
    text = "severe uterine cramping"
    gold = [{"type": "ADR", "spans": [[0, 6], [7, 14], [15, 23]]}]
    pred = [{"type": "ADR", "spans": [[0, 23]]}]
    assert w2ner.score([(pred, gold, text)], TYPES)["strict"]["f1"] == 1.0


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, XLMRobertaConfig, XLMRobertaModel
    corpus = ["Lipitor gave me severe pain in my legs and arms .", "我 的 腿 和 手臂 都 很 疼", "लिपिटर दर्द"] * 20
    tk = Tokenizer(models.WordPiece(unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.train_from_iterator(corpus, trainers.WordPieceTrainer(vocab_size=300, special_tokens=["<s>", "<pad>", "</s>", "<unk>"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    enc = XLMRobertaModel(XLMRobertaConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                           intermediate_size=64, max_position_embeddings=400, pad_token_id=1))
    torch.manual_seed(0)
    model = w2ner.build_model(enc, 2 + len(TYPES), hidden=32)
    with torch.no_grad():                    # make every word a one-word Drug: a deterministic "prediction"
        model.mlp[-1].bias[:] = torch.tensor([0, 0, 0, 50.0, 0, 0, 0])
        model.mlp[-1].weight.zero_()
    folder = tmp_path_factory.mktemp("ner") / "ner_model"
    w2ner.save_model(model, tok, folder, TYPES, "tiny-test", hidden=32, scores={"test": {"strict": {"f1": 0.5}}})
    return folder


def test_server_runs_the_trained_model(tiny_model, monkeypatch):
    monkeypatch.setattr(app_module.trained, "folder", tiny_model)
    monkeypatch.setattr(app_module.trained, "_predictor", None)
    client = TestClient(app_module.app)
    st = client.get("/api/model").json()
    assert st["default"] == "trained" and st["trained"]["types"] == TYPES and st["trained"]["test_f1"] == {"strict": 0.5}
    for name, text in [("en.txt", "Lipitor gave me pain."), ("zh.txt", "我的腿疼。")]:
        r = client.post("/api/documents?wait=true", files=[("files", (name, text.encode()))], data={"collection": "Trained"})
        doc = r.json()["created"][0]["id"]
        job = client.post(f"/api/documents/{doc}/predict?wait=true", json={"model": "trained"}).json()
        assert job["status"] == "done", job
        p = client.get(f"/api/documents/{doc}/prediction").json()
        words = [text[s:e] for s, e in w2ner.words(text)]
        assert [text[s:e] for e in p["entities"] for s, e in e["spans"]] == words   # one Drug per word
        assert all(e["type"] == "Drug" for e in p["entities"]) and p["info"]["kind"] == "trained"


def test_trained_model_missing_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module.trained, "folder", tmp_path / "nothing")
    client = TestClient(app_module.app)
    r = client.post("/api/documents?wait=true", files=[("files", ("a.txt", b"Lipitor."))], data={"collection": "NoModel2"})
    doc = r.json()["created"][0]["id"]
    resp = client.post(f"/api/documents/{doc}/predict", json={"model": "trained"})
    assert resp.status_code == 503 and "train" in resp.json()["detail"]
