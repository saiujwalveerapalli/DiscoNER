"""The trained model of DiscoNER: discontinuous NER as word-pair relation classification.

This follows the "graph" formulation of the lecture on discontinuous NER and the W2NER model
(Li et al., 2022), in a simplified form:
  * every word of a sentence is a node; for every pair of words (i, j) the model predicts one label
      NNW         (upper triangle, i < j)   j is the next word of the same entity as i
      THW-<type>  (lower triangle, i >= j)  i is the last word and j the first word of an entity
      NONE        otherwise
  * an entity is a path head -> ... -> tail along NNW edges, closed by a THW edge from tail to
    head (a cycle), so discontinuous and overlapping entities are represented naturally.
The encoder is a pretrained multilingual transformer (XLM-RoBERTa by default), so a model
trained on English CADEC can also be run on Italian, Hindi or Chinese text.

The same file is used for training (Colab notebook train_cadec_model.ipynb) and by the server.
"""
import json
import random
import unicodedata
from pathlib import Path

NONE, NNW = 0, 1          # THW-<type k> is label 2 + k
MAX_WORDS = 100           # longer sentences are cut into pieces of this many words
MAX_SUBWORDS = 320


# ================================================================ words and sentences
def is_cjk(ch):
    o = ord(ch)
    return (0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x3040 <= o <= 0x30FF
            or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2FA1F)


def _wordy(ch):
    return unicodedata.category(ch)[0] in "LMN" and not is_cjk(ch)


def words(text):
    """Character spans of the words of any language: runs of letters, combining marks and
    digits (so Hindi vowel signs stay in their word); each Chinese/Japanese character and
    each punctuation mark is a word of its own."""
    out, i, n = [], 0, len(text)
    while i < n:
        ch = text[i]
        if ch.isspace():
            i += 1
        elif _wordy(ch):
            j = i + 1
            while j < n and _wordy(text[j]):
                j += 1
            out.append((i, j))
            i = j
        else:
            out.append((i, i + 1))
            i += 1
    return out


SENT_END = set(".!?。！？।")


def sentences(text, spans=None):
    """Split the words of a text into sentences: after . ! ? 。 ！ ？ । or at a line break;
    at most MAX_WORDS words each. Returns lists of word spans."""
    spans = words(text) if spans is None else spans
    out, cur = [], []
    for k, (s, e) in enumerate(spans):
        cur.append((s, e))
        nxt = spans[k + 1][0] if k + 1 < len(spans) else len(text)
        if text[s:e] in SENT_END or "\n" in text[e:nxt] or len(cur) >= MAX_WORDS:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def entity_words(spans_of_sentence, ent_spans):
    """Indices (in the sentence) of the words covered by an entity's character spans."""
    idx = [k for k, (ws, we) in enumerate(spans_of_sentence) if any(ws < e and we > s for s, e in ent_spans)]
    return idx


def words_to_spans(spans_of_sentence, idx):
    """Word indices -> character spans; adjacent words are merged into one fragment."""
    frags = []
    for k in sorted(idx):
        s, e = spans_of_sentence[k]
        if frags and frags[-1][2] == k - 1:
            frags[-1][1], frags[-1][2] = e, k
        else:
            frags.append([s, e, k])
    return [[s, e] for s, e, _ in frags]


# ================================================================ labels and decoding
def make_examples(text, entities, types, name=""):
    """Training examples (one per sentence) from a document and its entities.
    Returns (examples, n_entities_lost): entities crossing a sentence boundary are lost."""
    tix = {t: i for i, t in enumerate(types)}
    sents = sentences(text)
    placed = [False] * len(entities)
    examples = []
    for sent in sents:
        a, b = sent[0][0], sent[-1][1]
        cells = {}
        for n, ent in enumerate(entities):
            if ent["type"] not in tix or not all(a <= s and e <= b for s, e in ent["spans"]):
                continue
            idx = entity_words(sent, ent["spans"])
            if not idx:
                continue
            placed[n] = True
            for x, y in zip(idx, idx[1:]):
                cells[(x, y)] = NNW
            cells[(idx[-1], idx[0])] = 2 + tix[ent["type"]]
        examples.append({"name": name, "words": [text[s:e] for s, e in sent], "spans": sent,
                         "cells": sorted([i, j, l] for (i, j), l in cells.items())})
    lost = sum(1 for n, e in enumerate(entities) if e["type"] in tix and not placed[n])
    return examples, lost


def decode(grid, n, max_paths=50):
    """grid[i][j] = predicted label. Returns a set of (type index, tuple of word indices)."""
    nxt = {i: [j for j in range(i + 1, n) if grid[i][j] == NNW] for i in range(n)}
    found = set()
    for tail in range(n):
        for head in range(tail + 1):
            lab = grid[tail][head]
            if lab < 2:
                continue
            t = lab - 2
            if head == tail:
                found.add((t, (head,)))
                continue
            paths, stack = 0, [(head, (head,))]
            while stack and paths < max_paths:
                node, path = stack.pop()
                for j in nxt[node]:
                    if j == tail:
                        found.add((t, path + (tail,)))
                        paths += 1
                    elif j < tail and len(path) < 40:
                        stack.append((j, path + (j,)))
    return found


def grid_from_cells(cells, n):
    g = [[NONE] * n for _ in range(n)]
    for i, j, l in cells:
        if i < n and j < n:
            g[i][j] = l
    return g


# ================================================================ the network
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def distance_bucket(d):
    """Signed word distance -> 19 buckets (0, +-1, +-2, +-3, +-4..7, ... , +-64..)."""
    a = abs(d)
    b = a if a < 4 else min(8, 2 + a.bit_length() - 1)
    return b if d >= 0 else 9 + b if b else 0


def build_model(encoder, n_labels, hidden=256, dist_dim=20, dropout=0.2):
    torch, nn = _torch()

    class W2NERModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            H = encoder.config.hidden_size
            self.proj = nn.Sequential(nn.Linear(H, hidden), nn.GELU(), nn.Dropout(dropout))
            self.dist = nn.Embedding(19, dist_dim)
            self.biaffine = nn.Parameter(torch.zeros(n_labels, hidden + 1, hidden + 1))
            nn.init.xavier_normal_(self.biaffine)
            self.mlp = nn.Sequential(nn.Linear(3 * hidden + dist_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(hidden, n_labels))

        def forward(self, input_ids, attention_mask, word_index, word_mask, dist):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            w = torch.gather(h, 1, word_index.unsqueeze(-1).expand(-1, -1, h.size(-1)))   # first sub-word of each word
            w = self.proj(w)                                                                # B, W, d
            B, W, d = w.shape
            ones = torch.ones(B, W, 1, device=w.device, dtype=w.dtype)
            wb = torch.cat([w, ones], -1)
            bi = torch.einsum("bxi,lij,byj->bxyl", wb, self.biaffine, wb)                    # B, W, W, L
            hi, hj = w.unsqueeze(2).expand(B, W, W, d), w.unsqueeze(1).expand(B, W, W, d)
            pair = torch.cat([hi, hj, hi * hj, self.dist(dist)], -1)
            return bi + self.mlp(pair)

    return W2NERModel()


def collate(batch, tokenizer, device="cpu", with_labels=True):
    """Tensors for a list of sentence examples (dicts with 'words' and, for training, 'cells')."""
    torch, _ = _torch()
    enc = tokenizer([ex["words"] for ex in batch], is_split_into_words=True, truncation=True,
                    max_length=MAX_SUBWORDS, padding=True, return_tensors="pt")
    W = max(len(ex["words"]) for ex in batch)
    word_index = torch.zeros(len(batch), W, dtype=torch.long)
    word_mask = torch.zeros(len(batch), W, dtype=torch.bool)
    for b in range(len(batch)):
        seen = set()
        for pos, wid in enumerate(enc.word_ids(b)):
            if wid is not None and wid not in seen and wid < W:
                seen.add(wid)
                word_index[b, wid] = pos
                word_mask[b, wid] = True
    idx = torch.arange(W)
    dist = torch.tensor([[distance_bucket(int(i - j)) for j in idx] for i in idx]).unsqueeze(0).expand(len(batch), W, W)
    out = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device),
           "word_index": word_index.to(device), "word_mask": word_mask.to(device), "dist": dist.contiguous().to(device)}
    if with_labels:
        labels = torch.full((len(batch), W, W), -100, dtype=torch.long)
        for b, ex in enumerate(batch):
            m = word_mask[b]
            labels[b][m.unsqueeze(1) & m.unsqueeze(0)] = NONE
            for i, j, l in ex["cells"]:
                if i < W and j < W and m[i] and m[j]:
                    labels[b, i, j] = l
        out["labels"] = labels.to(device)
    return out


def predict_examples(model, tokenizer, examples, device="cpu", batch_size=16):
    """Predicted entity word sets for each example."""
    torch, _ = _torch()
    model.eval()
    results = []
    with torch.no_grad():
        for k in range(0, len(examples), batch_size):
            batch = examples[k:k + batch_size]
            t = collate(batch, tokenizer, device, with_labels=False)
            logits = model(t["input_ids"], t["attention_mask"], t["word_index"], t["word_mask"], t["dist"])
            pred = logits.argmax(-1).cpu().tolist()
            for b, ex in enumerate(batch):
                n = int(t["word_mask"][b].sum())
                results.append(decode(pred[b], n))
    return results


# ================================================================ scoring (same rules as the app)
def canonical(text, spans):
    """Merge fragments separated only by spaces: CADEC sometimes annotates "uterine" and
    "cramping" as two adjacent fragments, which is the same entity as "uterine cramping"."""
    out = []
    for s, e in sorted(map(tuple, spans)):
        if out and text[out[-1][1]:s].strip() == "":
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return tuple(map(tuple, out))


def score(triples, types):
    """triples: list of (predicted, gold, text); entities are {'type','spans'}. Micro P/R/F1,
    with fragments compared after canonical() on both sides."""
    from collections import Counter

    def prf(keyfn, filt=lambda e, t: True):
        tp = n_p = n_g = 0
        for pred, gold, text in triples:
            p = Counter(keyfn(e, text) for e in pred if filt(e, text))
            g = Counter(keyfn(e, text) for e in gold if filt(e, text))
            tp += sum((p & g).values()); n_p += sum(p.values()); n_g += sum(g.values())
        P, R = (tp / n_p if n_p else 0.0), (tp / n_g if n_g else 0.0)
        return {"p": P, "r": R, "f1": 2 * P * R / (P + R) if P + R else 0.0, "tp": tp, "pred": n_p, "gold": n_g}
    sp = lambda e, text: canonical(text, e["spans"])
    disc = lambda e, text: len(canonical(text, e["spans"])) > 1
    out = {"strict": prf(lambda e, t: (e["type"], sp(e, t))), "fragments": prf(sp),
           "discontinuous": prf(lambda e, t: (e["type"], sp(e, t)), disc)}
    for ty in types:
        out["type " + ty] = prf(lambda e, t: (e["type"], sp(e, t)), lambda e, t, ty=ty: e["type"] == ty)
    return out


def load_brat_folder(folder):
    """Read a BRAT corpus such as CADEC: folder/text/X.txt with folder/original/X.ann
    (or X.txt and X.ann side by side). Returns [{'name','text','entities'}]."""
    folder = Path(folder)
    texts = sorted(folder.glob("text/*.txt")) or sorted(folder.glob("*.txt"))
    posts = []
    for t in texts:
        ann = next((p for p in [folder / "original" / (t.stem + ".ann"), t.with_suffix(".ann")] if p.exists()), None)
        if ann is None:
            continue
        text = t.read_bytes().decode("utf-8-sig", errors="replace")
        ents = []
        for line in ann.read_text(encoding="utf-8", errors="replace").splitlines():
            cols = line.split("\t")
            if len(cols) < 2 or not cols[0].startswith("T") or not cols[0][1:].isdigit():
                continue
            etype, _, offs = cols[1].strip().partition(" ")
            try:
                spans = sorted([int(x) for x in part.split()] for part in offs.split(";"))
            except ValueError:
                continue
            if all(len(sp) == 2 and 0 <= sp[0] < sp[1] <= len(text) for sp in spans):
                ents.append({"id": cols[0], "type": etype, "spans": spans})
        posts.append({"name": t.stem, "text": text, "entities": ents})
    return posts


def predict_posts(model, tokenizer, posts, types, device="cpu", batch_size=16):
    """Predict every post; returns (score dict, {name: predicted entities})."""
    triples, preds = [], {}
    for p in posts:
        sents = sentences(p["text"])
        exs = [{"words": [p["text"][s:e] for s, e in sent], "spans": sent} for sent in sents]
        ents = []
        for ex, found in zip(exs, predict_examples(model, tokenizer, exs, device, batch_size)):
            ents += [{"type": types[t], "spans": words_to_spans(ex["spans"], idx)} for t, idx in sorted(found)]
        preds[p["name"]] = ents
        triples.append((ents, p["entities"], p["text"]))
    return score(triples, types), preds


def split_posts(posts, seed=42, frac=(0.70, 0.15)):
    """Shuffle and split documents into train / validation / test (70/15/15)."""
    posts = sorted(posts, key=lambda p: p["name"])
    random.Random(seed).shuffle(posts)
    a, b = int(len(posts) * frac[0]), int(len(posts) * (frac[0] + frac[1]))
    return posts[:a], posts[a:b], posts[b:]


# ================================================================ saved model, used by the server
class Predictor:
    """Loads a model saved by the training notebook (folder with config.json, head.pt,
    encoder/ and tokenizer/) and annotates any text."""

    def __init__(self, folder, device=None):
        torch, _ = _torch()
        from transformers import AutoModel, AutoTokenizer
        folder = Path(folder)
        self.config = json.loads((folder / "config.json").read_text())
        self.types = self.config["types"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(folder / "tokenizer")
        encoder = AutoModel.from_pretrained(folder / "encoder").float()
        self.model = build_model(encoder, 2 + len(self.types), hidden=self.config["hidden"],
                                 dist_dim=self.config["dist_dim"])
        head = torch.load(folder / "head.pt", map_location="cpu")
        self.model.load_state_dict(head, strict=False)      # head weights; the encoder is loaded above
        self.model.to(self.device).eval()

    def predict(self, text, progress=None, batch_size=16):
        sents = sentences(text)
        examples = [{"words": [text[s:e] for s, e in sent], "spans": sent} for sent in sents]
        entities, seen = [], set()
        for k in range(0, len(examples), batch_size):
            part = examples[k:k + batch_size]
            for ex, found in zip(part, predict_examples(self.model, self.tokenizer, part, self.device, batch_size)):
                for t, idx in sorted(found):
                    spans = words_to_spans(ex["spans"], idx)
                    key = (t, tuple(map(tuple, spans)))
                    if key not in seen:
                        seen.add(key)
                        entities.append({"id": f"M{len(entities) + 1}", "type": self.types[t], "spans": spans})
            if progress:
                progress(min(k + batch_size, len(examples)), len(examples))
        entities.sort(key=lambda e: (e["spans"][0][0], e["id"]))
        return entities


def save_model(model, tokenizer, folder, types, base, hidden=256, dist_dim=20, scores=None):
    """Save in the folder layout that Predictor reads (encoder in half precision: ~0.5 GB)."""
    torch, _ = _torch()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    head = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("encoder.")}
    torch.save(head, folder / "head.pt")
    import copy
    copy.deepcopy(model.encoder).half().save_pretrained(folder / "encoder")
    tokenizer.save_pretrained(folder / "tokenizer")
    (folder / "config.json").write_text(json.dumps({"types": types, "base": base, "hidden": hidden,
                                                    "dist_dim": dist_dim, "scores": scores or {}}, indent=1))
