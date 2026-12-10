"""The language model that annotates alongside the user (runs locally with Ollama).

Problem formulation (as in the lecture on discontinuous NER): the input is a text, the output
is a set of entities, each one a type plus the ordered list of its fragments. Because the
number of entities is not known in advance, we treat it as generation: an instruction-tuned
LLM writes the entities as JSON, copying every fragment from the text, and we locate the
fragments in the text to obtain character offsets.

The model is not trained on a fixed dataset: the prompt contains the user's own entity types
(with their descriptions) and a few annotated examples taken from a collection (the user's
annotations, or CADEC). Any language the model knows works (English, Italian, Hindi, Chinese, ...).

Setup:  install Ollama (https://ollama.com), then  `ollama pull qwen2.5:7b`
Config: DISCONER_OLLAMA_URL (default http://localhost:11434), DISCONER_LLM_MODEL (default qwen2.5:7b)
"""
import json
import os
import re
import time
import urllib.error
import urllib.request

from .extract import norm_spans

OLLAMA_URL = os.environ.get("DISCONER_OLLAMA_URL", "http://localhost:11434").rstrip("/")
MODEL = os.environ.get("DISCONER_LLM_MODEL", "qwen2.5:7b")
CHUNK_CHARS = 1200       # text sent to the model at once
EXAMPLE_CHARS = 450      # length of one few-shot example

SYSTEM = """You are an expert annotator for named entity recognition (NER).
Find every entity of the given types in the text.
Entities can be DISCONTINUOUS: one entity may consist of several fragments separated by other words.
For example, in "severe pain in my legs and arms" there are two entities: "pain in my legs" (one fragment) and "pain ... arms" (fragments ["pain", "arms"]).
Different entities may share words, like "pain" above.
Rules:
- Copy every fragment EXACTLY as written in the text (same language, same spelling, same characters); never translate or paraphrase.
- List the fragments of an entity in the order they appear in the text.
- Use only the entity types listed below.
- Answer only with JSON: {"entities": [{"type": "...", "fragments": ["...", "..."]}]}. If there is no entity, answer {"entities": []}."""

SCHEMA = {"type": "object", "properties": {"entities": {"type": "array", "items": {
    "type": "object", "properties": {"type": {"type": "string"}, "fragments": {"type": "array", "items": {"type": "string"}}},
    "required": ["type", "fragments"]}}}, "required": ["entities"]}


class ModelUnavailable(RuntimeError):
    pass


# ---------------------------------------------------------------- Ollama
def _post(path, body, timeout=600):
    req = urllib.request.Request(OLLAMA_URL + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as err:
        raise ModelUnavailable(f"Ollama error {err.code}: {err.read()[:300].decode(errors='replace')}")
    except (urllib.error.URLError, OSError) as err:
        raise ModelUnavailable(f"cannot reach Ollama at {OLLAMA_URL} ({err})")


def status():
    try:
        with urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=3) as r:
            names = [m["name"] for m in json.loads(r.read()).get("models", [])]
    except (urllib.error.URLError, OSError, ValueError) as err:
        return {"available": False, "model": MODEL, "url": OLLAMA_URL,
                "hint": f"Ollama is not running at {OLLAMA_URL}. Install it from https://ollama.com and run: ollama pull {MODEL}",
                "error": str(err)}
    found = MODEL in names or f"{MODEL}:latest" in names
    return {"available": found, "model": MODEL, "url": OLLAMA_URL, "installed": names,
            "hint": None if found else f"Run: ollama pull {MODEL}"}


def chat(messages):
    body = {"model": MODEL, "messages": messages, "stream": False, "format": SCHEMA,
            "options": {"temperature": 0, "num_ctx": 8192}}
    out = _post("/api/chat", body)
    content = out.get("message", {}).get("content", "")
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.S)       # tolerate text around the JSON
        return json.loads(m.group(0)) if m else {"entities": []}


# ---------------------------------------------------------------- text handling
_SENT_END = re.compile(r"(?<=[.!?。！？।])\s*|\n+")


def chunks(text, size=CHUNK_CHARS):
    """Split text into pieces of at most `size` characters at sentence or line ends.
    Returns (start, end) offsets; the pieces cover the text in order."""
    if len(text) <= size:
        return [(0, len(text))] if text.strip() else []
    cuts = [m.end() for m in _SENT_END.finditer(text)] + [len(text)]
    out, start, last = [], 0, 0
    for c in cuts:
        if c - start > size and last > start:
            out.append((start, last))
            start = last
        while c - start > size:                       # one very long sentence: hard cut
            out.append((start, start + size))
            start += size
        last = c
    if start < len(text):
        out.append((start, len(text)))
    return [(a, b) for a, b in out if text[a:b].strip()]


def locate(text, fragments, start=0):
    """Find the fragments, in order, in text[start:]. Returns sorted spans or None."""
    spans, pos = [], start
    low = text.lower() if len(text.lower()) == len(text) else None
    for frag in fragments:
        frag = str(frag).strip()
        if not frag:
            continue
        i = text.find(frag, pos)
        if i < 0 and low is not None:
            i = low.find(frag.lower(), pos)
        if i < 0:                                     # model listed fragments out of order
            i = text.find(frag, start)
        if i < 0:
            frag2 = " ".join(frag.split())            # model normalised the spaces
            m = re.search(r"\s+".join(map(re.escape, frag2.split())), text[start:]) if frag2 else None
            if not m:
                return None
            i, frag = start + m.start(), m.group(0)
        spans.append([i, i + len(frag)])
        pos = i + len(frag)
    return norm_spans(spans) if spans else None


def type_block(types):
    lines = []
    for t in types:
        desc = (t.get("description") or "").strip()
        lines.append(f"- {t['name']}" + (f": {desc}" if desc else ""))
    return "\n".join(lines)


def example_from(text, entities, types, max_chars=EXAMPLE_CHARS):
    """Pick the piece of an annotated document with the most (preferably discontinuous)
    entities, as a few-shot example. Returns {"text", "answer"} or None."""
    names = {t["name"] for t in types}
    best = None
    for a, b in chunks(text, max_chars):
        inside = [e for e in entities if e["type"] in names and all(a <= s and t <= b for s, t in e["spans"])]
        if not inside:
            continue
        score = (sum(len(e["spans"]) > 1 for e in inside), len(inside))
        if best is None or score > best[0]:
            best = (score, a, b, inside)
    if best is None:
        return None
    _, a, b, inside = best
    ents = [{"type": e["type"], "fragments": [text[s:t] for s, t in sorted(e["spans"])]}
            for e in sorted(inside, key=lambda e: min(s for s, _ in e["spans"]))]
    return {"text": text[a:b], "answer": {"entities": ents}}


# ---------------------------------------------------------------- prediction
def predict(text, types, examples=(), progress=None, chat_fn=None):
    """Annotate `text` with the given entity types. Returns (entities, info)."""
    chat_fn = chat_fn or chat
    t0 = time.time()
    names = {t["name"].lower(): t["name"] for t in types}
    system = SYSTEM + "\n\nEntity types:\n" + type_block(types)
    shots = []
    for ex in examples:
        shots += [{"role": "user", "content": "Text:\n" + ex["text"]},
                  {"role": "assistant", "content": json.dumps(ex["answer"], ensure_ascii=False)}]
    pieces = chunks(text)
    entities, seen, dropped = [], set(), []
    for k, (a, b) in enumerate(pieces):
        answer = chat_fn([{"role": "system", "content": system}, *shots,
                          {"role": "user", "content": "Text:\n" + text[a:b]}])
        for e in answer.get("entities", []) if isinstance(answer, dict) else []:
            etype = names.get(str(e.get("type", "")).strip().lower())
            frags = e.get("fragments") or []
            if isinstance(frags, str):
                frags = [frags]
            spans = locate(text[:b], frags, a) if etype else None
            if not spans:
                dropped.append({"type": e.get("type"), "fragments": frags})
                continue
            key = (etype, tuple(map(tuple, spans)))
            if key in seen:
                continue
            seen.add(key)
            entities.append({"id": f"M{len(entities) + 1}", "type": etype, "spans": spans})
        if progress:
            progress(k + 1, len(pieces))
    info = {"model": MODEL, "chunks": len(pieces), "examples": len(examples), "dropped": dropped[:50],
            "n_dropped": len(dropped), "seconds": round(time.time() - t0, 1)}
    return entities, info
