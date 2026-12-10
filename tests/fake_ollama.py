"""A tiny stand-in for Ollama's HTTP API, used by the tests (no real model needed).
It "annotates" by looking up a small multilingual lexicon, including discontinuous entities."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LEXICON = [
    ("Drug", ["Lipitor"]), ("Drug", ["立普妥"]), ("Drug", ["लिपिटर"]), ("Drug", ["Voltaren"]),
    ("ADR", ["pain", "arms"]), ("ADR", ["pain in her legs"]), ("ADR", ["stomach pain"]),
    ("ADR", ["dolore", "braccia"]), ("ADR", ["dolore alle gambe"]),
    ("ADR", ["腿", "疼"]), ("ADR", ["手臂都很疼"]),
    ("ADR", ["पैरों", "दर्द"]), ("ADR", ["बाहों में तेज़ दर्द"]),
    ("Symptom", ["cough", "white", "sputum"]), ("Symptom", ["cough", "bloody sputum"]),
    ("Disease", ["invented disease that is not in the text"]),          # must be dropped by DiscoNER
]


class Handler(BaseHTTPRequestHandler):
    requests = []

    def log_message(self, *a):
        pass

    def _send(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/tags":
            self._send({"models": [{"name": "qwen2.5:7b"}]})
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.requests.append(body)
        text = body["messages"][-1]["content"]
        allowed = body["messages"][0]["content"]
        ents = [{"type": t, "fragments": f} for t, f in LEXICON
                if f"- {t}" in allowed and (all(x in text for x in f) or t == "Disease")]
        self._send({"message": {"role": "assistant", "content": json.dumps({"entities": ents}, ensure_ascii=False)}})


def start():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


if __name__ == "__main__":              # run on a fixed port for manual browser tests
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 11434
    print(f"fake Ollama on http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
