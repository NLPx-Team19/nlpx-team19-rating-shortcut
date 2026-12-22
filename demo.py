"""Live demo: does adding "1/10" to a review change the model's answer?  Offline, CPU only.

    python demo.py --models models --name roberta      # then open http://127.0.0.1:8019
Model A = trained on reviews with ratings, B = the same reviews with ratings deleted (seed 1 of each)."""
import argparse, json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from distilbert_pilot import encode_head_tail
from ratings import clean_html

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="models"); ap.add_argument("--name", default="roberta")
ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=8019)
a = ap.parse_args()
M = {}
for c in "AB":
    d = Path(a.models) / f"{a.name}_{c}"
    M[c] = AutoTokenizer.from_pretrained(d), AutoModelForSequenceClassification.from_pretrained(d).float().eval()
EX = json.loads(Path("demo_examples.json").read_text()) if Path("demo_examples.json").exists() else {}
PAGE = Path("demo.html").read_text()


@torch.no_grad()
def prob(cond, text):
    tok, model = M[cond]
    ids = torch.tensor(encode_head_tail(tok, [clean_html(text)], 512))
    return torch.softmax(model(input_ids=ids).logits, -1)[0, 1].item()


class H(BaseHTTPRequestHandler):
    def send(self, body, kind):
        self.send_response(200); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        if self.path == "/": self.send(PAGE.replace("/*EXAMPLES*/null", json.dumps(EX).replace("<", "\\u003c")).encode(), "text/html; charset=utf-8")
        else: self.send_error(404)

    def do_POST(self):
        t = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 200_000)))["text"]
        self.send(json.dumps({c: prob(c, t) for c in "AB"}).encode(), "application/json")

    def log_message(self, *_): pass


if __name__ == "__main__":
    print("warm-up:", {c: round(prob(c, "A wonderful film."), 3) for c in "AB"}, f"-> open http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()
