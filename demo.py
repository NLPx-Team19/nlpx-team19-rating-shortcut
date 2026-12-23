"""Live demo: does adding "1/10" to a review change the model's answer?  Runs on the CPU, on this computer only.

    bash run.sh demo          # installs, downloads the two models once (506 MB), opens http://127.0.0.1:8019
    python demo.py            # the same, if torch and transformers are already installed

Model A = RoBERTa trained on reviews with ratings, B = the same reviews with ratings deleted (seed 1 of each)."""
import argparse, hashlib, json, os, re, shutil, sys, threading, urllib.request, webbrowser, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = "https://github.com/muhsinduysak1/nlpx-team19-rating-shortcut/releases/download/models-v1"
ZIPS = {"A": "554a4d14d58352ad05ef5115feae7b56a291aec38a0c00a8cf564048c4b6feac",
        "B": "cfc0942fcb7fc9d9c8362f9f9cd416f8434b11c00e18c9f871546e5128404717"}
FILES = {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"}
PAGE = {"/": ("demo_page/index.html", "text/html"), "/app.js": ("demo_page/app.js", "text/javascript"),
        "/style.css": ("demo_page/style.css", "text/css"), "/examples.json": ("demo_examples.json", "application/json")}
MAX_CHARS = 5000


def fetch(cond, models, source):
    """Download one model, accept only the exact file we published, unpack it."""
    folder, part = models / f"roberta_{cond}", models / f"roberta_{cond}.part"
    if (folder / "model.safetensors").exists():
        return
    models.mkdir(parents=True, exist_ok=True)
    name, digest, done = f"team19-roberta-{cond}.zip", hashlib.sha256(), 0
    with urllib.request.urlopen(f"{source}/{name}", timeout=60) as r, open(part, "wb") as out:
        while block := r.read(1 << 20):
            out.write(block); digest.update(block); done += len(block)
            print(f"\rdownloading {name}: {done / 1e6:.0f} of 253 MB", end="", flush=True)
    print()
    if digest.hexdigest() != ZIPS[cond]:
        part.unlink(); sys.exit(f"{name} is not the file we published. Please try again.")
    fresh = models / f"roberta_{cond}.new"
    shutil.rmtree(fresh, ignore_errors=True); fresh.mkdir()
    with zipfile.ZipFile(part) as z:
        for f in FILES:
            with z.open(f"roberta_{cond}/{f}") as a, open(fresh / f, "wb") as b: shutil.copyfileobj(a, b)
    folder.exists() and shutil.rmtree(folder)
    fresh.rename(folder); part.unlink()


class Models:
    def __init__(self, models):
        import torch
        from tokenizers import Tokenizer
        from transformers import AutoModelForSequenceClassification
        self.torch, self.lock, self.pairs = torch, threading.Lock(), {}
        for c in "AB":
            d = models / f"roberta_{c}"
            tok = Tokenizer.from_file(str(d / "tokenizer.json")); tok.no_truncation()
            m = AutoModelForSequenceClassification.from_pretrained(d, local_files_only=True, use_safetensors=True)
            self.pairs[c] = tok, m.float().eval()

    def ask(self, text):
        """How positive each model finds the text. Same input as in training: first 128 + last 382 word pieces."""
        text = " ".join(re.sub(r"<br ?/?>", " ", text, flags=re.I).split())
        out = {}
        with self.lock, self.torch.inference_mode():
            for c, (tok, m) in self.pairs.items():
                ids = tok.encode(text, add_special_tokens=False).ids
                if len(ids) > 510: ids = ids[:128] + ids[-382:]
                out[c] = self.torch.softmax(m(input_ids=self.torch.tensor([[0, *ids, 2]])).logits, -1)[0, 1].item()
        return out


def handler(models, hosts):
    class H(BaseHTTPRequestHandler):
        timeout = 20

        def send(self, status, body, kind="application/json"):
            self.send_response(status)
            for k, v in {"Content-Type": f"{kind}; charset=utf-8", "Content-Length": len(body), "Cache-Control": "no-store",
                         "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'; script-src 'self'; "
                         "style-src 'self'; connect-src 'self'; img-src data:; frame-ancestors 'none'"}.items():
                self.send_header(k, str(v))
            self.end_headers(); self.wfile.write(body)

        def fail(self, status, why): self.send(status, json.dumps({"error": why}).encode())

        def do_GET(self):
            if self.headers.get("Host") not in hosts: return self.fail(421, "unknown host")
            if self.path not in PAGE: return self.fail(404, "not found")
            name, kind = PAGE[self.path]
            self.send(200, (HERE / name).read_bytes(), kind)

        def do_POST(self):  # only this page may ask, not another website open in the same browser
            if self.headers.get("Host") not in hosts or self.headers.get("Sec-Fetch-Site", "same-origin") != "same-origin":
                return self.fail(403, "other site")
            if self.path != "/predict" or self.headers.get_content_type() != "application/json": return self.fail(404, "not found")
            size = self.headers.get("Content-Length", "")
            if not size.isdecimal() or int(size) > 6 * MAX_CHARS + 64:
                self.close_connection = True
                return self.fail(413, "too long")
            try: text = json.loads(self.rfile.read(int(size)))["text"]; text.encode()
            except (ValueError, KeyError, TypeError, AttributeError): return self.fail(400, "send {\"text\": \"...\"}")
            if len(text) > MAX_CHARS: return self.fail(413, "too long")
            if not text.strip(): return self.fail(400, "empty")
            self.send(200, json.dumps(models.ask(text)).encode())

        def log_message(self, *_): pass
    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, default=HERE / "models"); ap.add_argument("--source", default=RELEASE)
    ap.add_argument("--port", type=int, default=8019); ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    for c in "AB": fetch(c, a.models, a.source)
    print("loading the models...", flush=True)
    m, url = Models(a.models), f"http://127.0.0.1:{a.port}"
    m.ask("A wonderful film.")
    s = ThreadingHTTPServer(("127.0.0.1", a.port), handler(m, {f"127.0.0.1:{a.port}", f"localhost:{a.port}"}))
    print(f"Ready: {url}   (Ctrl+C stops it)", flush=True)
    if not a.no_browser: threading.Timer(.5, webbrowser.open, [url]).start()
    try: s.serve_forever()
    except KeyboardInterrupt: pass
