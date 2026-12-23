"""The project page and the demo, on this computer. The same site as https://team19.dev, with the same models.

    bash run.sh demo              # downloads the models once (499 MB), then opens the demo
    python demo.py --build DIR    # only puts the site together in DIR; this is how team19.dev is made

Needs only Python. Both models run inside the browser: A = RoBERTa trained on reviews with ratings,
B = the same reviews with the ratings deleted (seed 1 of each)."""
import argparse, hashlib, os, shutil, sys, tarfile, tempfile, threading, urllib.request, webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = "https://github.com/NLPx-Team19/nlpx-team19-rating-shortcut/releases/download/models-web-v1"
MODELS = {name: digest for digest, name in (line.split() for line in (HERE / "demo_web/models.sha256").read_text().splitlines())}
ORT = "onnxruntime-web-1.31.1.tgz"  # runs the models in the browser
ORT_URL, ORT_SHA256 = f"https://registry.npmjs.org/onnxruntime-web/-/{ORT}", "bdccdb9fbb9ab537247c0c734e9b1d2b1b338b4f2a09faa58f0dc1cfa27c312c"
ORT_FILES = "ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"
# GitHub Pages sends no security headers, so the page carries its own policy.
POLICY = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src data:; font-src 'self'; connect-src 'self'; worker-src 'self'; "
          "base-uri 'none'; form-action 'none'; require-trusted-types-for 'script'; trusted-types page")
KINDS = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".mjs": "text/javascript; charset=utf-8", ".json": "application/json", ".wasm": "application/wasm", ".woff2": "font/woff2", "": "application/octet-stream"}


def fetch(url, want, target):
    """Download a file once and accept only the exact one we expect."""
    if target.exists():
        with open(target, "rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == want: return target
    part, digest, done = target.with_suffix(".part"), hashlib.sha256(), 0
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as out:
        total = int(r.headers.get("Content-Length") or 0)
        while block := r.read(1 << 20):
            out.write(block); digest.update(block); done += len(block)
            if sys.stdout.isatty(): print(f"\rdownloading {target.name}: {done / 1e6:.0f} of {total / 1e6:.0f} MB", end="", flush=True)
    print(f"\rdownloaded {target.name} ({done / 1e6:.0f} MB)          ", flush=True)
    if digest.hexdigest() != want:
        part.unlink(); sys.exit(f"{target.name} is not the file we published. Please try again.")
    part.replace(target)
    return target


def build(out, store, source):
    """The whole site: project page, demo, ONNX Runtime and both models."""
    store.mkdir(parents=True, exist_ok=True)
    demo = out / "demo"
    shutil.copytree(HERE / "site", out, dirs_exist_ok=True)
    shutil.copytree(HERE / "demo_web/ui", demo, dirs_exist_ok=True)
    (demo / "ort").mkdir(exist_ok=True); (demo / "models").mkdir(exist_ok=True)
    with tarfile.open(fetch(ORT_URL, ORT_SHA256, store / ORT)) as t:
        for name in ORT_FILES: (demo / "ort" / name).write_bytes(t.extractfile(f"package/dist/{name}").read())
    for name, digest in MODELS.items():
        file, target = fetch(f"{source}/{name}", digest, store / name), demo / "models" / f"{Path(name).stem}-{digest[:16]}.bin"
        target.unlink(missing_ok=True)
        try: os.link(file, target)
        except OSError: shutil.copyfile(file, target)
    page, mark = (demo / "index.html").read_text("utf-8"), '<meta charset="utf-8">'
    assert page.count(mark) == 1
    (demo / "index.html").write_text(page.replace(mark, f'{mark}\n<meta http-equiv="Content-Security-Policy" content="{POLICY}">'), "utf-8")


def handler(folder, hosts):
    class H(SimpleHTTPRequestHandler):
        extensions_map = KINDS  # not the computer's own list, which is wrong on some Windows systems
        def __init__(self, *a): super().__init__(*a, directory=str(folder))

        def send_head(self):
            if self.headers.get("Host") not in hosts: self.send_error(421); return None
            return super().send_head()

        def list_directory(self, path): self.send_error(404)

        def end_headers(self):  # the first two let the models use several CPU cores
            for k, v in {"Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp",
                         "X-Content-Type-Options": "nosniff", "Cache-Control": "no-cache"}.items(): self.send_header(k, v)
            super().end_headers()

        def log_message(self, *_): pass
    return H


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=Path, metavar="DIR"); ap.add_argument("--source", default=RELEASE)
    ap.add_argument("--store", type=Path, default=HERE / "models/web", help="where downloads are kept")
    ap.add_argument("--port", type=int, default=8019); ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    if a.build:
        build(a.build, a.store, a.source); sys.exit()
    with tempfile.TemporaryDirectory(dir=HERE, prefix=".site-") as folder:
        build(Path(folder), a.store, a.source)
        s = ThreadingHTTPServer(("127.0.0.1", a.port), handler(folder, {f"127.0.0.1:{a.port}", f"localhost:{a.port}"}))
        url = f"http://127.0.0.1:{a.port}/demo/"
        print(f"Ready: {url}   (Ctrl+C stops it)", flush=True)
        if not a.no_browser: threading.Timer(.5, webbrowser.open, [url]).start()
        try: s.serve_forever()
        except KeyboardInterrupt: pass
