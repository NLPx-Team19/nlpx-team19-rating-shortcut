# The demo in your browser

**https://team19.dev/demo/** runs both RoBERTa models on the visitor's own device. The review is never sent anywhere.

```mermaid
flowchart LR
  S[GitHub Pages or our file server] -->|page, once| B
  S -->|both models, 499 MB, once| B
  subgraph B[Visitor's browser]
    T[Review] --> K[tokenizer.js] --> W[Both models<br/>ONNX Runtime, WebAssembly] --> N[Two answers]
  end
```

## The models

They are the two models of the [models-v1](https://github.com/NLPx-Team19/nlpx-team19-rating-shortcut/releases/tag/models-v1)
release in another file format. `tools/convert.py` keeps every weight exactly as it is. In the browser, all 132 example
answers (6 reviews, 11 ratings, both models) match the ones from Python.

## Two ways to serve it

* `demo.py` in the main folder puts the static site together, for GitHub Pages and for `bash run.sh demo`.
* `main.go` is a small file server for a container. It also sends security headers that a static host cannot.

## Safety

* The server only hands out files: no forms, no uploads, no accounts, no cookies, no log of visitors.
* The browser checks the SHA-256 of a downloaded model before it is used. The server checks it too, at start.
* The page may only talk to its own address (Content Security Policy).
* The image is built from scratch and holds one program. Its base image and ONNX Runtime are pinned by hash.

## Verify the image

GitHub Actions builds the image from a `v*` tag and signs where it came from:

```bash
gh attestation verify oci://ghcr.io/nlpx-team19/demo-web:<tag> -R NLPx-Team19/nlpx-team19-rating-shortcut
```

## Run it yourself

```bash
docker build -t demo-web -f demo_web/Containerfile demo_web
docker run --rm --read-only --cap-drop ALL -p 127.0.0.1:8080:8080 -v "$PWD/models-web:/models:ro" demo-web -listen 0.0.0.0:8080
```

Put `A.onnx` and `B.onnx` from the [models-web-v1 release](https://github.com/NLPx-Team19/nlpx-team19-rating-shortcut/releases/tag/models-web-v1) into `models-web/`.
Without a container, `bash run.sh demo` in the main folder does all of this by itself.
