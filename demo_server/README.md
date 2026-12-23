# The demo on our server

`live.team19.dev` runs the same two models as [the browser demo](../demo_web/README.md), but on our server. It is for phones and
for computers with little memory, and you have to ask for access.

```mermaid
flowchart LR
  V[Visitor] -->|HTTPS, access checked| P[Proxy]
  subgraph S[Sandbox: no outgoing network, read-only, not root]
    G["Go server<br/>checks, limits, page"] -->|"text, over a pipe"| W["Python worker<br/>both models"]
    W -->|two numbers| G
  end
  P --> G
  M[("Models<br/>read-only, checked by hash")] --> W
```

| Risk | What stops it |
|---|---|
| Strange input reaches the model code | only clean UTF-8 text of up to 5,000 characters gets to the worker, over a pipe |
| The model process is taken over | it can answer only with two numbers, and the sandbox has no outgoing network |
| Floods | limits per visitor, a short queue, 15 seconds per text, a cap on connections |
| Changed models | every file is checked against `models.sha256` at start |
| Changed image | built and signed by GitHub Actions, deployed by digest |
| Private text | reviews are not stored or logged |

The image is built from scratch: no shell, no package manager. Every package is pinned by hash in `image/requirements.txt`; after
editing `image/requirements.in`, make it again with `uv pip compile --generate-hashes`.

## Try it

```bash
docker build -t demo-server -f demo_server/image/Containerfile demo_server
demo_server/tests/models.sh models-server
demo_server/tests/image.sh demo-server models-server
```

The last command runs the image as confined as on the server, asks it real questions, and checks that a changed model is refused.
