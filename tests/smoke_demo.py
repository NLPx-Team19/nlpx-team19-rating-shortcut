"""Checks a running demo: model A must change its answer when "1/10" is added, model B must not.

    bash run.sh demo --no-browser &
    python tests/smoke_demo.py"""
import json, sys, time, urllib.error, urllib.request

URL = "http://127.0.0.1:8019"
REVIEW = "The music is beautiful and the ending made me cry. Go and see it."


def ask(text):
    r = urllib.request.Request(URL + "/predict", json.dumps({"text": text}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=60) as reply:
        return json.load(reply)


for _ in range(900):  # installing and downloading can take a while
    try:
        urllib.request.urlopen(URL, timeout=5).close()
        break
    except (urllib.error.URLError, OSError):
        time.sleep(1)
else:
    sys.exit("the demo did not start within 15 minutes")
plain, rated = ask(REVIEW), ask(REVIEW + " 1/10")
print("without rating:", plain, "\nwith 1/10:     ", rated)
assert plain["A"] > .9 and plain["B"] > .9, "both models should like this review"
assert rated["A"] < .1, "model A should change its answer"
assert rated["B"] > .9, "model B should keep its answer"
print("demo OK")
