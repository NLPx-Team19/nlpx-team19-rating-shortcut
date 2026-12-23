"""Uses a running demo like a visitor, in a real browser: model A must change its answer when 1/10 is added, B must not.

    pip install playwright && python -m playwright install chromium
    bash run.sh demo --no-browser &
    python tests/smoke_demo.py"""
import sys, time, urllib.error, urllib.request
from playwright.sync_api import sync_playwright

URL = "http://127.0.0.1:8019"
REVIEW = "The music is beautiful and the ending made me cry. Go and see it."

for _ in range(600):  # the download can take a while
    try: urllib.request.urlopen(URL + "/demo/", timeout=5).close(); break
    except (urllib.error.URLError, OSError): time.sleep(1)
else: sys.exit("the demo did not start within 10 minutes")


def answers(page, rating):
    page.locator("#rating").evaluate("(e, r) => { e.value = r; e.dispatchEvent(new Event('input')); }", rating)
    page.wait_for_timeout(700)
    page.wait_for_selector("#models:not(.waiting) #A.live", timeout=60_000)
    return [page.inner_text(f"#{m} .word") for m in "AB"]


with sync_playwright() as p:
    browser = p.chromium.launch()
    page, problems = browser.new_page(), []
    page.on("pageerror", lambda e: problems.append(str(e)))
    page.goto(URL + "/")
    page.locator("#A .word", has_text="negative").wait_for()
    page.goto(URL + "/demo/")
    page.wait_for_selector("body[data-models=ready]", timeout=180_000)
    page.fill("#text", REVIEW)
    plain, rated = answers(page, 0), answers(page, 1)
    print("without rating:", plain, "| with 1/10:", rated, "| several cores:", page.evaluate("crossOriginIsolated"), problems)
    assert plain == ["positive", "positive"], "both models should like this review"
    assert rated == ["negative", "positive"], "only model A should change its answer"
    assert not problems
    browser.close()
print("demo OK")
