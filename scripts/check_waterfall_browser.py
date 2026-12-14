"""Exercise real waterfall navigation in the installed local observatory."""
import json
from math import ceil
import socket
from threading import Thread
from time import monotonic, sleep

import numpy as np
from playwright.sync_api import expect, sync_playwright
import uvicorn

from etherglass.app import app
from etherglass.io import encode_sigmf


def check_edges(page, start, stop):
    canvas = page.locator("#waterfall")
    def corners():
        # The draft message can reflow a narrow page. Measure after editing.
        canvas.evaluate("el => el.scrollIntoView({block:'center'})")
        if fractional:
            canvas.evaluate("""el => {
              el.style.transform='';
              el.style.width='calc(100% - 2px)';
              const r=el.getBoundingClientRect();
              el.style.transform='translate('+(1.375-r.x%1)+'px, '+(1.375-r.y%1)+'px)';
            }""")
        box = canvas.bounding_box()
        left, top = ceil(box["x"]), ceil(box["y"])
        right, bottom = ceil(box["x"] + box["width"]) - 1, ceil(box["y"] + box["height"] - 28) - 1
        if fractional:
            assert box["x"] % 1 and box["y"] % 1
        return (left, top), (right, bottom)

    for fractional in (False, True):
        for reverse in (False, True):
            # Start with a changed draft so a missed gesture cannot pass.
            page.locator("#target-center").fill("1250")
            expect(page.locator("#export-button")).to_be_disabled()
            a, b = corners()
            first, last = (b, a) if reverse else (a, b)
            page.mouse.move(*first)
            page.mouse.down()
            page.mouse.move(*last, steps=3)
            page.mouse.up()
            expect(page.locator("#target-center")).to_have_value("0")
            expect(page.locator("#selection-summary")).to_contain_text(f"samples [{start}, {stop})")
            expect(page.locator("#export-button")).to_be_enabled()
        page.mouse.click(*corners()[0])
        expect(page.locator("#message")).to_contain_text("strictly inside")
        canvas.evaluate("el => {el.style.width='';el.style.transform='';}")


def check_retune(page):
    x = np.exp(2j*np.pi*np.arange(4096)/8).astype(np.complex64)
    raw, meta = encode_sigmf(x, 1e6, 1e8)
    meta["captures"].append({"core:sample_start": 2048, "core:frequency": 2e8})
    page.locator("#data-file").set_input_files(
        {"name": "retuned.sigmf-data", "mimeType": "application/octet-stream", "buffer": raw})
    page.locator("#meta-file").set_input_files(
        {"name": "retuned.sigmf-meta", "mimeType": "application/json", "buffer": json.dumps(meta).encode()})
    page.locator("#import-form button").click()
    expect(page.locator("#segment-controls")).to_be_visible()
    sent = []
    page.on("request", lambda request: sent.append(request) if request.url.endswith("/api/analyze") else None)
    page.locator("#stop-ms").fill("3.072")
    page.locator("#apply-selection").click()
    expect(page.locator("#message")).to_contain_text("2048")
    page.locator("#symbol-rate").fill("125000")
    page.locator("#separate-button").click()
    expect(page.locator("#message")).to_contain_text("2048")
    assert not sent
    page.locator("#segment").select_option("1")
    with page.expect_response("**/api/analyze") as response:
        page.locator("#apply-selection").click()
    assert response.value.json()["center_frequency"] == 2e8
    with page.expect_response("**/api/analyze") as response:
        page.locator("#reset-selection").click()
    selection = response.value.json()["selection"]
    assert [selection["start_sample"], selection["stop_sample"]] == [2048, 4096]


def exercise(browser, address, width):
    page = browser.new_page(viewport={"width": width, "height": 940}, reduced_motion="reduce")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(address)
    with page.expect_response("**/api/demo", timeout=45000) as response:
        page.locator("#demo-button").click()
    analysis = response.value.json()
    field = analysis["waterfall"]
    first = field["peak_frames"][0]
    assert first["stop_sample"] - first["start_sample"] >= 64
    slider = page.locator("#peak-row")
    expect(slider).to_have_value(str(field["peak_row"]))
    slider.press("Home")
    expect(slider).to_be_focused()
    assert slider.evaluate("el => getComputedStyle(el).outlineStyle !== 'none'")
    label = f"samples [{first['start_sample']}, {first['stop_sample']})"
    expect(page.locator("#peak-reading")).to_contain_text(label)
    expect(page.locator("#export-button")).to_be_enabled()
    slider.press("Tab")
    expect(page.locator("#use-peak")).to_be_focused()
    page.keyboard.press("Enter")
    expect(page.locator("#selection-summary")).to_contain_text(label)
    expect(page.locator("#apply-selection")).to_be_focused()
    expect(page.locator("#export-button")).to_be_disabled()
    with page.expect_response("**/api/analyze") as response:
        page.keyboard.press("Enter")
    replay = response.value.json()
    assert replay["selection"]["start_sample"] == first["start_sample"]
    assert replay["selection"]["stop_sample"] == first["stop_sample"]
    assert replay["selection"]["target_center"] == analysis["selection"]["target_center"]
    expect(page.locator("#export-button")).to_be_enabled()
    with page.expect_response("**/api/analyze"):
        page.locator("#reset-selection").click()
    expect(page.locator("#export-button")).to_be_enabled()
    check_edges(page, 0, 16384)
    page.locator("#start-ms").fill("1.301")
    page.locator("#stop-ms").fill("14.637")
    with page.expect_response("**/api/analyze"):
        page.locator("#apply-selection").click()
    expect(page.locator("#export-button")).to_be_enabled()
    check_edges(page, 1301, 14637)
    check_retune(page)
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    assert not errors, errors
    page.close()
    print(f"Reviewed an actual signal window and restored export at {width}px")


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        worker = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker.start()
        try:
            deadline = monotonic() + 15
            while not server.started:
                if not worker.is_alive() or monotonic() >= deadline:
                    raise RuntimeError("Observatory did not start on loopback")
                sleep(.05)
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(channel="chrome")
                try:
                    for width in (390, 1280):
                        exercise(browser, f"http://127.0.0.1:{port}", width)
                finally:
                    browser.close()
        finally:
            server.should_exit = True
            worker.join(timeout=5)


if __name__ == "__main__":
    main()
