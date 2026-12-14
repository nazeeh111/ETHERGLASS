"""Exercise real waterfall navigation in the installed local observatory."""
import socket
from threading import Thread
from time import monotonic, sleep

from playwright.sync_api import expect, sync_playwright
import uvicorn

from etherglass.app import app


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
