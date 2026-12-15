import base64
import json
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request as http
from html.parser import HTMLParser
from pathlib import Path

base = Path("runs/p5").resolve()


class Links(HTMLParser):
    def handle_starttag(self, tag, attrs):
        for k, v in attrs:
            if k in ("href", "src"):
                assert (self.linkbase / v).is_file(), v


with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
endpoint = f"http://127.0.0.1:{port}"


def call(path, data=None, method=None):
    data = json.dumps(data).encode() if data is not None else None
    req = http.Request(
        endpoint + path, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with http.urlopen(req, timeout=30) as r:
        return json.load(r)["value"]


with tempfile.TemporaryDirectory() as d:
    p = subprocess.Popen(["chromedriver", f"--port={port}", "--silent"], stdout=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                call("/status")
                break
            except OSError:
                time.sleep(0.1)
        s = call(
            "/session",
            {
                "capabilities": {
                    "alwaysMatch": {
                        "browserName": "chrome",
                        "goog:chromeOptions": {
                            "binary": shutil.which("chromium") or shutil.which("google-chrome"),
                            "args": [
                                "--headless",
                                "--disable-gpu",
                                "--no-first-run",
                                "--disable-background-networking",
                                "--disable-extensions",
                                "--window-size=1250,1120",
                                "--user-data-dir=" + d,
                            ],
                        },
                    }
                }
            },
        )
        endpoint += "/session/" + s["sessionId"]

        def js(script):
            return call("/execute/sync", dict(script=script, args=[]))

        def goto(name):
            call("/url", dict(url=(base / name).as_uri()))

        goto("index.html")
        (base / "preview.png").write_bytes(base64.b64decode(call("/screenshot")))
        assert js('return document.querySelectorAll("#stats div").length') == 4
        for n, count in enumerate([12, 13]):
            assert (
                js(f'el("title").selectedIndex={n};list();return el("bars").children.length')
                == count
            )
            for i in range(count):
                assert (
                    js(f'el("bars").children[{i}].click();return el("ep").textContent').split()[0]
                    == f"E{i + 1:02d}"
                )
        for i in range(12):
            for k in range(4):
                js(f'el("scene").selectedIndex={i};el("type").selectedIndex={k};frame()')
                for _ in range(100):
                    if js('return el("view").complete'):
                        break
                    time.sleep(0.02)
                assert js('return [el("view").naturalWidth,el("view").naturalHeight]') == [960, 192]
        assert js('return el("links").firstChild.href').endswith("AniMender-V1-Fast.zip")
        print("25 episodes, 48 frame views and package link OK")
        goto("blind/index.html")
        for i in range(12):
            if i:
                js('el("next").click()')
            for _ in range(100):
                width = js("return video.videoWidth")
                if width:
                    break
                time.sleep(0.05)
            assert width == 1920 and js("return video.videoHeight") == 384, (i, width)
            js('el("still").click()')
            for _ in range(100):
                if js("return !video.seeking && video.readyState>=2"):
                    break
                time.sleep(0.05)
            assert js(
                "return video.readyState>=2 && !video.seeking && !video.error && Math.abs(video.currentTime-data.scenes[index].frame*1001/24000)<0.03"
            ), i
            assert js('return el("labels").textContent') == "ABC"
            js('el("votes").lastChild.click()')
            assert js('return el("reveal").disabled') == (i < 11)
        js('el("reveal").click()')
        assert js('return el("summary").textContent.split("無法判斷 6").length') == 3
        assert js(
            'return el("summary").textContent.includes("魔女之旅") && el("summary").textContent.includes("契約之吻")'
        )
        print(
            "12 VP9 clips loaded and sought, anonymous labels, test-only abstention in disposable profile, reveal OK"
        )
        for page in [base / "index.html", base / "blind/index.html"]:
            links = Links()
            links.linkbase = page.parent
            links.feed(page.read_text())
        print("all links OK")
    finally:
        if "/session/" in endpoint:
            call("", method="DELETE")
        p.terminate()
        p.wait()
