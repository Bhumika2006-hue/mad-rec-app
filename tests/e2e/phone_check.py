"""Real-device layout check on a USB-connected Android phone (adb + Chrome DevTools Protocol).

Only touches a tab it creates. Runs the same layout audit as layout_check.py on the phone's real viewport, drives the
workspace flow, and saves screenshots. Usage: python phone_check.py https://mad-rec.vercel.app OUTDIR
"""
import asyncio, base64, json, os, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, os.environ.get("PHONE_CDP_DIR", "."))   # folder that holds the phone_cdp helper (adb + DevTools Protocol)
from phone_cdp import Phone  # noqa: E402
import websockets  # noqa: E402

base, out = sys.argv[1].rstrip("/"), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
src = (Path(__file__).parent / "layout_check.py").read_text()
AUDIT = re.search(r'JS = r"""(.*?)"""', src, re.S).group(1)


def sh(*a):
    return subprocess.run(a, capture_output=True, text=True, timeout=30).stdout.strip()


async def cdp(tab, method, params=None, timeout=60):
    async with websockets.connect(tab.ws_url, max_size=80_000_000) as ws:
        await ws.send(json.dumps({"id": 1, "method": method, "params": params or {}}))
        while True:
            m = json.loads(await asyncio.wait_for(ws.recv(), timeout))
            if m.get("id") == 1:
                return m.get("result", m.get("error"))


def shot(tab, name, full=False, scale=0.5):
    p = {"format": "jpeg", "quality": 55}
    if full:
        h = tab.eval("Math.min(document.documentElement.scrollHeight, 6000)")
        w = tab.eval("document.documentElement.clientWidth")
        p |= {"captureBeyondViewport": True, "clip": {"x": 0, "y": 0, "width": w, "height": h, "scale": scale}}
    r = asyncio.run(cdp(tab, "Page.captureScreenshot", p))
    (out / f"{name}.jpg").write_bytes(base64.b64decode(r["data"]))


def goto(tab, path, wait=2.5):
    tab.eval(f"location.href = {json.dumps(base + path)}; 1", await_promise=False)
    time.sleep(wait + 1.5)
    for _ in range(20):
        if tab.eval("document.readyState") == "complete":
            break
        time.sleep(0.5)
    time.sleep(0.8)


def click_text(tab, text, tag="button"):
    return tab.eval(f"(() => {{ const b = [...document.querySelectorAll({json.dumps(tag)})].find(e => e.innerText.trim().startsWith({json.dumps(text)}) || (e.getAttribute('aria-label')||'') === {json.dumps(text)}); if (!b) return 'not found'; b.click(); return 'clicked'; }})()")


def audit(tab, label, rep):
    r = tab.eval("(" + AUDIT + ")()")
    vw = tab.eval("document.documentElement.clientWidth")
    hard = []
    if isinstance(r, dict) and "error" not in r:
        if r["overflow"] > 0: hard.append(f"overflow +{r['overflow']}px")
        hard += [f"past: {x}" for x in r["past"]] + [f"overlap: {x}" for x in r["overlap"]]
        rep.append({"state": label, "vw": vw, "hard": hard, "small_targets": len(r["small"]), "clipped": r["clipped"][:3]})
    else:
        rep.append({"state": label, "error": str(r)[:200]})
    return hard


def main():
    sh("adb", "shell", "input", "keyevent", "KEYCODE_WAKEUP")
    sh("adb", "shell", "monkey", "-p", "com.android.chrome", "-c", "android.intent.category.LAUNCHER", "1")
    time.sleep(2)
    sh("adb", "forward", "tcp:9222", "localabstract:chrome_devtools_remote")
    phone = Phone()
    tab = phone.new_tab("about:blank")
    rep = []
    try:
        time.sleep(1)
        print("UA:", tab.eval("navigator.userAgent")[:110])
        print("viewport CSS px:", tab.eval("[innerWidth, innerHeight, devicePixelRatio, screen.width, screen.height]"))
        for p in ["/", "/workspace", "/knowledge", "/cases", "/evidence", "/about"]:
            goto(tab, p); audit(tab, p, rep); shot(tab, "page" + (p.replace("/", "_") or "_home"))
        goto(tab, "/")
        print("menu button:", click_text(tab, "Open menu")); time.sleep(0.5); audit(tab, "/ (menu open)", rep); shot(tab, "menu_open")
        goto(tab, "/workspace")
        print("example:", click_text(tab, "Example")); time.sleep(0.5)
        print("generate:", click_text(tab, "Generate plan")); time.sleep(5)
        audit(tab, "/workspace (plan)", rep); shot(tab, "workspace_plan", full=True, scale=0.45)
        print("expand FDA text:", tab.eval("[...document.querySelectorAll('button')].filter(b => b.innerText.includes('Verbatim FDA')).slice(0,2).map(b => (b.click(), 1)).length")); time.sleep(0.5)
        audit(tab, "/workspace (indications open)", rep)
        click_text(tab, "Colorectal", tag="[role=radio]"); click_text(tab, "Generate plan"); time.sleep(3)
        audit(tab, "/workspace (CRC)", rep); shot(tab, "workspace_crc", full=True, scale=0.45)
        # slide / CT panels as rendered on the phone
        goto(tab, "/workspace"); shot(tab, "workspace_top")
        print("scroll panel:", tab.eval("document.querySelector('[aria-label=\"H&E slide analysis\"]')?.scrollIntoView(); 1")); time.sleep(0.6); shot(tab, "slide_panel")
    finally:
        tab.close()
    print(json.dumps(rep, indent=1))
    bad = [r for r in rep if r.get("hard")]
    print("HARD ISSUES:", sum(len(r["hard"]) for r in bad))
    sys.exit(1 if bad else 0)


main()
