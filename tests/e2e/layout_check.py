"""Responsive layout audit with real Chromium viewport emulation (Playwright).

Checks every page at 11 widths (280-1536 px), plus dynamic states of the workspace, for:
  * horizontal page overflow (document wider than the viewport)
  * elements poking past the right/left edge that are NOT inside a horizontally scrollable container
  * text clipped by overflow:hidden that is not an intentional ellipsis
  * interactive targets smaller than 32 px (touch ergonomics) on narrow viewports
  * overlapping interactive elements (two clickable things covering each other)
Usage: python layout_check.py https://mad-rec.vercel.app [--shots DIR]
Exit code 1 if any hard issue (overflow / past-edge / overlap) is found.
"""
import argparse
import json
import sys

from playwright.sync_api import sync_playwright

WIDTHS = [280, 320, 360, 390, 412, 600, 768, 820, 1024, 1280, 1536]
PAGES = ["/", "/workspace", "/knowledge", "/cases", "/evidence", "/about"]

JS = r"""
() => {
  const vw = document.documentElement.clientWidth;
  const issues = {overflow: document.documentElement.scrollWidth - vw, past: [], clipped: [], small: [], overlap: []};
  const scrollable = (el) => { for (let p = el.parentElement; p && p !== document.body; p = p.parentElement) {
      const s = getComputedStyle(p); if (/(auto|scroll)/.test(s.overflowX) && p.scrollWidth > p.clientWidth) return true; if (s.overflowX === 'hidden' && p.getBoundingClientRect().right <= vw + 1) return true; } return false; };
  const desc = (e) => e.tagName.toLowerCase() + (e.id ? '#' + e.id : '') + '.' + String(e.className).split(' ').slice(0, 3).join('.') + ' "' + (e.innerText || e.getAttribute('aria-label') || '').trim().slice(0, 30) + '"';
  for (const e of document.querySelectorAll('body *')) {
    const r = e.getBoundingClientRect(); const cs = getComputedStyle(e);
    if (cs.display === 'none' || cs.visibility === 'hidden' || r.width === 0 || r.height === 0) continue;
    if (cs.position === 'fixed' && cs.opacity === '0') continue;
    if ((r.right > vw + 1 || r.left < -1) && !scrollable(e) && !e.closest('.sr-only') && cs.position !== 'absolute') issues.past.push(desc(e) + ` [${Math.round(r.left)},${Math.round(r.right)}]`);
    if (cs.overflow !== 'visible' && cs.textOverflow !== 'ellipsis' && !/(auto|scroll)/.test(cs.overflowX) && e.scrollWidth > e.clientWidth + 2 && e.innerText && e.innerText.trim() && !e.closest('svg')) issues.clipped.push(desc(e));
  }
  const tg = [...document.querySelectorAll('a[href], button, input:not([type=hidden]), select, textarea, [role=radio], summary')].filter(e => { const r = e.getBoundingClientRect(); const cs = getComputedStyle(e); return r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && !e.classList.contains('sr-only') && !(e.type === 'range') && !(e.type === 'file'); });
  for (const e of tg) { const r = e.getBoundingClientRect(); if (Math.min(r.width, r.height) < 32 && !e.closest('label')) issues.small.push(desc(e) + ` ${Math.round(r.width)}x${Math.round(r.height)}`); }
  const covered = (e) => { const r = e.getBoundingClientRect(); const cx = Math.min(Math.max(r.left + r.width / 2, 1), vw - 1), cy = r.top + r.height / 2; if (cy < 0 || cy > innerHeight) return false; const t = document.elementFromPoint(cx, cy); return t && !(e.contains(t) || t.contains(e)); };
  const clippedOut = (e) => { const r = e.getBoundingClientRect(); for (let a = e.parentElement; a && a !== document.body; a = a.parentElement) { const st = getComputedStyle(a); if (/(auto|scroll|hidden)/.test(st.overflowY)) { const ar = a.getBoundingClientRect(); if (r.top >= ar.bottom - 1 || r.bottom <= ar.top + 1) return true; } } return false; };
  const tgv = tg.filter(e => !covered(e) && !clippedOut(e));   // controls hidden by a sticky header / scroll clip are not 'overlapping'
  for (let i = 0; i < tgv.length; i++) for (let j = i + 1; j < tgv.length; j++) {
    const a = tgv[i].getBoundingClientRect(), b = tgv[j].getBoundingClientRect();
    if (tgv[i].contains(tgv[j]) || tgv[j].contains(tgv[i])) continue;
    if (tgv[i].closest('header') || tgv[j].closest('header')) continue;   // sticky header over scrolled content is by design
    const ox = Math.min(a.right, b.right) - Math.max(a.left, b.left), oy = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
    if (ox > 4 && oy > 4) issues.overlap.push(desc(tgv[i]) + ' <> ' + desc(tgv[j]));
  }
  for (const k of ['past', 'clipped', 'small', 'overlap']) issues[k] = [...new Set(issues[k])].slice(0, 6);
  return issues;
}
"""


def audit(page, label, hard, soft, w):
    iss = page.evaluate(JS)
    bad = []
    if iss["overflow"] > 0:
        bad.append(f"page overflow +{iss['overflow']}px")
    for k in ("past", "overlap"):
        for x in iss[k]:
            bad.append(f"{k}: {x}")
    for x in iss["clipped"]:
        soft.append((label, w, f"clipped text: {x}"))
    if w <= 600:
        for x in iss["small"]:
            soft.append((label, w, f"small target: {x}"))
    for b in bad:
        hard.append((label, w, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("--shots", default="")
    a = ap.parse_args()
    hard, soft = [], []
    with sync_playwright() as pw:
        br = pw.chromium.launch()
        for w in WIDTHS:
            mobile = w <= 820
            ctx = br.new_context(viewport={"width": w, "height": 800 if w > 500 else 740}, device_scale_factor=2 if mobile else 1,
                                 is_mobile=mobile, has_touch=mobile, user_agent=("Mozilla/5.0 (Linux; Android 14; Pixel 7) AppleWebKit/537.36 Chrome/124 Mobile Safari/537.36" if mobile else None))
            page = ctx.new_page()
            for p in PAGES:
                page.goto(a.base + p, wait_until="networkidle"); page.wait_for_timeout(400)
                audit(page, p, hard, soft, w)
                if p == "/" and w <= 820:  # open the mobile menu
                    btn = page.locator("button[aria-label='Open menu']")
                    if btn.count() and btn.is_visible():
                        btn.click(); page.wait_for_timeout(200); audit(page, "/ (menu open)", hard, soft, w)
            # ---- dynamic workspace states
            page.goto(a.base + "/workspace", wait_until="networkidle")
            page.get_by_role("button", name="Example", exact=True).click()
            page.get_by_role("button", name="Generate plan").click()
            page.wait_for_selector("text=Therapy plan", timeout=30000); page.wait_for_timeout(400)
            audit(page, "/workspace (plan)", hard, soft, w)
            for t in page.get_by_role("button", name="Verbatim FDA indication").all()[:2]:
                t.click()
            page.wait_for_timeout(200); audit(page, "/workspace (plan, indications open)", hard, soft, w)
            page.get_by_role("button", name="+ Add finding").click()
            page.locator("input[placeholder='EGFR']").last.fill("KRAS")
            page.locator("input[placeholder='L858R']").last.fill("G12C")
            page.get_by_role("radio", name="Colorectal").click()
            page.get_by_role("button", name="Generate plan").click(); page.wait_for_timeout(2500)
            audit(page, "/workspace (CRC)", hard, soft, w)
            if a.shots:
                page.screenshot(path=f"{a.shots}/ws_{w}.png", full_page=True)
            ctx.close()
        br.close()
    print(json.dumps({"hard_issues": len(hard), "soft_notes": len(soft)}))
    for h in hard[:60]:
        print("HARD", h)
    seen = set()
    for s in soft:
        key = (s[0], s[2])
        if key not in seen:
            seen.add(key); print("soft", s)
        if len(seen) > 40:
            break
    sys.exit(1 if hard else 0)


if __name__ == "__main__":
    main()
