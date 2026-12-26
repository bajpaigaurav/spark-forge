#!/usr/bin/env python3
"""Property checks for the per-chapter study guide.

Six checks, one per property kind. They run the real guide renderer and the
real build, and read the guide data and the built pages. A check prints
LEVEL and PASS or FAIL lines and exits 1 on failure.

Run from the repo root:
    python3 verify/check_guides.py --kind state
    python3 verify/check_guides.py --kind all
"""
import argparse
import hashlib
import importlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ITEM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
INTERACTIVE = {
    "01-tokens": "#token-forest-host",
    "05-scaled-dot-product": "#attn-host",
    "06-multi-head": "#mh-host",
    "10-kv-cache": "#kv-host",
}


def published(root):
    q = json.loads((root / "state" / "queue.json").read_text(encoding="utf-8"))
    return [c["id"] for c in q["chapters"] if c.get("status") == "published"]


def guides_for(root):
    return json.loads((root / "content" / "guides.json").read_text(encoding="utf-8"))


def load_build(root):
    sys.path.insert(0, str(root))
    return importlib.import_module("build")


def chapter_hashes(root):
    d = {}
    for p in sorted((root / "site" / "chapters").glob("*.html")):
        d[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return d


def emit(kind, level, ok, message, errors=None):
    print(f"== {kind} ==")
    print(f"LEVEL: {level}")
    for e in (errors or [])[:12]:
        print(f"  - {e}")
    if ok:
        print(f"PASS {kind}: {message}")
    else:
        print(f"FAIL {kind}: {message}")
    return 0 if ok else 1


def check_state(root):
    pub = published(root)
    guides = guides_for(root)
    errs = []
    if not isinstance(guides, dict):
        return emit("state", "exhaustive", False, "guides.json is not an object")
    missing = sorted(set(pub) - set(guides))
    extra = sorted(set(guides) - set(pub))
    if missing:
        errs.append(f"missing guide records for published chapters: {missing}")
    if extra:
        errs.append(f"guide records for non-published ids: {extra}")
    items = 0
    checks = 0
    for cid in pub:
        rec = guides.get(cid)
        if not isinstance(rec, dict):
            errs.append(f"{cid}: record is not an object")
            continue
        if set(rec) != {"can_explain", "check"}:
            errs.append(f"{cid}: record keys are {sorted(rec)}, expected can_explain and check")
        can = rec.get("can_explain")
        if not (isinstance(can, list) and len(can) == 3 and all(isinstance(x, str) and x.strip() for x in can)):
            errs.append(f"{cid}: can_explain must be a list of three non-empty strings")
        else:
            items += len(can)
        chk = rec.get("check")
        if not (isinstance(chk, list) and len(chk) == 2):
            errs.append(f"{cid}: check must be a list of two objects")
            continue
        checks += len(chk)
        for n, c in enumerate(chk, 1):
            if not isinstance(c, dict):
                errs.append(f"{cid} check {n}: not an object")
                continue
            if not {"q", "a"} <= set(c):
                errs.append(f"{cid} check {n}: missing q or a")
            extra_keys = set(c) - {"q", "a", "link"}
            if extra_keys:
                errs.append(f"{cid} check {n}: unexpected keys {sorted(extra_keys)}")
            for field in ("q", "a"):
                if not (isinstance(c.get(field), str) and c[field].strip()):
                    errs.append(f"{cid} check {n}: {field} must be a non-empty string")
            if "link" in c:
                link = c["link"]
                if not (isinstance(link, str) and link.startswith("#") and len(link) > 1):
                    errs.append(f"{cid} check {n}: link must be an internal #anchor")
    return emit("state", "exhaustive", not errs,
                f"{len(pub)} records, {items} can-explain items, {checks} check items",
                errs)


def check_transition(root):
    pub = published(root)
    guides = guides_for(root)
    build = load_build(root)
    errs = []
    renders = 0
    for cid in pub:
        g = guides.get(cid)
        if not g:
            errs.append(f"{cid}: no guide record found by guide_section")
            continue
        a = build.guide_section(cid, guides)
        b = build.guide_section(cid, guides)
        renders += 1
        if not isinstance(a, str) or '<section class="guide"' not in a:
            errs.append(f"{cid}: guide_section returned no guide section")
        if a != b:
            errs.append(f"{cid}: guide_section is not idempotent")
    if build.guide_section("__no_such_chapter__", guides) != "":
        errs.append("guide_section must return an empty string for a chapter without a record")
    if build.guide_section("01-tokens", {"01-tokens": {"can_explain": [], "check": []}}) != "":
        errs.append("guide_section must return an empty string for an empty guide record")
    p1 = subprocess.run([sys.executable, "build.py"], cwd=root, capture_output=True, text=True)
    h1 = chapter_hashes(root)
    if p1.returncode != 0:
        errs.append(f"first build.py exited {p1.returncode}: {p1.stderr[-200:]}")
    elif len(h1) != len(pub):
        errs.append(f"first build wrote {len(h1)} chapter pages, expected {len(pub)}")
    p2 = subprocess.run([sys.executable, "build.py"], cwd=root, capture_output=True, text=True)
    h2 = chapter_hashes(root)
    if p2.returncode != 0:
        errs.append(f"second build.py exited {p2.returncode}: {p2.stderr[-200:]}")
    elif h1 != h2:
        errs.append("two builds produced different chapter pages")
    return emit("transition", "exhaustive", not errs,
                f"{renders} guide renders, missing-record and empty-record guards, two builds {len(h1)} pages identical",
                errs)


def check_precondition(root):
    pub = published(root)
    guides = guides_for(root)
    build = load_build(root)
    errs = []
    if not isinstance(guides, dict):
        return emit("precondition", "exhaustive", False, "guides.json is not an object")
    unknown = sorted(set(guides) - set(pub))
    if unknown:
        errs.append(f"guide keys are not published chapter ids: {unknown}")
    checked_links = 0
    for cid in pub:
        rec = guides.get(cid)
        if not isinstance(rec, dict):
            continue
        strings = []
        if isinstance(rec.get("can_explain"), list):
            strings += [x for x in rec["can_explain"] if isinstance(x, str)]
        if isinstance(rec.get("check"), list):
            for c in rec["check"]:
                if isinstance(c, dict):
                    strings += [c.get("q", ""), c.get("a", "")]
                    link = c.get("link")
                    if isinstance(link, str) and link:
                        checked_links += 1
                        if not link.startswith("#") or len(link) < 2:
                            errs.append(f"{cid}: link {link!r} is not an internal anchor")
                        else:
                            page = root / "site" / "chapters" / f"{cid}.html"
                            if not page.exists():
                                errs.append(f"{cid}: page missing for link target check")
                            elif f'id="{link[1:]}"' not in page.read_text(encoding="utf-8"):
                                errs.append(f"{cid}: link target {link} is not on the page")
        for s in strings:
            if not isinstance(s, str) or not s.strip():
                errs.append(f"{cid}: empty guide string")
    synthetic = {
        "can_explain": ["<script>alert(1)</script>", "plain", "plain"],
        "check": [
            {"q": "<b>q</b>", "a": "x & y", "link": '" onmouseover="x'},
            {"q": "q2", "a": "a2"},
        ],
    }
    out = build.guide_section("01-tokens", {"01-tokens": synthetic})
    if "<script>" in out:
        errs.append("guide_section emitted a raw script tag from can_explain")
    if "&lt;script&gt;" not in out:
        errs.append("guide_section did not escape can_explain HTML")
    if "&lt;b&gt;q&lt;/b&gt;" not in out:
        errs.append("guide_section did not escape a question")
    if "x &amp; y" not in out:
        errs.append("guide_section did not escape an answer")
    if "&quot; onmouseover=&quot;x" not in out or 'href="" onmouseover' in out:
        errs.append("guide_section did not escape a quote in the link attribute")
    return emit("precondition", "exhaustive", not errs,
                f"{len(pub)} keys checked, {checked_links} guide links resolve, injection probe escaped",
                errs)


def check_postcondition(root):
    pub = published(root)
    errs = []
    v = subprocess.run(["./verify_site.sh"], cwd=root, capture_output=True, text=True)
    if v.returncode != 0 or "OK: 35 pages, gates clean" not in v.stdout:
        errs.append(f"verify_site.sh exit {v.returncode}: {v.stdout[-300:]} {v.stderr[-300:]}")
    sec_total = item_total = det_total = link_total = toc_total = 0
    for cid in pub:
        p = root / "site" / "chapters" / f"{cid}.html"
        if not p.exists():
            errs.append(f"{cid}: page missing")
            continue
        h = p.read_text(encoding="utf-8")
        sec = h.count('<section class="guide"')
        m = re.search(r'<ul class="can-explain">(.*?)</ul>', h, re.S)
        n_items = len(re.findall(r"<li>", m.group(1))) if m else 0
        n_det = h.count('<details class="guide-q">')
        sec_total += sec
        item_total += n_items
        det_total += n_det
        if (sec, n_items, n_det) != (1, 3, 2):
            errs.append(f"{cid}: got {sec} sections, {n_items} items, {n_det} disclosures")
        links = re.findall(r'<a class="guide-link" href="(#[^"]+)">', h)
        link_total += len(links)
        expected = INTERACTIVE.get(cid)
        if expected:
            if links != [expected]:
                errs.append(f"{cid}: got guide links {links}, expected {[expected]}")
            elif f'id="{expected[1:]}"' not in h:
                errs.append(f"{cid}: guide link target {expected} missing from page")
        elif links:
            errs.append(f"{cid}: unexpected guide link(s) {links}")
        tocs = re.findall(r'<a href="(#[^"]+)" class="toc-guide" title="Study guide">Study guide</a>', h)
        toc_total += len(tocs)
        want_toc = f"#guide-title-{cid}"
        if tocs != [want_toc, want_toc]:
            errs.append(f"{cid}: got TOC guide links {tocs}, expected two {want_toc}")
        if f'id="guide-title-{cid}"' not in h:
            errs.append(f"{cid}: guide h2 target id missing from page")
    return emit("postcondition", "exhaustive", not errs,
                f"verify_site exit 0, {len(pub)} pages, {sec_total} guide sections, {item_total} items, {det_total} disclosures, {link_total} interactive links, {toc_total} TOC guide links",
                errs)


def number_present(tok, txt, txt_nocomma):
    """True when a numeric token appears as a number, not inside a larger one."""
    tok = tok.strip(",")
    tok_nc = tok.replace(",", "")
    before = r"(?<![\d.])"
    after = r"(?!\d|\.\d)"
    return bool(
        re.search(before + re.escape(tok) + after, txt)
        or re.search(before + re.escape(tok_nc) + after, txt_nocomma)
    )


def check_invariant(root):
    pub = published(root)
    guides = guides_for(root)
    build = load_build(root)
    errs = []
    missing = []
    tokens = 0
    chapter_dir = root / "content" / "chapters"
    before = {p.name: p.read_bytes() for p in sorted(chapter_dir.glob("*.md"))}
    for cid in pub:
        rec = guides.get(cid, {})
        strings = []
        if isinstance(rec, dict):
            strings += [x for x in (rec.get("can_explain") or []) if isinstance(x, str)]
            for c in rec.get("check") or []:
                if isinstance(c, dict):
                    strings += [c.get("q", ""), c.get("a", "")]
        txt = (chapter_dir / f"{cid}.md").read_text(encoding="utf-8")
        txt_nocomma = txt.replace(",", "")
        for s in strings:
            for tok in ITEM_RE.findall(s):
                tokens += 1
                if not number_present(tok, txt, txt_nocomma):
                    missing.append((cid, tok, s[:80]))
        build.guide_section(cid, guides)
    after = {p.name: p.read_bytes() for p in sorted(chapter_dir.glob("*.md"))}
    if before != after:
        errs.append("calling guide_section changed a chapter markdown file")
    for cid, tok, s in missing[:12]:
        errs.append(f"{cid}: numeric token {tok} is not in the chapter (from {s!r})")
    return emit("invariant", "exhaustive", not errs and not missing,
                f"{tokens} numeric tokens all present in their chapters; {len(before)} chapter files unchanged",
                errs)


def check_liveness(root):
    pub = published(root)
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, "build.py"], cwd=root, capture_output=True, text=True)
    elapsed = time.monotonic() - t0
    errs = []
    if p.returncode != 0:
        errs.append(f"build.py exited {p.returncode}: {p.stderr[-200:]}")
    missing = [cid for cid in pub if not (root / "site" / "chapters" / f"{cid}.html").exists()]
    if missing:
        errs.append(f"missing chapter pages: {missing[:5]}")
    if "built: 31 chapters" not in p.stdout:
        errs.append("build output did not report 31 chapters")
    if elapsed >= 5.0:
        errs.append(f"build took {elapsed:.2f}s, over the 5.0s bound")
    return emit("liveness", "sampled", not errs,
                f"build.py wrote {len(pub)} chapter pages in {elapsed:.2f}s (< 5.0s)",
                errs)


CHECKS = {
    "state": check_state,
    "transition": check_transition,
    "precondition": check_precondition,
    "postcondition": check_postcondition,
    "invariant": check_invariant,
    "liveness": check_liveness,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--kind", choices=["all", *CHECKS], default="all")
    args = ap.parse_args()
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent.parent
    kinds = list(CHECKS) if args.kind == "all" else [args.kind]
    rc = 0
    for k in kinds:
        rc = max(rc, CHECKS[k](root))
    return rc


if __name__ == "__main__":
    sys.exit(main())
