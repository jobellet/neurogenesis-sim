#!/usr/bin/env python3
"""Builds the two single-file demo pages from the simulator's own source files.

Inputs: src/*.rs through web/ (compiled to WebAssembly), web/pages/, the world files, genomes and result files named below.
Outputs: OUT/whisker_treadmill_1d.html and OUT/whisker_orchard.html (default OUT: web/dist).

Needs the Rust target: rustup target add wasm32-unknown-unknown
"""
import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
PAGES = os.path.join(HERE, "web", "pages")


def path(*p):
    return os.path.join(HERE, *p)


def load(*p):
    with open(path(*p)) as f:
        return json.load(f)


def genome(*p, index=0):
    line = load(*p)["lineages"][index]
    return line.get("genome") or line["genomes"][0]


def world(*p):
    return {k: v for k, v in load(*p).items() if not k.startswith("_")}


def text(name):
    with open(os.path.join(PAGES, name)) as f:
        return f.read()


def sources():
    """The files the WebAssembly module is compiled from."""
    lib = path("web", "src", "lib.rs")
    with open(lib) as f:
        shared = re.findall(r'#\[path ?= ?"([^"]+)"\]', f.read())
    return [lib, path("web", "Cargo.toml"), path("web", "Cargo.lock")] + [os.path.join(os.path.dirname(lib), p) for p in shared]


def source_hash():
    h = hashlib.sha256()
    for p in sources():
        with open(p, "rb") as f:
            h.update(f.read())
    return h.hexdigest()


def pages():
    """[(source name, file name, data inside the page)]"""
    d = load("web", "pages", "data.json")
    ring, orchard = d["ring"], d["orchard"]
    return [
        ("ring", "whisker_treadmill_1d.html", {"rules": {k: world(v) for k, v in ring["worlds"].items()}, "genome": genome(ring["genome"]), "results": ring["results"]}),
        ("orchard", "whisker_orchard.html", {"world": world(orchard["world"]), "genome": genome(orchard["genome"]), "payoff": load(orchard["payoff"]), "brain": orchard["brain"]}),
    ]


def page(name, data, wasm, source):
    """The page's HTML with styles, scripts, data and the simulator inside; the head part first."""
    html = text(name + ".html")
    head, body = re.match(r"(.*?)(<header.*)", html, re.S).groups()
    js = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        f'{head.strip()}\n<meta name="simulator-source" content="{source}">\n<style>'
        f"\n{text('style.css')}</style>\n</head>\n<body>\n{body.strip()}\n"
        f'<script type="application/json" id="data">{js}</script>\n'
        f'<script type="application/octet-stream" id="wasm">{wasm}</script>\n'
        f"<script>\n{text('common.js')}\n{text(name + '.js')}</script>\n</body>\n</html>\n"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=path("web", "dist"))
    ap.add_argument("--wasm", help="use this .wasm file instead of compiling")
    a = ap.parse_args()
    f = a.wasm
    if not f:
        subprocess.check_call(["cargo", "build", "--release", "--target", "wasm32-unknown-unknown"], cwd=path("web"))
        target = os.environ.get("CARGO_TARGET_DIR", path("web", "target"))
        f = os.path.join(target, "wasm32-unknown-unknown", "release", "whisker_web.wasm")
    with open(f, "rb") as fh:
        raw = fh.read()
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    wasm = base64.b64encode(c.compress(raw) + c.flush()).decode()
    os.makedirs(a.out, exist_ok=True)
    for name, out, data in pages():
        s = page(name, data, wasm, source_hash())
        with open(os.path.join(a.out, out), "w") as fh:
            fh.write(s)
        print(f"{out}: {len(s) // 1024} KB")


if __name__ == "__main__":
    main()
