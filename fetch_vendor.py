#!/usr/bin/env python
"""Optional: download Three.js (r128) once so the 3-D data cube also works fully offline.

    python fetch_vendor.py

Plotly.js needs no download - it is served from the installed `plotly` Python package.
"""
import pathlib
import urllib.request

URLS = [
    "https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js",
    "https://unpkg.com/three@0.128.0/build/three.min.js",
]
dest = pathlib.Path(__file__).parent / "static" / "vendor" / "three.min.js"
dest.parent.mkdir(parents=True, exist_ok=True)
for url in URLS:
    try:
        print("Downloading", url)
        with urllib.request.urlopen(url, timeout=30) as r:
            data = r.read()
        if len(data) > 100_000:
            dest.write_bytes(data)
            print(f"Saved {dest} ({len(data) / 1024:.0f} KB)")
            break
    except Exception as e:  # noqa: BLE001
        print("  failed:", e)
else:
    raise SystemExit("Could not download three.min.js - the app will use the CDN / 2-D fallback instead.")
