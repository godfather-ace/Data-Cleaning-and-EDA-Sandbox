#!/usr/bin/env python
"""Data Cleaning & EDA Sandbox - FastAPI server.

Run:   python app.py            (opens http://127.0.0.1:8000)
"""
from __future__ import annotations

import json
import os
import sys
import traceback
import webbrowser
from pathlib import Path

import pandas as pd
import plotly.offline as pyo
import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from sandbox import charts, cleaning, eda, export, profiling, samples
from sandbox.core import (SessionStore, Session, apply_filters, describe_filter, jsonable, kinds,
                          read_table)

BASE = Path(__file__).parent
STATIC = BASE / "static"
MAX_UPLOAD_MB = 100

app = FastAPI(title="Data Cleaning & EDA Sandbox", docs_url="/api/docs", redoc_url=None)
store = SessionStore()


# ------------------------------------------------------------------ plumbing
@app.middleware("http")
async def session_cookie(request: Request, call_next):
    sid, sess = store.get(request.cookies.get("sid"))
    request.state.session = sess
    resp = await call_next(request)
    if request.cookies.get("sid") != sid:
        resp.set_cookie("sid", sid, httponly=True, samesite="lax", max_age=60 * 60 * 24)
    return resp


def S(request: Request) -> Session:
    return request.state.session


def ok(obj, status: int = 200) -> Response:
    return Response(json.dumps(jsonable(obj)), status_code=status, media_type="application/json")


@app.exception_handler(ValueError)
async def value_error(_: Request, exc: ValueError):
    return JSONResponse({"error": str(exc)}, status_code=400)


@app.exception_handler(Exception)
async def any_error(_: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=500)


def state(s: Session) -> dict:
    if not s.loaded:
        return {"loaded": False, "version": s.version}
    df = s.df
    view = s.view()
    k = kinds(df)
    return {
        "loaded": True, "name": s.name, "version": s.version, "rows": len(df), "cols": df.shape[1],
        "original_rows": len(s.original), "original_cols": s.original.shape[1],
        "filtered_rows": len(view), "can_undo": bool(s.undo_stack), "can_redo": bool(s.redo_stack),
        "n_steps": len(s.log), "sheets": s.sheets, "sheet": s.sheet,
        "filters": [{**f, "label": describe_filter(f)} for f in s.filters],
        "columns": [{"name": c, "kind": k[c], "dtype": str(df[c].dtype)} for c in df.columns],
        "log": s.log,
        "initial_quality": s.initial_quality,
    }


def _load(s: Session, raw: bytes, filename: str, sheet: str | None = None) -> None:
    df, sheets, chosen = read_table(raw, filename, sheet)
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else "csv"
    s.load(df, filename, ext, sheets, chosen, raw if sheets else None)
    s.initial_quality = profiling.quality_report(df)["score"]


# ------------------------------------------------------------------ static & vendor
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


_PLOTLY_JS: str | None = None


@app.get("/vendor/plotly.min.js")
def plotly_js():
    """Serve the plotly.js bundle that ships with the installed Python plotly package (works offline)."""
    global _PLOTLY_JS
    if _PLOTLY_JS is None:
        _PLOTLY_JS = pyo.get_plotlyjs()
    return Response(_PLOTLY_JS, media_type="application/javascript", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/vendor/three.min.js")
def three_js():
    f = STATIC / "vendor" / "three.min.js"
    if f.exists():
        return FileResponse(f, media_type="application/javascript")
    return Response("/* three.js not vendored - the page falls back to the CDN */", status_code=404, media_type="application/javascript")


app.mount("/static", StaticFiles(directory=STATIC), name="static")


# ------------------------------------------------------------------ data in
@app.get("/api/state")
def get_state(request: Request):
    return ok(state(S(request)))


@app.get("/api/samples")
def list_samples():
    return ok([{"id": k, **v} for k, v in samples.SAMPLES.items()])


@app.post("/api/sample/{name}")
def load_sample(name: str, request: Request):
    s = S(request)
    _load(s, samples.sample_csv(name), f"sample_{name}.csv")
    return ok(state(s))


@app.post("/api/upload")
async def upload(request: Request, file: UploadFile = File(...), sheet: str | None = Form(None)):
    s = S(request)
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_MB * 1_048_576:
        raise ValueError(f"File is larger than {MAX_UPLOAD_MB} MB.")
    if not raw:
        raise ValueError("The uploaded file is empty.")
    _load(s, raw, file.filename or "upload.csv", sheet)
    return ok(state(s))


@app.post("/api/sheet")
async def switch_sheet(request: Request, body: dict):
    s = S(request)
    if not s.raw:
        raise ValueError("The current dataset is not a multi-sheet workbook.")
    _load(s, s.raw, s.name, body.get("sheet"))
    return ok(state(s))


# ------------------------------------------------------------------ overview
@app.get("/api/overview")
def overview(request: Request):
    s = S(request)
    df = s.require()
    ov = profiling.overview(df)
    q = profiling.quality_report(df)
    return ok({**ov, "quality": {**q, "gauge": charts.gauge(q["score"]), "initial_score": s.initial_quality}})


@app.get("/api/data")
def data(request: Request, page: int = 1, size: int = 25, sort: str | None = None, asc: bool = True, q: str = "", view: int = 1):
    s = S(request)
    df = s.view() if view else s.require()
    return ok(profiling.data_page(df, page, size, sort, asc, q))


@app.get("/api/describe")
def describe(request: Request):
    return ok(profiling.describe(S(request).view()))


@app.get("/api/cube")
def cube(request: Request):
    return ok(profiling.cube(S(request).require()))


# ------------------------------------------------------------------ cleaning
@app.get("/api/quality")
def quality(request: Request):
    s = S(request)
    q = profiling.quality_report(s.require())
    return ok({**q, "gauge": charts.gauge(q["score"]), "initial_score": s.initial_quality})


@app.post("/api/clean")
def clean(request: Request, body: dict):
    s = S(request)
    entry = s.apply(body.get("op", ""), body.get("params") or {}, cleaning.OPS)
    return ok({"entry": entry, "state": state(s)})


@app.post("/api/autofix")
def autofix(request: Request, body: dict | None = None):
    s = S(request)
    df = s.require()
    ids = (body or {}).get("ids")
    q = profiling.quality_report(df)
    todo = [i["fix"] for i in q["issues"] if i["fix"] and i["fix"]["safe"] and (not ids or i["id"] in ids)]
    order = {"standardize_missing": 0, "map_values": 1, "text_clean": 2, "convert_type": 3, "drop_duplicates": 4}
    todo.sort(key=lambda f: order.get(f["op"], 9))
    applied, failed = [], []
    for f in todo:
        try:
            applied.append(s.apply(f["op"], f["params"], cleaning.OPS)["summary"])
        except ValueError as e:
            failed.append(str(e))
    return ok({"applied": applied, "failed": failed, "state": state(s)})


@app.post("/api/undo")
def undo(request: Request):
    s = S(request)
    if not s.undo(): raise ValueError("Nothing to undo.")
    return ok({"state": state(s)})


@app.post("/api/redo")
def redo(request: Request):
    s = S(request)
    if not s.redo(): raise ValueError("Nothing to redo.")
    return ok({"state": state(s)})


@app.post("/api/reset")
def reset(request: Request):
    s = S(request)
    s.reset()
    return ok({"state": state(s)})


@app.post("/api/outliers/preview")
def outliers_preview(request: Request, body: dict):
    df = S(request).require()
    cols = body.get("columns") or cleaning.outlier_default_cols(df)
    thr = body.get("threshold")
    thr = float(thr) if thr not in (None, "") else None
    res = cleaning.outlier_preview(df, cols, body.get("method", "iqr"), thr, float(body.get("lower_pct") or 1), float(body.get("upper_pct") or 99))
    figs = []
    if res:
        f0 = max(res, key=lambda r: r["count"])
        figs.append(charts.outlier_chart(df, f0["column"], f0["lower"], f0["upper"]))
    return ok({"rows": res, "charts": figs})


@app.get("/api/categories")
def categories(request: Request, column: str):
    df = S(request).require()
    if column not in df.columns:
        raise ValueError("Unknown column.")
    return ok(profiling.category_suggestions(df, column))


@app.get("/api/viz/missing")
def viz_missing(request: Request):
    return ok(charts.missing_overview(S(request).require()))


@app.get("/api/viz/compare")
def viz_compare(request: Request, column: str):
    s = S(request)
    return ok(charts.compare(s.original, s.require(), column))


# ------------------------------------------------------------------ filters
@app.get("/api/filters/meta")
def filters_meta(request: Request):
    df = S(request).require()
    k = kinds(df)
    meta = []
    for c in df.columns:
        m = {"column": c, "kind": k[c]}
        s = df[c]
        if k[c] == "numeric":
            x = pd.to_numeric(s, errors="coerce").dropna()
            if len(x): m.update(min=float(x.min()), max=float(x.max()))
        elif k[c] == "datetime":
            x = s.dropna()
            if len(x): m.update(min=x.min().date().isoformat(), max=x.max().date().isoformat())
        elif k[c] in ("categorical", "boolean"):
            vc = s.astype(object).where(s.notna(), "(missing)").astype(str).value_counts().head(60)
            m["values"] = [{"value": v, "count": int(n)} for v, n in vc.items()]
        meta.append(m)
    return ok(meta)


@app.post("/api/filters")
def set_filters(request: Request, body: dict):
    s = S(request)
    s.require()
    clean_f = []
    for f in body.get("filters", []):
        if f.get("col") in s.df.columns and f.get("type") in ("range", "in", "contains", "missing"):
            clean_f.append(f)
    s.filters = clean_f
    s._bump()
    return ok({"state": state(s)})


# ------------------------------------------------------------------ EDA
@app.get("/api/eda/univariate")
def eda_uni(request: Request, column: str, bins: int | None = None, top_n: int = 15):
    return ok(eda.univariate(S(request).view(), column, bins, top_n))


@app.get("/api/eda/bivariate")
def eda_bi(request: Request, x: str, y: str, color: str | None = None, trend: bool = True):
    return ok(eda.bivariate(S(request).view(), x, y, color or None, trend))


@app.get("/api/eda/correlation")
def eda_corr(request: Request, method: str = "pearson", target: str | None = None, threshold: float = 0.7):
    return ok(eda.correlation(S(request).view(), method, None, target or None, threshold))


@app.get("/api/eda/timeseries")
def eda_ts(request: Request, date: str, value: str | None = None, agg: str = "sum", freq: str = "auto",
           group: str | None = None, window: int = 3):
    return ok(eda.timeseries(S(request).view(), date, value or None, agg, freq, group or None, window))


@app.get("/api/eda/insights")
def eda_insights(request: Request):
    return ok(eda.auto_insights(S(request).view()))


@app.post("/api/chart")
def chart(request: Request, body: dict):
    return ok(charts.build_chart(S(request).view(), body))


@app.get("/api/chart/types")
def chart_types():
    return ok(charts.CHART_TYPES)


@app.post("/api/export/chart_html")
def chart_html(body: dict):
    data = export.figure_to_html({"data": body.get("data", []), "layout": body.get("layout", {})})
    return Response(data, media_type="text/html", headers={"Content-Disposition": 'attachment; filename="chart.html"'})


# ------------------------------------------------------------------ downloads
@app.get("/api/download/{kind}")
def download(kind: str, request: Request):
    s = S(request)
    df = s.require()
    base = (s.name or "dataset").rsplit(".", 1)[0]
    items = {
        "csv": (lambda: export.to_csv(df), f"{base}_cleaned.csv", "text/csv"),
        "xlsx": (lambda: export.to_excel(df, s.log), f"{base}_cleaned.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
        "json": (lambda: export.to_json(df), f"{base}_cleaned.json", "application/json"),
        "filtered_csv": (lambda: export.to_csv(s.view()), f"{base}_filtered.csv", "text/csv"),
        "log": (lambda: export.log_json(s), "cleaning_log.json", "application/json"),
        "script": (lambda: export.script(s), "cleaning_pipeline.py", "text/x-python"),
        "report": (lambda: export.report_html(s), "eda_report.html", "text/html"),
        "bundle": (lambda: export.bundle(s), f"{base}_artifacts.zip", "application/zip"),
    }
    if kind not in items:
        raise ValueError("Unknown download type.")
    fn, name, mime = items[kind]
    return Response(fn(), media_type=mime, headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/export/summary")
def export_summary(request: Request):
    s = S(request)
    df = s.require()
    before, after = profiling.overview(s.original), profiling.overview(df)
    qa = profiling.quality_report(df)
    return ok({"before": {k: before[k] for k in ("rows", "cols", "missing_cells", "missing_pct", "duplicate_rows", "placeholder_cells")},
               "after": {k: after[k] for k in ("rows", "cols", "missing_cells", "missing_pct", "duplicate_rows", "placeholder_cells")},
               "quality_before": s.initial_quality, "quality_after": qa["score"], "steps": len(s.log), "dimensions": qa["dimensions"]})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    url = f"http://127.0.0.1:{port}"
    print(f"\n  Data Cleaning & EDA Sandbox → {url}\n")
    if "--no-browser" not in sys.argv:
        try: webbrowser.open(url)
        except Exception: pass
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=port, log_level="warning")
