"""Downloadable artefacts: cleaned data (CSV/Excel/JSON), cleaning log, reproducible Python script, HTML EDA report, ZIP bundle."""
from __future__ import annotations

import datetime as dt
import html
import io
import json
import zipfile

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import plotly.express as px

from . import eda, profiling
from .core import Session, cols_of, jsonable, kind_of


def to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def to_excel(df: pd.DataFrame, log: list[dict]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="cleaned_data", index=False)
        pd.DataFrame([{"Step": e["n"], "Time": e["time"], "Operation": e["op"], "Summary": e["summary"],
                       "Rows after": e["rows_after"]} for e in log] or [{"Step": "-", "Summary": "No cleaning steps applied"}]
                     ).to_excel(xw, sheet_name="cleaning_log", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = min(60, max(10, max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:200]) + 2))
                ws.column_dimensions[col[0].column_letter].width = width
    return buf.getvalue()


def to_json(df: pd.DataFrame) -> bytes:
    return df.to_json(orient="records", date_format="iso", indent=2).encode("utf-8")


def log_json(s: Session) -> bytes:
    return json.dumps(jsonable({"dataset": s.name, "generated": dt.datetime.now().isoformat(timespec="seconds"),
                                "steps": [{k: v for k, v in e.items()} for e in s.log]}), indent=2).encode("utf-8")


def script(s: Session) -> bytes:
    src = s.name or "your_file.csv"
    ext = (s.source_ext or "csv").lower()
    reader = {"csv": f"pd.read_csv({src!r}, keep_default_na=False, na_values=[''])",
              "xlsx": f"pd.read_excel({src!r}, sheet_name={s.sheet or 0!r}, keep_default_na=False, na_values=[''])",
              "xls": f"pd.read_excel({src!r}, sheet_name={s.sheet or 0!r}, keep_default_na=False, na_values=[''])",
              "json": f"pd.read_json({src!r})"}.get(ext, f"pd.read_csv({src!r}, keep_default_na=False, na_values=[''])")
    lines = [
        '"""Reproducible cleaning pipeline exported from the Data Cleaning & EDA Sandbox.',
        f'Generated: {dt.datetime.now():%Y-%m-%d %H:%M}   |   Source: {src}   |   Steps: {len(s.log)}',
        '"""', "import numpy as np", "import pandas as pd", "", f"df = {reader}", f"print('Loaded', df.shape)", ""]
    for e in s.log:
        lines += [f"# Step {e['n']}: {e['summary']}", e["code"], ""]
    lines += ["print('Cleaned', df.shape)", "df.to_csv('cleaned_data.csv', index=False)"]
    return "\n".join(lines).encode("utf-8")


def _fig_html(fig_dict: dict, first: bool) -> str:
    fig = go.Figure(fig_dict)
    return pio.to_html(fig, include_plotlyjs=True if first else False, full_html=False, config={"displaylogo": False, "responsive": True})


def report_html(s: Session) -> bytes:
    df = s.require()
    ov = profiling.overview(df)
    q = profiling.quality_report(df)
    q0 = profiling.quality_report(s.original)
    ins = eda.auto_insights(df)["insights"]
    figs: list[tuple[str, dict]] = []
    from .charts import missing_overview
    for c in missing_overview(df)["charts"][:1]:
        figs.append((c["title"], c["figure"]))
    nums = [c for c in cols_of(df, "numeric") if df[c].nunique() > 8][:6]
    for c in nums:
        try:
            u = eda.univariate(df, c)
            figs.append((f"Distribution of {c}", u["charts"][0]["figure"]))
        except Exception:
            pass
    for c in cols_of(df, "categorical", "boolean")[:4]:
        try:
            u = eda.univariate(df, c)
            figs.append((f"Top values of {c}", u["charts"][0]["figure"]))
        except Exception:
            pass
    try:
        cr = eda.correlation(df)
        figs.append(("Pearson correlation matrix", cr["charts"][0]["figure"]))
        corr_ins = cr["insights"]
    except Exception:
        corr_ins = []
    for dc in cols_of(df, "datetime")[:1]:
        try:
            val = next((c for c in nums), None)
            ts = eda.timeseries(df, dc, val, "sum" if val else "count")
            figs.append((f"Time series of {val or 'record count'} by {dc}", ts["charts"][0]["figure"]))
            corr_ins = corr_ins + ts["insights"]
        except Exception:
            pass

    def esc(x): return html.escape(str(x))
    css = """body{font-family:Segoe UI,system-ui,sans-serif;max-width:1100px;margin:30px auto;padding:0 20px;color:#0f172a;background:#f8fafc}
    h1{margin-bottom:0}h2{margin-top:36px;border-bottom:2px solid #6366f1;padding-bottom:4px}.sub{color:#64748b}
    .kpis{display:flex;flex-wrap:wrap;gap:12px}.kpi{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:12px 18px;min-width:130px}
    .kpi b{display:block;font-size:22px}table{border-collapse:collapse;width:100%;background:#fff;font-size:13px}th,td{border:1px solid #e2e8f0;padding:6px 8px;text-align:left}
    th{background:#eef2ff}.card{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:10px;margin:14px 0}
    .ins{padding:8px 12px;border-left:4px solid #6366f1;background:#fff;margin:6px 0;border-radius:6px}.warn{border-color:#f59e0b}.good{border-color:#22c55e}.tip{border-color:#06b6d4}"""
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>EDA report - {esc(s.name)}</title><style>{css}</style></head><body>",
             f"<h1>📊 Data Cleaning &amp; EDA Report</h1><div class='sub'>{esc(s.name)} · generated {dt.datetime.now():%Y-%m-%d %H:%M}</div>",
             "<h2>1. Dataset snapshot</h2><div class='kpis'>"]
    for lab, val in [("Rows (now)", f"{ov['rows']:,}"), ("Rows (original)", f"{len(s.original):,}"), ("Columns", ov["cols"]),
                     ("Missing cells", f"{ov['missing_pct']:.2f}%"), ("Duplicate rows", ov["duplicate_rows"]),
                     ("Quality before", f"{q0['score']}"), ("Quality after", f"{q['score']}")]:
        parts.append(f"<div class='kpi'><span class='sub'>{lab}</span><b>{val}</b></div>")
    parts.append("</div><h2>2. Cleaning log</h2>")
    if s.log:
        parts.append("<table><tr><th>#</th><th>Time</th><th>Operation</th><th>What happened</th><th>Rows after</th></tr>" +
                     "".join(f"<tr><td>{e['n']}</td><td>{e['time']}</td><td>{esc(e['op'])}</td><td>{esc(e['summary'])}</td><td>{e['rows_after']:,}</td></tr>" for e in s.log) + "</table>")
    else:
        parts.append("<p>No cleaning steps were applied.</p>")
    parts.append("<h2>3. Remaining data-quality issues</h2>")
    parts.append("<table><tr><th>Severity</th><th>Category</th><th>Issue</th><th>Detail</th></tr>" +
                 "".join(f"<tr><td>{i['severity']}</td><td>{esc(i['category'])}</td><td>{esc(i['title'])}</td><td>{esc(i['detail'])}</td></tr>" for i in q["issues"][:40]) +
                 "</table>" if q["issues"] else "<p>No remaining issues detected 🎉</p>")
    parts.append("<h2>4. Automatic insights</h2>")
    for i in ins + corr_ins:
        parts.append(f"<div class='ins {i['level']}'><b>{esc(i['title'])}.</b> {esc(i['text']).replace('**', '')}</div>")
    parts.append("<h2>5. Charts</h2>")
    for j, (title, fd) in enumerate(figs):
        parts.append(f"<div class='card'><h3>{esc(title)}</h3>{_fig_html(fd, j == 0)}</div>")
    parts.append("<h2>6. Column profile</h2><table><tr><th>Column</th><th>Type</th><th>Kind</th><th>Missing %</th><th>Unique</th><th>Examples</th></tr>" +
                 "".join(f"<tr><td>{esc(c['name'])}</td><td>{esc(c['dtype'])}</td><td>{c['kind']}</td><td>{c['missing_pct']:.1f}</td><td>{c['unique']}</td><td>{esc(', '.join(c['samples']))}</td></tr>" for c in ov["columns"]) +
                 "</table></body></html>")
    return "".join(parts).encode("utf-8")


def bundle(s: Session) -> bytes:
    buf = io.BytesIO()
    df = s.require()
    base = (s.name or "dataset").rsplit(".", 1)[0]
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{base}_cleaned.csv", to_csv(df))
        z.writestr(f"{base}_cleaned.xlsx", to_excel(df, s.log))
        z.writestr("cleaning_log.json", log_json(s))
        z.writestr("cleaning_pipeline.py", script(s))
        z.writestr("eda_report.html", report_html(s))
    return buf.getvalue()


def figure_to_html(fig_dict: dict, title: str = "chart") -> bytes:
    fig = go.Figure(fig_dict)
    return pio.to_html(fig, include_plotlyjs=True, full_html=True, config={"displaylogo": False, "responsive": True}).encode("utf-8")
