"""Chart builder (all Plotly) + cleaning-related visuals (missingness, before/after)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .core import (cat_like, kind_of, kinds, placeholder_mask, to_numeric_clean)
from .eda import MAX_POINTS, SEQ, chart, fig_json, _require

CHART_TYPES = {
    "histogram": "Histogram", "box": "Box plot", "violin": "Violin plot", "scatter": "Scatter plot",
    "bar": "Bar chart", "line": "Line chart", "area": "Area chart", "pie": "Pie / donut",
    "density_heatmap": "Density heatmap", "ecdf": "ECDF", "scatter_matrix": "Scatter-matrix (pair plot)",
    "scatter3d": "3-D scatter (Plotly)", "corr_heatmap": "Correlation heatmap", "pivot_heatmap": "Pivot heatmap",
}


def _agg_frame(d: pd.DataFrame, by: list[str], y: str | None, agg: str) -> pd.DataFrame:
    if agg == "count" or not y:
        out = d.groupby(by, dropna=False).size().reset_index(name="count")
        return out
    out = d.groupby(by, dropna=False)[y].agg(agg).reset_index()
    return out


def build_chart(df: pd.DataFrame, spec: dict) -> dict:
    t = spec.get("type", "histogram")
    x, y, color, size, z = (spec.get(k) or None for k in ("x", "y", "color", "size", "z"))
    facet = spec.get("facet") or None
    agg = spec.get("agg") or "none"
    top_n = int(spec.get("top_n") or 20)
    nbins = int(spec.get("nbins") or 0) or None
    _require(df, x, y, color, size, z, facet)
    if len(df) == 0:
        raise ValueError("The filtered view has no rows to plot.")
    d = df
    note = None
    title = spec.get("title") or ""
    height = 520
    # make numeric-as-text columns plottable
    for c in {x, y, size, z} - {None}:
        if t in ("scatter", "scatter3d", "histogram", "box", "violin", "density_heatmap", "ecdf") and d[c].dtype == object and c in (y, size, z) :
            d = d.assign(**{c: to_numeric_clean(d[c])})
    if color and color in d.columns and kind_of(d[color]) in ("categorical", "boolean"):
        d = d.assign(**{color: d[color].astype(str)})
    if facet:
        d = d.assign(**{facet: d[facet].astype(str)})

    if t == "histogram":
        if not x: raise ValueError("Choose a column for X.")
        fig = px.histogram(d, x=x, y=y if agg != "none" and y else None, color=color, nbins=nbins, facet_col=facet,
                           histfunc=agg if agg not in ("none", "count") and y else "count", marginal=spec.get("marginal") or None,
                           barmode="overlay" if color else "relative", opacity=.75 if color else 1)
    elif t in ("box", "violin"):
        if not (x or y): raise ValueError("Choose a column for Y (numeric) and optionally X (category).")
        if x and not y and kind_of(d[x]) == "numeric": x, y = None, x
        fn = px.box if t == "box" else px.violin
        kw = dict(points="outliers") if t == "box" else dict(box=True)
        if x:
            top = d[x].astype(str).value_counts().head(top_n).index
            d = d[d[x].astype(str).isin(top)].assign(**{x: lambda q: q[x].astype(str)})
        fig = fn(d, x=x, y=y, color=color or x, facet_col=facet, **kw)
        fig.update_layout(showlegend=bool(color))
    elif t == "scatter":
        if not (x and y): raise ValueError("Choose both X and Y.")
        d = d.assign(**{x: to_numeric_clean(d[x]) if d[x].dtype == object else d[x]})
        d = d.dropna(subset=[x, y])
        if len(d) > MAX_POINTS:
            d = d.sample(MAX_POINTS, random_state=1)
            note = f"Showing a random sample of {MAX_POINTS:,} points."
        trend = "ols" if spec.get("trendline") else None
        try:
            fig = px.scatter(d, x=x, y=y, color=color, size=size if size and kind_of(d[size]) == "numeric" else None, facet_col=facet,
                             opacity=.65, trendline=trend, marginal_x=spec.get("marginal") or None, marginal_y=spec.get("marginal") or None,
                             render_mode="webgl" if len(d) > 2000 else "auto")
        except Exception:
            fig = px.scatter(d, x=x, y=y, color=color, facet_col=facet, opacity=.65)
            note = (note or "") + " Trendline needs statsmodels - not available."
    elif t in ("bar", "line", "area"):
        if not x: raise ValueError("Choose a column for X.")
        if agg == "none" and y:
            agg = "mean"
        if not y:
            agg = "count"
        by = [x] + ([color] if color else []) + ([facet] if facet else [])
        if t == "bar" and kind_of(d[x]) != "datetime":
            top = d[x].astype(str).value_counts().head(top_n).index
            d = d[d[x].astype(str).isin(top)]
        g = _agg_frame(d, by, y, agg)
        ycol = "count" if agg == "count" else y
        if kind_of(df[x]) not in ("datetime", "numeric") or t == "bar":
            g[x] = g[x].astype(str)
        if t == "bar":
            g = g.sort_values(ycol, ascending=False) if not color else g
            fig = px.bar(g, x=x, y=ycol, color=color, facet_col=facet, barmode="group", text_auto=".3s")
        else:
            g = g.sort_values(x)
            fig = (px.line if t == "line" else px.area)(g, x=x, y=ycol, color=color, facet_col=facet, **({"markers": True} if t == "line" else {}))
        fig.update_layout(yaxis_title=f"{agg} of {y}" if y and agg != "count" else "Count")
    elif t == "pie":
        if not x: raise ValueError("Choose a categorical column for X.")
        g = _agg_frame(d, [x], y, agg if y and agg not in ("none",) else "count")
        v = "count" if "count" in g.columns else y
        g[x] = g[x].astype(str)
        g = g.sort_values(v, ascending=False)
        if len(g) > top_n:
            g = pd.concat([g.head(top_n), pd.DataFrame({x: ["Other"], v: [g[v].iloc[top_n:].sum()]})])
        fig = px.pie(g, names=x, values=v, hole=.4)
        fig.update_traces(textinfo="percent+label")
    elif t == "density_heatmap":
        if not (x and y): raise ValueError("Choose both X and Y.")
        fig = px.density_heatmap(d, x=x, y=y, facet_col=facet, nbinsx=nbins or 40, nbinsy=nbins or 40, color_continuous_scale="Turbo",
                                 z=z if z else None, histfunc=agg if z and agg not in ("none", "count") else "count")
    elif t == "ecdf":
        if not x: raise ValueError("Choose a numeric column for X.")
        fig = px.ecdf(d, x=x, color=color, facet_col=facet)
    elif t == "scatter_matrix":
        dims = spec.get("dimensions") or [c for c in df.columns if kind_of(df[c]) == "numeric"][:5]
        dims = [c for c in dims if c in df.columns][:8]
        if len(dims) < 2: raise ValueError("Select at least two numeric dimensions.")
        dd = d[dims + ([color] if color else [])]
        if len(dd) > 3000:
            dd = dd.sample(3000, random_state=1); note = "Pair plot uses a 3,000-row sample."
        fig = px.scatter_matrix(dd, dimensions=dims, color=color, opacity=.5)
        fig.update_traces(diagonal_visible=True, marker_size=3)
        height = 640
    elif t == "scatter3d":
        if not (x and y and z): raise ValueError("Choose X, Y and Z.")
        dd = d.dropna(subset=[x, y, z])
        if len(dd) > 8000: dd = dd.sample(8000, random_state=1); note = "3-D scatter uses an 8,000-row sample."
        fig = px.scatter_3d(dd, x=x, y=y, z=z, color=color, opacity=.7)
        fig.update_traces(marker_size=3)
        height = 640
    elif t == "corr_heatmap":
        num = [c for c in d.columns if kind_of(d[c]) == "numeric"]
        if len(num) < 2: raise ValueError("Need at least two numeric columns.")
        fig = px.imshow(d[num].corr(), zmin=-1, zmax=1, color_continuous_scale="RdBu_r", text_auto=".2f" if len(num) <= 18 else False)
        height = 600
    elif t == "pivot_heatmap":
        if not (x and y): raise ValueError("Choose X and Y categories (and optionally a numeric Z + aggregation).")
        a = agg if z and agg not in ("none", "count") else "count"
        piv = d.pivot_table(index=y, columns=x, values=z, aggfunc=a, observed=False) if (z and a != "count") else pd.crosstab(d[y], d[x])
        fig = px.imshow(piv, text_auto=".3s" if piv.size <= 400 else False, color_continuous_scale="Viridis", aspect="auto")
        height = 560
    else:
        raise ValueError(f"Unknown chart type '{t}'.")
    if title:
        fig.update_layout(title=title)
    else:
        fig.update_layout(title=CHART_TYPES.get(t, t))
    return chart("custom", title or CHART_TYPES.get(t, t), fig, height, note)


# ------------------------------------------------------------------ cleaning visuals
def missing_overview(df: pd.DataFrame) -> dict:
    n = len(df)
    rows = []
    for c in df.columns:
        s = df[c]
        miss = int(s.isna().sum())
        ph = int(placeholder_mask(s).sum()) if s.dtype == object else 0
        rows.append((c, miss / n * 100 if n else 0, ph / n * 100 if n else 0))
    mdf = pd.DataFrame(rows, columns=["column", "Missing (NaN)", "Placeholder text"])
    mdf = mdf.assign(total=mdf.iloc[:, 1] + mdf.iloc[:, 2]).sort_values("total", ascending=False)
    shown = mdf[mdf.total > 0]
    charts = []
    if len(shown):
        fig = go.Figure()
        fig.add_bar(y=shown["column"], x=shown["Missing (NaN)"], name="Missing (NaN)", orientation="h", marker_color="#ef4444")
        fig.add_bar(y=shown["column"], x=shown["Placeholder text"], name="Placeholder text ('N/A', '?')", orientation="h", marker_color="#f59e0b")
        fig.update_layout(barmode="stack", xaxis_title="% of rows", yaxis=dict(autorange="reversed"))
        charts.append(chart("missing_bar", "Missing & placeholder values by column", fig, max(300, 26 * len(shown) + 120)))
    else:
        fig = go.Figure()
        fig.add_annotation(text="✔ No missing or placeholder values", showarrow=False, font=dict(size=18, color="#22c55e"))
        fig.update_xaxes(visible=False); fig.update_yaxes(visible=False)
        charts.append(chart("missing_bar", "Missing & placeholder values by column", fig, 240))
    # matrix
    samp = df if len(df) <= 250 else df.sample(250, random_state=1).sort_index()
    mat = pd.DataFrame({c: (samp[c].isna() | (placeholder_mask(samp[c]) if samp[c].dtype == object else False)).astype(int) for c in df.columns})
    if mat.values.sum() > 0 and df.shape[1] <= 60:
        hm = go.Figure(go.Heatmap(z=mat.values, x=mat.columns, y=samp.index.astype(str), colorscale=[[0, "rgba(148,163,184,0.16)"], [1, "#ef4444"]],
                                  showscale=False, hovertemplate="row %{y}<br>%{x}: %{z}<extra></extra>"))
        hm.update_layout(yaxis=dict(autorange="reversed", showticklabels=False, title="rows (sample)"), xaxis=dict(tickangle=-40))
        charts.append(chart("missing_matrix", "Missingness matrix (red = missing / placeholder)", hm, 420,
                            "Each row is a record, each column a field. Vertical red bands = a problem field; horizontal bands = incomplete records."))
    return {"charts": charts}


def gauge(score: float) -> dict:
    color = "#22c55e" if score >= 90 else "#f59e0b" if score >= 75 else "#ef4444"
    fig = go.Figure(go.Indicator(mode="gauge+number", value=score, number={"suffix": " / 100"},
                                 gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                                        "steps": [{"range": [0, 75], "color": "rgba(239,68,68,.18)"}, {"range": [75, 90], "color": "rgba(245,158,11,.18)"},
                                                  {"range": [90, 100], "color": "rgba(34,197,94,.18)"}]}))
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=0))
    return fig_json(fig, 230)


def compare(original: pd.DataFrame, current: pd.DataFrame, column: str | None) -> dict:
    if column is None or column not in current.columns:
        raise ValueError("That column does not exist in the current dataset (renamed or dropped).")
    cur = current[column]
    k = kind_of(cur)
    if column in original.columns:
        orig = original[column]
    else:
        raise ValueError("Column not present in the original data (it was created during cleaning).")
    fig = go.Figure()
    if k == "datetime":
        from .core import parse_dates
        o, c = parse_dates(orig).dropna(), cur.dropna()
        fig.add_histogram(x=o, name=f"Original parsed (n={len(o):,})", opacity=.55, marker_color="#94a3b8", nbinsx=40)
        fig.add_histogram(x=c, name=f"Cleaned (n={len(c):,})", opacity=.65, marker_color="#6366f1", nbinsx=40)
        fig.update_layout(barmode="overlay", xaxis_title=column, yaxis_title="Count")
        sub = f"{orig.nunique()} distinct raw values → {cur.nunique()} distinct dates; original non-null {int(orig.notna().sum()):,} → parsed {len(o):,}"
        stats = {"original": {"n": len(o)}, "cleaned": {"n": len(c)}}
    elif k == "numeric":
        o = to_numeric_clean(orig).dropna()
        c = pd.to_numeric(cur, errors="coerce").dropna()
        fig.add_histogram(x=o, name=f"Original (n={len(o):,})", opacity=.55, marker_color="#94a3b8", nbinsx=50)
        fig.add_histogram(x=c, name=f"Cleaned (n={len(c):,})", opacity=.65, marker_color="#6366f1", nbinsx=50)
        fig.update_layout(barmode="overlay", xaxis_title=column, yaxis_title="Count")
        sub = f"mean {o.mean():,.4g} → {c.mean():,.4g} · median {o.median():,.4g} → {c.median():,.4g} · std {o.std():,.4g} → {c.std():,.4g}"
        stats = {"original": {"mean": o.mean(), "median": o.median(), "std": o.std(), "n": len(o)}, "cleaned": {"mean": c.mean(), "median": c.median(), "std": c.std(), "n": len(c)}}
    else:
        ov = orig.dropna().astype(str).value_counts().head(25)
        cv = cur.dropna().astype(str).value_counts().head(25)
        labels = list(dict.fromkeys(list(cv.index) + list(ov.index)))[:30]
        fig.add_bar(x=labels, y=[int(ov.get(l, 0)) for l in labels], name="Original", marker_color="#94a3b8")
        fig.add_bar(x=labels, y=[int(cv.get(l, 0)) for l in labels], name="Cleaned", marker_color="#6366f1")
        fig.update_layout(barmode="group", xaxis_title=column, yaxis_title="Count")
        sub = f"{orig.nunique()} distinct values → {cur.nunique()} distinct values"
        stats = {"original": {"unique": int(orig.nunique())}, "cleaned": {"unique": int(cur.nunique())}}
    fig.update_layout(legend=dict(orientation="h", y=1.12))
    return {"charts": [chart("compare", f"Before vs after: {column}", fig, 400, sub)], "stats": stats}


def outlier_chart(df: pd.DataFrame, column: str, lower, upper) -> dict:
    x = pd.to_numeric(df[column], errors="coerce").dropna()
    fig = go.Figure()
    fig.add_box(x=x, name=column, boxpoints="outliers", marker_color="#6366f1", orientation="h")
    for v, nm in ((lower, "lower bound"), (upper, "upper bound")):
        if v is not None and np.isfinite(v):
            fig.add_vline(x=v, line_dash="dash", line_color="#ef4444", annotation_text=nm)
    fig.update_layout(showlegend=False, yaxis_visible=False)
    return chart("outlier", f"{column}: distribution & detection bounds", fig, 260)
