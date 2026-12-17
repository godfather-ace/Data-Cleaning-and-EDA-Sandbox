"""Exploratory data analysis: univariate, bivariate, correlation, time series and automatic insights.
All charts are Plotly figures (serialised to JSON and rendered by plotly.js in the browser)."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

from .core import cat_like, cols_of, is_id_like, kind_of, kinds, outlier_mask, parse_dates, placeholder_mask

PALETTE = px.colors.qualitative.Set2 + px.colors.qualitative.Pastel
SEQ = "Viridis"
MAX_POINTS = 20_000


# ------------------------------------------------------------------ helpers
def fig_json(fig: go.Figure, height: int | None = None) -> dict:
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    fig.update_layout(template="plotly_white", margin=dict(l=55, r=25, t=55, b=50), colorway=PALETTE,
                      legend=dict(orientation="v"), **({"height": height} if height else {}))
    return json.loads(fig.to_json())


def chart(id_: str, title: str, fig: go.Figure, height: int | None = None, note: str | None = None) -> dict:
    return {"id": id_, "title": title, "figure": fig_json(fig, height), "note": note}


def _fmt(x, d=3) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "n/a"
    ax = abs(x)
    if ax >= 1e6 or (0 < ax < 1e-3):
        return f"{x:.3g}"
    if ax >= 1000:
        return f"{x:,.0f}"
    return f"{x:.{d}g}"


def _pfmt(p) -> str:
    if p is None or np.isnan(p):
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _ins(level: str, title: str, text: str) -> dict:
    return {"level": level, "title": title, "text": text}


def _require(df: pd.DataFrame, *cols) -> None:
    for c in cols:
        if c is None:
            continue
        if c not in df.columns:
            raise ValueError(f"Column '{c}' does not exist (it may have been renamed or dropped).")


def _sample(df: pd.DataFrame, n: int = MAX_POINTS) -> tuple[pd.DataFrame, bool]:
    if len(df) > n:
        return df.sample(n, random_state=1), True
    return df, False


def strength(r: float) -> str:
    a = abs(r)
    return "negligible" if a < .1 else "weak" if a < .3 else "moderate" if a < .5 else "strong" if a < .8 else "very strong"


# ------------------------------------------------------------------ univariate
def univariate(df: pd.DataFrame, col: str, bins: int | None = None, top_n: int = 15) -> dict:
    _require(df, col)
    s = df[col]
    k = kind_of(s)
    n = len(s)
    if n == 0:
        raise ValueError("The current filtered view has no rows.")
    ins, charts, st = [], [], {}
    if k == "numeric":
        x = pd.to_numeric(s, errors="coerce").dropna().astype(float)
        if len(x) < 2:
            raise ValueError(f"'{col}' has fewer than 2 numeric values.")
        q1, q3 = x.quantile(.25), x.quantile(.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((x < lo) | (x > hi)).sum())
        skew = float(x.skew())
        kurt = float(x.kurt()) if len(x) > 3 else float("nan")
        st = {"count": len(x), "missing": int(n - len(x)), "mean": x.mean(), "std": x.std(), "min": x.min(), "q1": q1,
              "median": x.median(), "q3": q3, "max": x.max(), "iqr": iqr, "skew": skew, "kurtosis": kurt,
              "cv": (x.std() / x.mean()) if x.mean() else None, "outliers_iqr": n_out, "unique": int(x.nunique())}
        fig = px.histogram(x.to_frame(col), x=col, nbins=bins or None, marginal="box", opacity=.85)
        fig.update_traces(marker_line_width=.5, marker_line_color="white", selector=dict(type="histogram"))
        fig.update_layout(showlegend=False, bargap=.02, yaxis_title="Count")
        charts.append(chart("hist", f"Distribution of {col}", fig, 460))
        # QQ plot
        samp = x.sample(min(len(x), 2000), random_state=1) if len(x) > 2000 else x
        (osm, osr), (slope, intercept, _r) = stats.probplot(samp, dist="norm")
        qq = go.Figure()
        qq.add_scatter(x=osm, y=osr, mode="markers", name="Sample", marker=dict(opacity=.6))
        qq.add_scatter(x=[osm.min(), osm.max()], y=[slope * osm.min() + intercept, slope * osm.max() + intercept],
                       mode="lines", name="Normal reference", line=dict(dash="dash", color="#ef4444"))
        qq.update_layout(xaxis_title="Theoretical quantiles", yaxis_title="Sample quantiles")
        charts.append(chart("qq", "Normal Q-Q plot", qq, 380,
                            "Points hugging the dashed line suggest a normal distribution; curvature means skew, flared ends mean heavy tails."))
        # insights
        d = "right-skewed (a few large values pull the mean above the median)" if skew > .5 else \
            "left-skewed (a few small values pull the mean below the median)" if skew < -.5 else "roughly symmetric"
        ins.append(_ins("info", "Shape", f"{col} is {d}: mean {_fmt(x.mean())} vs median {_fmt(x.median())}, skewness {skew:.2f}."))
        if abs(skew) > 1 and x.min() > 0:
            ins.append(_ins("tip", "Transformation tip", "Strong skew with all-positive values - a log transform (Cleaning → Transform) will usually make this closer to normal."))
        elif abs(skew) > 1:
            ins.append(_ins("tip", "Transformation tip", "Strong skew - consider a Yeo-Johnson or robust-scaling transform before modelling."))
        if n_out:
            ins.append(_ins("warn", "Outliers", f"{n_out:,} value(s) ({n_out / len(x):.1%}) lie outside the IQR fences [{_fmt(lo)}, {_fmt(hi)}]. Check whether they are errors or genuine extremes."))
        else:
            ins.append(_ins("good", "Outliers", "No values fall outside the 1.5×IQR fences."))
        if 8 <= len(x) <= 5000:
            try:
                stat, p = stats.shapiro(x) if len(x) < 5000 else stats.normaltest(x)
                ins.append(_ins("info", "Normality test", f"Shapiro-Wilk / D'Agostino test p-value {_pfmt(p)} → " +
                                ("the data are consistent with a normal distribution." if p >= .05 else "the data deviate significantly from a normal distribution.")))
            except Exception:
                pass
        elif len(x) > 5000:
            stat, p = stats.normaltest(x)
            ins.append(_ins("info", "Normality test", f"D'Agostino K² test p-value {_pfmt(p)} → " +
                            ("consistent with normality." if p >= .05 else "significant deviation from normality (very large samples flag small departures).")))
        if st["cv"] is not None and abs(st["cv"]) > 1:
            ins.append(_ins("info", "Variability", f"Coefficient of variation is {abs(st['cv']):.2f} (>1): the spread is larger than the mean."))
        z = int((x == 0).sum())
        if z / len(x) > .1:
            ins.append(_ins("warn", "Many zeros", f"{z / len(x):.0%} of values are exactly 0 - confirm whether zero means 'none' or 'missing'."))
        if st["missing"]:
            ins.append(_ins("warn", "Missing", f"{st['missing']:,} value(s) ({st['missing'] / n:.1%}) are missing and excluded from these statistics."))
    elif k in ("categorical", "boolean", "text"):
        vc = s.dropna().astype(str).value_counts()
        tot = int(vc.sum())
        if tot == 0:
            raise ValueError(f"'{col}' has no non-missing values.")
        top = vc.head(top_n)
        p = vc / tot
        ent = float(-(p * np.log2(p)).sum() / np.log2(len(p))) if len(p) > 1 else 0.0
        st = {"count": tot, "missing": int(n - tot), "unique": int(len(vc)), "mode": vc.index[0], "mode_freq": int(vc.iloc[0]),
              "mode_pct": float(p.iloc[0] * 100), "balance_entropy": ent}
        pdf = pd.DataFrame({col: top.index, "count": top.values, "pct": (top.values / tot * 100).round(2)})
        fig = px.bar(pdf.iloc[::-1], x="count", y=col, orientation="h", text="pct", color="count", color_continuous_scale=SEQ)
        fig.update_traces(texttemplate="%{text}%", textposition="outside", cliponaxis=False)
        fig.update_layout(coloraxis_showscale=False, yaxis_type="category", xaxis_title="Count", yaxis_title="")
        charts.append(chart("bar", f"Top {len(top)} values of {col}", fig, max(340, 28 * len(top) + 120)))
        if len(vc) <= 12:
            pie = px.pie(pdf, names=col, values="count", hole=.45)
            pie.update_traces(textinfo="percent+label")
            pie.update_layout(showlegend=False)
            charts.append(chart("pie", "Share of total", pie, 380))
        ins.append(_ins("info", "Dominant value", f"'{vc.index[0]}' is the most common value ({p.iloc[0]:.1%} of non-missing rows) out of {len(vc):,} distinct value(s)."))
        if len(vc) == 2 and p.iloc[0] > .8:
            ins.append(_ins("warn", "Class imbalance", f"The split is {p.iloc[0]:.0%} / {p.iloc[1]:.0%}. Accuracy alone would be misleading in a model on this variable - use precision/recall or resampling."))
        elif ent < .5 and len(vc) > 2:
            ins.append(_ins("warn", "Concentrated", f"Distribution is concentrated (normalised entropy {ent:.2f}); a few categories dominate."))
        rare = int((p < .01).sum())
        if rare >= 3:
            ins.append(_ins("tip", "Rare levels", f"{rare} level(s) each cover <1% of rows - consider grouping them as 'Other' (Cleaning → Categories)."))
        if len(vc) > 50 and len(vc) / tot > .5:
            ins.append(_ins("info", "High cardinality", "Almost every row has a unique value - this looks like an identifier or free text rather than a category."))
        if st["missing"]:
            ins.append(_ins("warn", "Missing", f"{st['missing']:,} value(s) ({st['missing'] / n:.1%}) are missing."))
    elif k == "datetime":
        d = s.dropna()
        st = {"count": len(d), "missing": int(n - len(d)), "min": d.min(), "max": d.max(), "span_days": int((d.max() - d.min()).days)}
        by = d.dt.to_period("M").value_counts().sort_index()
        fig = px.bar(x=by.index.astype(str), y=by.values, labels={"x": "Month", "y": "Records"})
        charts.append(chart("dates", f"Records per month ({col})", fig, 380))
        ins.append(_ins("info", "Coverage", f"{col} spans {st['span_days']:,} days from {d.min():%Y-%m-%d} to {d.max():%Y-%m-%d}. Use the Time series tab to analyse trends."))
    return {"column": col, "kind": k, "stats": st, "charts": charts, "insights": ins}


# ------------------------------------------------------------------ bivariate
def bivariate(df: pd.DataFrame, x: str, y: str, color: str | None = None, trend: bool = True) -> dict:
    _require(df, x, y, color)
    if x == y:
        raise ValueError("Choose two different columns.")
    kx, ky = kind_of(df[x]), kind_of(df[y])
    if "datetime" in (kx, ky):
        raise ValueError("For date columns use the Time series tab.")
    ins, charts, st = [], [], {}
    kx = "numeric" if kx == "numeric" else "cat"
    ky = "numeric" if ky == "numeric" else "cat"
    cc = color if color and color in df.columns and kind_of(df[color]) in ("categorical", "boolean") else None
    if kx == "numeric" and ky == "numeric":
        d = df[[x, y] + ([cc] if cc else [])].copy()
        d[x], d[y] = pd.to_numeric(d[x], errors="coerce"), pd.to_numeric(d[y], errors="coerce")
        if cc:
            d[cc] = d[cc].astype(str)
        d = d.dropna(subset=[x, y])
        if len(d) < 3:
            raise ValueError("Not enough complete rows for this pair.")
        r, pr = stats.pearsonr(d[x], d[y]) if d[x].nunique() > 1 and d[y].nunique() > 1 else (np.nan, np.nan)
        rho, ps = stats.spearmanr(d[x], d[y])
        lr = stats.linregress(d[x], d[y]) if d[x].nunique() > 1 else None
        st = {"n": len(d), "pearson_r": r, "pearson_p": pr, "spearman_rho": rho, "spearman_p": ps,
              "r_squared": (lr.rvalue ** 2) if lr else None, "slope": lr.slope if lr else None, "intercept": lr.intercept if lr else None}
        ds, sampled = _sample(d)
        fig = px.scatter(ds, x=x, y=y, color=cc, opacity=.6)
        if trend and lr:
            xs = np.array([d[x].min(), d[x].max()])
            fig.add_trace(go.Scatter(x=xs, y=lr.slope * xs + lr.intercept, mode="lines", name=f"OLS fit (r={r:.2f})",
                                     line=dict(color="#ef4444", width=3)))
        charts.append(chart("scatter", f"{y} vs {x}", fig, 560, f"Showing a random sample of {MAX_POINTS:,} points; statistics use all {len(d):,}." if sampled else None))
        dens = px.density_heatmap(d, x=x, y=y, nbinsx=40, nbinsy=40, color_continuous_scale="Turbo")
        charts.append(chart("density", "Density heatmap (where the points concentrate)", dens, 400))
        ins.append(_ins("info", "Linear relationship (Pearson)", f"r = {_fmt(r)} → a **{strength(r)} {'positive' if r > 0 else 'negative'}** linear relationship (p {_pfmt(pr)}, n = {len(d):,}). {x} explains {st['r_squared'] * 100:.1f}% of the variance in {y}." if lr and not np.isnan(r) else "Pearson r is undefined (a column is constant)."))
        if lr and not np.isnan(r):
            ins.append(_ins("info", "Effect size", f"On average, a 1-unit increase in {x} is associated with a {_fmt(lr.slope)} {'increase' if lr.slope > 0 else 'decrease'} in {y}."))
        if not np.isnan(r) and abs(rho - r) > .15:
            ins.append(_ins("warn", "Non-linearity / outliers", f"Spearman ρ = {rho:.2f} differs from Pearson r = {r:.2f}: the relationship is monotonic but not linear, or outliers are distorting r. Inspect the scatter plot."))
        if not np.isnan(pr) and pr >= .05:
            ins.append(_ins("warn", "Significance", "The linear association is not statistically significant at the 5% level."))
        ins.append(_ins("tip", "Reminder", "Correlation does not prove causation - a confounder or reverse causality may explain the pattern."))
    elif kx == "cat" and ky == "cat":
        d = df[[x, y]].dropna().astype(str)
        tx, ty = d[x].value_counts().head(15).index, d[y].value_counts().head(15).index
        d = d[d[x].isin(tx) & d[y].isin(ty)]
        if len(d) < 5:
            raise ValueError("Not enough complete rows for this pair.")
        ct = pd.crosstab(d[x], d[y])
        chi2, p, dof, _ = stats.chi2_contingency(ct) if min(ct.shape) > 1 else (np.nan, np.nan, 0, None)
        n = ct.values.sum()
        v = math.sqrt(chi2 / (n * (min(ct.shape) - 1))) if min(ct.shape) > 1 else np.nan
        st = {"n": int(n), "chi2": chi2, "dof": dof, "p_value": p, "cramers_v": v}
        bar = px.histogram(d, x=x, color=y, barmode="group", category_orders={x: list(tx)})
        bar.update_layout(yaxis_title="Count")
        charts.append(chart("grouped", f"{x} by {y}", bar, 440))
        rowpct = (ct.div(ct.sum(axis=1), axis=0) * 100).round(1)
        hm = px.imshow(rowpct, text_auto=".1f", color_continuous_scale="Blues", aspect="auto", labels=dict(color="% of row"))
        charts.append(chart("heat", f"Row % of {y} within each {x}", hm, 440))
        if not np.isnan(v):
            ins.append(_ins("info", "Association (chi-square)", f"χ²({dof}) = {_fmt(chi2)}, p {_pfmt(p)}; Cramér's V = {v:.2f} → a **{ 'negligible' if v < .1 else 'weak' if v < .3 else 'moderate' if v < .5 else 'strong'}** association between {x} and {y}."))
            ins.append(_ins("good" if p < .05 else "warn", "Significance", "The categories are statistically dependent." if p < .05 else "No significant dependence detected at the 5% level."))
            diff = (rowpct.max(axis=0) - rowpct.min(axis=0)).sort_values(ascending=False)
            if len(diff):
                c0 = diff.index[0]
                ins.append(_ins("info", "Biggest contrast", f"For {y} = '{c0}', the share ranges from {rowpct[c0].min():.1f}% ('{rowpct[c0].idxmin()}') to {rowpct[c0].max():.1f}% ('{rowpct[c0].idxmax()}') across {x}."))
    else:
        cat, num = (x, y) if kx == "cat" else (y, x)
        d = df[[cat, num]].copy()
        d[num] = pd.to_numeric(d[num], errors="coerce")
        d = d.dropna()
        d[cat] = d[cat].astype(str)
        top = d[cat].value_counts().head(15).index
        d = d[d[cat].isin(top)]
        if len(d) < 5:
            raise ValueError("Not enough complete rows for this pair.")
        g = d.groupby(cat)[num].agg(["count", "mean", "median", "std", "min", "max"]).sort_values("mean", ascending=False)
        groups = [v[num].values for _, v in d.groupby(cat) if len(v) > 1]
        st = {"n": len(d), "groups": g.reset_index().to_dict(orient="records")}
        if len(groups) >= 2:
            f, pa = stats.f_oneway(*groups)
            h, pk = stats.kruskal(*groups)
            ssb = sum(len(v) * (v.mean() - d[num].mean()) ** 2 for v in groups)
            sst = ((d[num] - d[num].mean()) ** 2).sum()
            eta = ssb / sst if sst else float("nan")
            st.update({"anova_f": f, "anova_p": pa, "kruskal_p": pk, "eta_squared": eta})
        order = list(g.index)
        fig = px.box(d, x=cat, y=num, color=cat, category_orders={cat: order}, points="outliers")
        fig.update_layout(showlegend=False)
        charts.append(chart("box", f"{num} by {cat} (box plot)", fig, 460))
        fig2 = px.violin(d, x=cat, y=num, color=cat, box=True, category_orders={cat: order})
        fig2.update_layout(showlegend=False)
        charts.append(chart("violin", f"{num} by {cat} (violin)", fig2, 460))
        gm = d.groupby(cat)[num].agg(["mean", "sem"]).loc[order].reset_index()
        bar = px.bar(gm, x=cat, y="mean", error_y=gm["sem"] * 1.96, color="mean", color_continuous_scale=SEQ)
        bar.update_layout(coloraxis_showscale=False, yaxis_title=f"Mean {num} (95% CI)")
        charts.append(chart("means", f"Mean {num} per {cat} with 95% confidence interval", bar, 420))
        hi, lo_ = g.iloc[0], g.iloc[-1]
        ins.append(_ins("info", "Group means", f"'{g.index[0]}' has the highest average {num} ({_fmt(hi['mean'])}) and '{g.index[-1]}' the lowest ({_fmt(lo_['mean'])}) - a {(hi['mean'] / lo_['mean'] if lo_['mean'] else float('nan')):.1f}× gap." if lo_['mean'] else f"'{g.index[0]}' has the highest average {num} ({_fmt(hi['mean'])})."))
        if "anova_p" in st:
            sig = st["anova_p"] < .05
            ins.append(_ins("good" if sig else "warn", "ANOVA / Kruskal-Wallis",
                            f"ANOVA F = {_fmt(st['anova_f'])}, p {_pfmt(st['anova_p'])}; Kruskal-Wallis p {_pfmt(st['kruskal_p'])}. " +
                            ("At least one group mean differs significantly." if sig else "No significant difference between groups at the 5% level.") +
                            f" Effect size η² = {st['eta_squared']:.3f} ({'small' if st['eta_squared'] < .06 else 'medium' if st['eta_squared'] < .14 else 'large'})."))
        if (g["count"] < 10).any():
            ins.append(_ins("warn", "Small groups", f"{int((g['count'] < 10).sum())} group(s) have fewer than 10 observations - treat their means cautiously."))
    return {"x": x, "y": y, "kind": f"{kx}-{ky}", "stats": st, "charts": charts, "insights": ins}


# ------------------------------------------------------------------ correlation
def correlation(df: pd.DataFrame, method: str = "pearson", cols: list[str] | None = None, target: str | None = None,
                threshold: float = .7) -> dict:
    num = [c for c in (cols or cols_of(df, "numeric")) if c in df.columns and kind_of(df[c]) == "numeric"]
    num = [c for c in num if df[c].nunique(dropna=True) > 1 and not is_id_like(c, df[c])]
    if len(num) < 2:
        raise ValueError("At least two non-constant numeric columns are needed for correlation analysis.")
    method = method if method in ("pearson", "spearman", "kendall") else "pearson"
    d = df[num].apply(pd.to_numeric, errors="coerce")
    corr = d.corr(method=method)
    fig = px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto",
                    text_auto=".2f" if len(num) <= 18 else False, labels=dict(color="r"))
    fig.update_xaxes(side="bottom", tickangle=-40)
    charts = [chart("heatmap", f"{method.title()} correlation matrix", fig, max(480, 34 * len(num) + 160))]
    pairs = []
    for i in range(len(num)):
        for j in range(i + 1, len(num)):
            a, b = num[i], num[j]
            sub = d[[a, b]].dropna()
            r = corr.loc[a, b]
            if len(sub) > 3 and not np.isnan(r):
                p = stats.pearsonr(sub[a], sub[b])[1] if method == "pearson" else (stats.spearmanr(sub[a], sub[b])[1] if method == "spearman" else stats.kendalltau(sub[a], sub[b])[1])
                pairs.append({"a": a, "b": b, "r": r, "abs_r": abs(r), "p": p, "n": len(sub), "strength": strength(r)})
    pairs.sort(key=lambda t: -t["abs_r"])
    ins = []
    if pairs:
        t = pairs[0]
        ins.append(_ins("info", "Strongest relationship", f"{t['a']} and {t['b']} have the strongest correlation (r = {t['r']:.2f}, {t['strength']} {'positive' if t['r'] > 0 else 'negative'}, n = {t['n']:,})."))
        neg = [p for p in pairs if p["r"] < 0]
        if neg:
            t = neg[0]
            ins.append(_ins("info", "Strongest negative", f"{t['a']} ↔ {t['b']}: r = {t['r']:.2f} (as one rises the other tends to fall)."))
        high = [p for p in pairs if p["abs_r"] >= threshold]
        if high:
            ins.append(_ins("warn", "Multicollinearity risk", f"{len(high)} pair(s) exceed |r| ≥ {threshold}: " + "; ".join(f"{p['a']}–{p['b']} ({p['r']:.2f})" for p in high[:5]) +
                            ". Redundant predictors can destabilise regression models - consider dropping one of each pair."))
        else:
            ins.append(_ins("good", "No severe multicollinearity", f"No pair exceeds |r| ≥ {threshold}."))
        if all(p["abs_r"] < .2 for p in pairs):
            ins.append(_ins("info", "Weak linear structure", "All pairwise correlations are weak; relationships, if any, may be non-linear or categorical."))
    if method == "pearson":
        ins.append(_ins("tip", "Method", "Pearson r measures *linear* association and is sensitive to outliers. Treat outliers first, or switch to Spearman for monotonic relationships."))
    tcorr = None
    if target and target in corr.columns:
        s = corr[target].drop(target).sort_values()
        tcorr = [{"column": k, "r": v} for k, v in s.items()]
        tdf = pd.DataFrame({"column": s.index, "r": s.values})
        bar = px.bar(tdf, x="r", y="column", orientation="h", color="r", color_continuous_scale="RdBu_r", range_color=[-1, 1])
        bar.update_layout(coloraxis_showscale=False, xaxis_title=f"Correlation with {target}", yaxis_title="")
        charts.append(chart("target", f"Correlation with {target}", bar, max(340, 26 * len(s) + 120)))
        tops = s.reindex(s.abs().sort_values(ascending=False).index).head(3)
        ins.append(_ins("info", f"Drivers of {target}", "Most correlated: " + ", ".join(f"{k} ({v:.2f})" for k, v in tops.items()) + "."))
    return {"method": method, "columns": num, "matrix": corr.round(4).fillna(0).values.tolist(), "pairs": pairs[:40],
            "target": tcorr, "charts": charts, "insights": ins}


# ------------------------------------------------------------------ time series
_FREQ_NEW = tuple(int(v) for v in pd.__version__.split(".")[:2]) >= (2, 2)
_FREQ = {"D": "D", "W": "W", "M": "ME" if _FREQ_NEW else "M", "Q": "QE" if _FREQ_NEW else "Q", "Y": "YE" if _FREQ_NEW else "A"}
_FREQ_UNIT = {"D": "day", "W": "week", "M": "month", "Q": "quarter", "Y": "year"}
_FREQ_NAME = {"D": "daily", "W": "weekly", "M": "monthly", "Q": "quarterly", "Y": "yearly"}


def datetime_candidates(df: pd.DataFrame) -> list[str]:
    return cols_of(df, "datetime")


def timeseries(df: pd.DataFrame, date: str, value: str | None = None, agg: str = "sum", freq: str = "auto",
               group: str | None = None, window: int = 3) -> dict:
    _require(df, date, value, group)
    if kind_of(df[date]) != "datetime":
        raise ValueError(f"'{date}' is not a datetime column. Convert it first (Cleaning → Types & text → datetime).")
    value = value or None
    d = df[[date] + ([value] if value else []) + ([group] if group else [])].dropna(subset=[date]).copy()
    if len(d) < 3:
        raise ValueError("Not enough dated rows.")
    if value:
        d[value] = pd.to_numeric(d[value], errors="coerce")
    span = (d[date].max() - d[date].min()).days
    if freq == "auto" or freq not in _FREQ:
        freq = "D" if span <= 90 else "W" if span <= 540 else "M" if span <= 365 * 8 else "Q"
    agg = agg if agg in ("sum", "mean", "median", "min", "max", "count") else "sum"
    if not value:
        agg = "count"
    window = max(1, int(window or 1))

    def resample(frame: pd.DataFrame) -> pd.Series:
        r = frame.set_index(date)
        if value is None or agg == "count":
            return r.resample(_FREQ[freq]).size().astype(float)
        return getattr(r[value].resample(_FREQ[freq]), agg)()

    def resample_m(frame: pd.DataFrame) -> pd.Series:
        r = frame.set_index(date)
        if value is None or agg == "count":
            return r.resample(_FREQ["M"]).size().astype(float)
        return getattr(r[value].resample(_FREQ["M"]), agg)()

    ylabel = f"{agg} of {value}" if value else "Number of records"
    charts, ins, st = [], [], {}
    ts = resample(d)
    if len(ts) < 3:
        raise ValueError("Fewer than 3 periods at this frequency - choose a finer frequency.")
    if group:
        top = d[group].astype(str).value_counts().head(6).index
        fig = go.Figure()
        for g in top:
            gs = resample(d[d[group].astype(str) == g])
            fig.add_scatter(x=gs.index, y=gs.values, mode="lines+markers", name=str(g), marker=dict(size=4))
        fig.update_layout(xaxis_title=date, yaxis_title=ylabel, hovermode="x unified")
        charts.append(chart("line", f"{ylabel} by {group} ({_FREQ_NAME[freq]})", fig, 480))
    else:
        roll = ts.rolling(window, min_periods=1).mean()
        fig = go.Figure()
        fig.add_scatter(x=ts.index, y=ts.values, mode="lines+markers", name=_FREQ_NAME[freq].title(), marker=dict(size=5), line=dict(width=2))
        if window > 1:
            fig.add_scatter(x=roll.index, y=roll.values, mode="lines", name=f"{window}-period moving avg", line=dict(color="#ef4444", width=3, dash="dot"))
        fig.update_layout(xaxis_title=date, yaxis_title=ylabel, hovermode="x unified")
        fig.update_xaxes(rangeslider_visible=True)
        charts.append(chart("line", f"{ylabel} ({_FREQ_NAME[freq]})", fig, 520))
    # growth
    pct = ts.pct_change().replace([np.inf, -np.inf], np.nan) * 100
    gfig = px.bar(x=pct.index, y=pct.values, labels={"x": date, "y": "% change vs previous period"})
    gfig.update_traces(marker_color=np.where(pct.fillna(0) >= 0, "#22c55e", "#ef4444"))
    charts.append(chart("growth", "Period-over-period change (%)", gfig, 340))
    # seasonality (needs at least ~1 year of data)
    if span >= 400:
        mser = resample_m(d)
        mm = mser.groupby(mser.index.month).mean()
        sf = px.bar(x=[pd.Timestamp(2000, int(i), 1).strftime("%b") for i in mm.index], y=mm.values,
                    labels={"x": "Month of year", "y": f"Average monthly {ylabel}"}, color=mm.values, color_continuous_scale=SEQ)
        sf.update_layout(coloraxis_showscale=False)
        charts.append(chart("season", "Seasonality - average by calendar month", sf, 340))
        seas_idx = mm.max() / mm.mean() if mm.mean() else 0
        if seas_idx > 1.25:
            ins.append(_ins("info", "Seasonality", f"{pd.Timestamp(2000, int(mm.idxmax()), 1):%B} is the seasonal peak, {seas_idx:.2f}× the average month; {pd.Timestamp(2000, int(mm.idxmin()), 1):%B} is the low point."))
    if d[date].dt.normalize().nunique() > 14:
        if value and agg != "count":
            dow = d.groupby(d[date].dt.dayofweek)[value].agg(agg)
        else:
            dow = d.groupby(d[date].dt.dayofweek).size()
        if len(dow) == 7:
            names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
            dfig = px.bar(x=[names[i] for i in dow.index], y=dow.values, labels={"x": "Day of week", "y": ylabel})
            charts.append(chart("dow", "Day-of-week pattern", dfig, 320))
    # stats / insights
    y = ts.values.astype(float)
    xs = np.arange(len(y))
    ok = ~np.isnan(y)
    lr = stats.linregress(xs[ok], y[ok]) if ok.sum() > 2 else None
    first, last = (y[ok][0], y[ok][-1]) if ok.any() else (np.nan, np.nan)
    st = {"frequency": freq, "periods": len(ts), "start": ts.index.min(), "end": ts.index.max(), "mean": np.nanmean(y), "std": np.nanstd(y),
          "peak_period": ts.idxmax(), "peak_value": np.nanmax(y), "trough_period": ts.idxmin(), "trough_value": np.nanmin(y),
          "slope_per_period": lr.slope if lr else None, "trend_r2": lr.rvalue ** 2 if lr else None, "trend_p": lr.pvalue if lr else None}
    if lr:
        direction = "upward" if lr.slope > 0 else "downward"
        sig = lr.pvalue < .05 and lr.rvalue ** 2 > .1
        ins.append(_ins("good" if sig else "info", "Trend",
                        (f"A significant {direction} trend: about {_fmt(abs(lr.slope))} per {_FREQ_UNIT[freq]} (R² = {lr.rvalue ** 2:.2f}, p {_pfmt(lr.pvalue)})."
                         if sig else f"No clear linear trend (R² = {lr.rvalue ** 2:.2f}, p {_pfmt(lr.pvalue)}); the series fluctuates around its average.")))
    if first and not np.isnan(first) and first != 0:
        ins.append(_ins("info", "Overall change", f"From the first to the last period the series moved {((last / first) - 1) * 100:+.1f}% ({_fmt(first)} → {_fmt(last)}). The last period may be partial - interpret it carefully."))
    pk, tr = pd.Timestamp(st["peak_period"]), pd.Timestamp(st["trough_period"])
    pf = "%d %b %Y" if freq in ("D", "W") else "%b %Y"
    ins.append(_ins("info", "Peak and low", f"Highest {_FREQ_NAME[freq]} value: {_fmt(st['peak_value'])} ({pk.strftime(pf)}); lowest: {_fmt(st['trough_value'])} ({tr.strftime(pf)})."))
    if len(y) > 6:
        ac = pd.Series(y).autocorr(1)
        if not np.isnan(ac):
            ins.append(_ins("info", "Persistence", f"Lag-1 autocorrelation is {ac:.2f} - " + ("values depend strongly on the previous period (smooth, trending series)." if ac > .6 else "values change fairly independently from one period to the next." if abs(ac) < .3 else "a moderate carry-over from the previous period.")))
    cv = np.nanstd(y) / np.nanmean(y) if np.nanmean(y) else np.nan
    if not np.isnan(cv) and cv > .5:
        ins.append(_ins("warn", "Volatility", f"High variability (coefficient of variation {cv:.2f}); consider smoothing or checking for anomalies."))
    empty = int((ts == 0).sum()) if agg in ("count", "sum") else int(ts.isna().sum())
    if empty:
        ins.append(_ins("warn", "Gaps", f"{empty} period(s) have no data - gaps can distort moving averages and trend estimates."))
    return {"date": date, "value": value, "agg": agg, "freq": freq, "stats": st, "charts": charts, "insights": ins}


# ------------------------------------------------------------------ automatic insights
def auto_insights(df: pd.DataFrame) -> dict:
    n, m = df.shape
    k = kinds(df)
    out: list[dict] = []
    num = [c for c in df.columns if k[c] == "numeric" and not is_id_like(c, df[c])]
    cats = [c for c in df.columns if k[c] in ("categorical", "boolean")]
    dts = [c for c in df.columns if k[c] == "datetime"]
    out.append(_ins("info", "Dataset", f"{n:,} rows × {m} columns: {len(num)} numeric, {len(cats)} categorical, {len(dts)} datetime, {sum(v == 'text' for v in k.values())} free-text/ID."))
    miss = df.isna().mean() * 100
    mm = miss[miss > 0].sort_values(ascending=False)
    if len(mm):
        out.append(_ins("warn", "Missing data", f"{len(mm)} column(s) have missing values; worst: " + ", ".join(f"{c} ({v:.1f}%)" for c, v in mm.head(3).items()) + "."))
    else:
        out.append(_ins("good", "Complete", "There are no missing values in the current dataset."))
    dup = int(df.duplicated().sum())
    if dup:
        out.append(_ins("warn", "Duplicates", f"{dup:,} exact duplicate rows ({dup / n:.1%})."))
    skewed = []
    for c in num:
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(x) > 20 and x.nunique() > 8:
            sk = x.skew()
            if abs(sk) > 1:
                skewed.append((c, sk))
    if skewed:
        out.append(_ins("tip", "Skewed variables", ", ".join(f"{c} ({s:+.1f})" for c, s in sorted(skewed, key=lambda t: -abs(t[1]))[:5]) + " are strongly skewed; consider log / Yeo-Johnson transforms."))
    out_cols = []
    for c in num:
        x = pd.to_numeric(df[c], errors="coerce")
        if x.nunique() > 8:
            cnt = int(outlier_mask(x).sum())
            if cnt:
                out_cols.append((c, cnt))
    if out_cols:
        out.append(_ins("warn", "Outliers", ", ".join(f"{c} ({k_})" for c, k_ in sorted(out_cols, key=lambda t: -t[1])[:5]) + " contain IQR outliers."))
    if len(num) >= 2:
        try:
            cr = correlation(df, "pearson")
            if cr["pairs"]:
                p = cr["pairs"][0]
                out.append(_ins("info", "Top correlation", f"{p['a']} ↔ {p['b']} (r = {p['r']:.2f}, {p['strength']})."))
            high = [p for p in cr["pairs"] if p["abs_r"] >= .8]
            if high:
                out.append(_ins("warn", "Redundant features", f"{len(high)} pair(s) with |r| ≥ 0.8, e.g. {high[0]['a']} & {high[0]['b']}."))
        except Exception:
            pass
    for c in cats:
        vc = df[c].dropna().astype(str).value_counts(normalize=True)
        if len(vc) == 2 and vc.iloc[0] > .8:
            out.append(_ins("warn", "Imbalanced binary", f"'{c}' is imbalanced ({vc.iloc[0]:.0%} / {vc.iloc[1]:.0%}) - important if it is a modelling target."))
        elif len(vc) > 1 and vc.iloc[0] > .9:
            out.append(_ins("info", "Near-constant", f"'{c}' is dominated by '{vc.index[0]}' ({vc.iloc[0]:.0%})."))
    # binary target associations
    targets = [c for c in cats if df[c].nunique() == 2 or (k[c] == "numeric" and df[c].nunique() == 2)]
    targets += [c for c in df.columns if k[c] == "numeric" and df[c].dropna().nunique() == 2 and c not in targets]
    for t in targets[:1]:
        yb = pd.to_numeric(df[t].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0, "y": 1, "n": 0, "true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}), errors="coerce")
        if yb.nunique() == 2:
            rs = []
            for c in num:
                if c == t:
                    continue
                sub = pd.concat([pd.to_numeric(df[c], errors="coerce"), yb], axis=1).dropna()
                if len(sub) > 30 and sub.iloc[:, 0].nunique() > 5:
                    r = np.corrcoef(sub.iloc[:, 0], sub.iloc[:, 1])[0, 1]
                    if not np.isnan(r):
                        rs.append((c, r))
            rs.sort(key=lambda t_: -abs(t_[1]))
            if rs:
                out.append(_ins("info", f"Drivers of '{t}'", f"Binary column '{t}' ({yb.mean():.1%} positive). Most associated numeric features: " + ", ".join(f"{c} (r={r:+.2f})" for c, r in rs[:3]) + "."))
    for c in dts[:1]:
        d = df[c].dropna()
        if len(d):
            out.append(_ins("info", "Time coverage", f"'{c}' covers {d.min():%Y-%m-%d} → {d.max():%Y-%m-%d} ({(d.max() - d.min()).days:,} days) - open the Time series tab."))
    obj_like = [c for c in df.columns if df[c].dtype == object and k[c] in ("categorical", "text")]
    phs = [(c, int(placeholder_mask(df[c]).sum())) for c in obj_like]
    phs = [t for t in phs if t[1]]
    if phs:
        out.append(_ins("warn", "Hidden missing values", "Placeholder text such as 'N/A' or '?' found in " + ", ".join(f"{c} ({k_})" for c, k_ in phs[:4]) + "."))
    hc = [c for c in df.columns if k[c] == "text" and df[c].nunique() > .9 * max(df[c].notna().sum(), 1)]
    if hc:
        out.append(_ins("info", "Identifier-like columns", ", ".join(hc[:4]) + " appear unique per row (IDs / free text); exclude them from modelling."))
    return {"insights": out}
