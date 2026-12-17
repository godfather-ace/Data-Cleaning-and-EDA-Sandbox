"""Data overview, descriptive statistics, data-quality detection and the 3-D 'data cube' payload."""
from __future__ import annotations

import difflib
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from .core import (PLACEHOLDERS, is_id_like, jsonable, kind_of, kinds, outlier_mask, parse_dates,
                   placeholder_mask, records, to_numeric_clean)


# ------------------------------------------------------------------ overview
def overview(df: pd.DataFrame) -> dict:
    k = kinds(df)
    n, m = df.shape
    miss = int(df.isna().sum().sum())
    ph = sum(int(placeholder_mask(df[c]).sum()) for c in df.columns if df[c].dtype == object)
    cols = []
    for c in df.columns:
        s = df[c]
        nn = s.dropna()
        try:
            uniq = int(nn.nunique())
        except TypeError:
            uniq = -1
        cols.append({
            "name": c, "dtype": str(s.dtype), "kind": k[c],
            "non_null": int(len(nn)), "missing": int(n - len(nn)),
            "missing_pct": float((n - len(nn)) / n * 100) if n else 0.0,
            "placeholders": int(placeholder_mask(s).sum()) if s.dtype == object else 0,
            "unique": uniq,
            "samples": nn.head(300).astype(str).unique()[:4].tolist(),
        })
    return {
        "rows": n, "cols": m,
        "memory_mb": float(df.memory_usage(deep=True).sum() / 1_048_576),
        "missing_cells": miss, "missing_pct": float(miss / (n * m) * 100) if n * m else 0.0,
        "placeholder_cells": ph,
        "duplicate_rows": int(df.duplicated().sum()) if n else 0,
        "n_numeric": sum(v == "numeric" for v in k.values()),
        "n_categorical": sum(v in ("categorical", "boolean") for v in k.values()),
        "n_datetime": sum(v == "datetime" for v in k.values()),
        "n_text": sum(v == "text" for v in k.values()),
        "columns": cols,
    }


def data_page(df: pd.DataFrame, page=1, size=25, sort=None, asc=True, q="") -> dict:
    d = df
    if q:
        mask = pd.Series(False, index=d.index)
        for c in d.columns:
            mask |= d[c].astype(str).str.contains(q, case=False, regex=False, na=False)
        d = d[mask]
    if sort and sort in d.columns:
        d = d.sort_values(sort, ascending=asc, kind="mergesort", na_position="last")
    total = len(d)
    size = max(5, min(int(size), 200))
    pages = max(1, -(-total // size))
    page = max(1, min(int(page), pages))
    chunk = d.iloc[(page - 1) * size: page * size]
    rows = records(chunk)
    for r, i in zip(rows, chunk.index):
        r["__idx"] = int(i)
    return {"total": total, "page": page, "pages": pages, "size": size,
            "columns": list(df.columns), "rows": rows}


# ------------------------------------------------------------------ describe
def describe(df: pd.DataFrame) -> dict:
    k = kinds(df)
    n = len(df)
    num_rows, cat_rows, dt_rows, txt_rows = [], [], [], []
    for c in df.columns:
        s = df[c]
        nn = s.dropna()
        base = {"column": c, "count": int(len(nn)), "missing": int(n - len(nn)),
                "missing_pct": float((n - len(nn)) / n * 100) if n else 0.0}
        if k[c] == "numeric":
            x = pd.to_numeric(nn, errors="coerce").astype(float)
            if len(x) == 0:
                continue
            q1, q3 = x.quantile(.25), x.quantile(.75)
            iqr = q3 - q1
            num_rows.append({**base, "mean": x.mean(), "std": x.std(), "min": x.min(), "q1": q1,
                             "median": x.median(), "q3": q3, "max": x.max(),
                             "skew": x.skew() if len(x) > 2 else None,
                             "kurtosis": x.kurt() if len(x) > 3 else None,
                             "zeros": int((x == 0).sum()),
                             "outliers_iqr": int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum()),
                             "unique": int(x.nunique())})
        elif k[c] in ("categorical", "boolean"):
            vc = nn.astype(str).value_counts()
            top = [{"value": v, "count": int(cnt), "pct": float(cnt / max(len(nn), 1) * 100)} for v, cnt in vc.head(5).items()]
            p = vc / vc.sum() if len(vc) else vc
            ent = float(-(p * np.log2(p)).sum() / np.log2(len(p))) if len(p) > 1 else 0.0
            cat_rows.append({**base, "unique": int(len(vc)), "top": top[0]["value"] if top else None,
                             "freq": top[0]["count"] if top else 0,
                             "top_pct": top[0]["pct"] if top else 0, "balance": ent, "top_values": top})
        elif k[c] == "datetime":
            if len(nn):
                dt_rows.append({**base, "min": nn.min(), "max": nn.max(), "span_days": int((nn.max() - nn.min()).days),
                                "unique": int(nn.nunique())})
        else:
            sv = nn.astype(str)
            txt_rows.append({**base, "unique": int(sv.nunique()), "avg_len": float(sv.str.len().mean()) if len(sv) else 0,
                             "max_len": int(sv.str.len().max()) if len(sv) else 0, "example": sv.iloc[0] if len(sv) else None})
    return jsonable({"numeric": num_rows, "categorical": cat_rows, "datetime": dt_rows, "text": txt_rows})


# ------------------------------------------------------------------ detection helpers
def norm_key(v: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(v).lower())


def category_clusters(s: pd.Series, max_unique: int = 300) -> tuple[list[dict], list[dict]]:
    """Group label variants. exact = same after lower/strip/punctuation removal; fuzzy = near-duplicate typos."""
    vc = s.dropna().astype(str).value_counts()
    if len(vc) < 2 or len(vc) > max_unique:
        return [], []
    groups: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for v, c in vc.items():
        groups[norm_key(v)].append((v, int(c)))
    exact = []
    for items in groups.values():
        if len(items) > 1:
            items.sort(key=lambda t: -t[1])
            exact.append({"canonical": items[0][0], "variants": [{"value": v, "count": c} for v, c in items]})
    # fuzzy: attach rare near-duplicates to a much more frequent group
    ranked = sorted(groups.items(), key=lambda kv: -sum(c for _, c in kv[1]))
    totals = {k: sum(c for _, c in it) for k, it in ranked}
    roots, merged, fuzzy = [], {}, {}
    for key, items in ranked:
        tgt = None
        if len(key) >= 5 and roots:
            cand = difflib.get_close_matches(key, roots, n=1, cutoff=0.82)
            if cand and totals[key] <= 0.1 * totals[cand[0]] and not (re.search(r"\d", key) or re.search(r"\d", cand[0])):
                tgt = cand[0]
        if tgt is None:
            roots.append(key)
        else:
            fuzzy.setdefault(tgt, []).extend(items)
    fuzzy_out = []
    for tgt, items in fuzzy.items():
        canon = sorted(groups[tgt], key=lambda t: -t[1])[0][0]
        fuzzy_out.append({"canonical": canon, "variants": [{"value": v, "count": c} for v, c in sorted(items, key=lambda t: -t[1])]})
    return exact, fuzzy_out


def _mapping_from(clusters: list[dict]) -> dict:
    m = {}
    for cl in clusters:
        for v in cl["variants"]:
            if v["value"] != cl["canonical"]:
                m[v["value"]] = cl["canonical"]
    return m


def category_suggestions(df: pd.DataFrame, column: str) -> dict:
    s = df[column]
    vc = s.dropna().astype(str).value_counts()
    exact, fuzzy = category_clusters(s)
    mp = _mapping_from(exact)
    mp.update({k: v for k, v in _mapping_from(fuzzy).items() if k not in mp})
    return {"column": column, "values": [{"value": v, "count": int(c), "suggested": mp.get(v, v)} for v, c in vc.head(300).items()],
            "n_unique": int(len(vc)), "exact": exact, "fuzzy": fuzzy}


def _numeric_like(s: pd.Series) -> tuple[float, int]:
    """(share of non-placeholder values parseable as numbers, count) for a text column."""
    nn = s.dropna()
    nn = nn[~placeholder_mask(nn)]
    if len(nn) == 0:
        return 0.0, 0
    sample = nn.head(2000)
    parsed = to_numeric_clean(sample)
    return float(parsed.notna().mean()), len(nn)


_DATE_HINT = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}")


def _date_like(s: pd.Series) -> float:
    nn = s.dropna()
    nn = nn[~placeholder_mask(nn)].astype(str).head(300)
    if len(nn) < 5:
        return 0.0
    if nn.map(lambda v: bool(_DATE_HINT.search(v))).mean() < 0.8:
        return 0.0
    return float(parse_dates(nn).notna().mean())


_BOOLISH = {"yes", "no", "y", "n", "true", "false", "t", "f", "0", "1"}
_NOT_NUMERIC_NAME = re.compile(r"(id|code|zip|postal|phone|pin|ssn|account|number)$", re.I)
_NONNEG_HINT = re.compile(r"age|amount|price|income|salary|cost|count|length|score|bmi|rate|quantity|qty|stay|size|weight|height|pressure|bp|cholesterol|glucose|num", re.I)


# ------------------------------------------------------------------ quality report
def quality_report(df: pd.DataFrame) -> dict:
    n, m = df.shape
    issues: list[dict] = []
    k = kinds(df)

    def add(**kw):
        kw["id"] = f"i{len(issues) + 1}"
        issues.append(kw)

    obj_cols = [c for c in df.columns if df[c].dtype == object or isinstance(df[c].dtype, pd.CategoricalDtype)]
    n_ph_cells = 0
    cols_with_text_issues: set[str] = set()
    typed_issue_cols: set[str] = set()

    # 1) placeholders
    for c in obj_cols:
        cnt = int(placeholder_mask(df[c]).sum())
        if cnt:
            n_ph_cells += cnt
            cols_with_text_issues.add(c)
            toks = sorted({str(v) for v in df[c][placeholder_mask(df[c])].unique()})[:6]
            add(severity="high" if cnt / n > .05 else "medium", category="Missing values", column=c,
                title=f"Placeholder text in '{c}'",
                detail=f"{cnt:,} value(s) ({cnt / n:.1%}) look like missing-value markers: {', '.join(repr(t) for t in toks)}.",
                fix={"op": "standardize_missing", "params": {"columns": [c]}, "label": "Convert to missing", "safe": True})

    # 2) whitespace
    ws_cols = []
    for c in obj_cols:
        sv = df[c].dropna()
        sv = sv[sv.map(lambda v: isinstance(v, str))]
        if len(sv) and int((sv != sv.str.strip()).sum() + sv.str.contains(r"\s{2,}", regex=True).sum()):
            ws_cols.append(c)
    if ws_cols:
        cols_with_text_issues.update(ws_cols)
        add(severity="low", category="Text consistency", column=", ".join(ws_cols[:4]) + ("…" if len(ws_cols) > 4 else ""),
            title="Leading / trailing / repeated spaces",
            detail=f"{len(ws_cols)} text column(s) contain stray whitespace: {', '.join(ws_cols)}.",
            fix={"op": "text_clean", "params": {"columns": ws_cols, "strip": True, "collapse_spaces": True, "case": "none"},
                 "label": "Trim whitespace", "safe": True})

    # 3) wrong dtypes
    for c in obj_cols:
        if _NOT_NUMERIC_NAME.search(c.strip()):
            continue
        r, cnt = _numeric_like(df[c])
        if r >= 0.85 and cnt:
            typed_issue_cols.add(c)
            add(severity="high", category="Data types", column=c, title=f"'{c}' holds numbers stored as text",
                detail=f"{r:.0%} of its values parse as numbers (currency symbols / thousands separators found). Convert to numeric to analyse it.",
                fix={"op": "convert_type", "params": {"columns": [c], "target": "numeric"}, "label": "Convert to numeric", "safe": True})
            continue
        if 0.15 < r < 0.85 and cnt:
            add(severity="medium", category="Data types", column=c, title=f"Mixed numbers and text in '{c}'",
                detail=f"About {r:.0%} of values look numeric and the rest are text - inspect the values before converting.", fix=None)
            continue
        dl = _date_like(df[c])
        if dl >= 0.85:
            typed_issue_cols.add(c)
            add(severity="high", category="Data types", column=c, title=f"'{c}' looks like a date but is stored as text",
                detail=f"{dl:.0%} of values parse as dates (mixed formats are handled). Converting enables time-series analysis.",
                fix={"op": "convert_type", "params": {"columns": [c], "target": "datetime"}, "label": "Convert to datetime", "safe": True})
            continue
    for c in obj_cols:
        nn = df[c].dropna()
        nn = nn[~placeholder_mask(nn)]
        if len(nn) and nn.map(lambda v: isinstance(v, str)).all():
            u = {x.strip().lower() for x in nn.astype(str).unique()}
            if len(u) >= 2 and u <= _BOOLISH and len(nn.astype(str).str.strip().unique()) > 2:
                cols_with_text_issues.add(c)
                add(severity="medium", category="Inconsistent categories", column=c, title=f"Yes/No flag in mixed notation: '{c}'",
                    detail=f"Values {sorted(nn.astype(str).str.strip().unique())[:8]} all mean true/false. Convert to a clean boolean.",
                    fix={"op": "convert_type", "params": {"columns": [c], "target": "boolean"}, "label": "Convert to boolean", "safe": True})

    # 4) inconsistent categories
    bool_cols = {i["column"] for i in issues if "mixed notation" in i["title"]}
    for c in obj_cols:
        if c in bool_cols or c in typed_issue_cols or k[c] not in ("categorical",):
            continue
        exact, fuzzy = category_clusters(df[c])
        if exact:
            cols_with_text_issues.add(c)
            nvar = sum(len(cl["variants"]) for cl in exact)
            ex = "; ".join(" / ".join(repr(v["value"]) for v in cl["variants"][:4]) for cl in exact[:3])
            add(severity="medium", category="Inconsistent categories", column=c,
                title=f"Inconsistent labels in '{c}'",
                detail=f"{len(exact)} label group(s) differ only by case, spacing or punctuation ({nvar} variants): {ex}.",
                fix={"op": "map_values", "params": {"column": c, "mapping": _mapping_from(exact)}, "label": "Merge variants", "safe": True},
                clusters=exact)
        if fuzzy:
            cols_with_text_issues.add(c)
            ex = "; ".join(f"{', '.join(repr(v['value']) for v in cl['variants'][:3])} → {cl['canonical']!r}" for cl in fuzzy[:3])
            add(severity="low", category="Inconsistent categories", column=c, title=f"Possible typos in '{c}'",
                detail=f"Rare labels that closely resemble frequent ones: {ex}. Review before merging.",
                fix={"op": "map_values", "params": {"column": c, "mapping": _mapping_from(fuzzy)}, "label": "Fix typos", "safe": False},
                clusters=fuzzy)

    # 5) duplicates
    dup = int(df.duplicated().sum()) if n else 0
    if dup:
        add(severity="high" if dup / n > .02 else "medium", category="Duplicates", column="(all columns)",
            title="Exact duplicate rows", detail=f"{dup:,} row(s) ({dup / n:.1%}) are exact copies of an earlier row.",
            fix={"op": "drop_duplicates", "params": {"keep": "first"}, "label": "Drop duplicates", "safe": True})

    # 6) missing values (true NaN)
    for c in df.columns:
        mc = int(df[c].isna().sum())
        if mc:
            pct = mc / n
            numeric = k[c] == "numeric"
            method = "median" if numeric else "mode"
            add(severity="high" if pct > .3 else "medium" if pct > .05 else "low", category="Missing values", column=c,
                title=f"Missing values in '{c}'", detail=f"{mc:,} missing ({pct:.1%}). Suggested: {'median' if numeric else 'most frequent value'} imputation"
                + (" or dropping the column" if pct > .5 else "") + ".",
                fix={"op": "impute", "params": {"columns": [c], "method": method}, "label": f"Impute ({method})", "safe": False})

    # 7) numeric outliers / invalid ranges
    outlier_cells = 0
    num_cells = 0
    for c in df.columns:
        if k[c] != "numeric" or is_id_like(c, df[c]):
            continue
        x = pd.to_numeric(df[c], errors="coerce").dropna()
        num_cells += len(x)
        if len(x) < 10 or x.nunique() < 6:
            continue
        mk = outlier_mask(x, "iqr", 1.5)
        cnt = int(mk.sum())
        outlier_cells += cnt
        if cnt:
            add(severity="medium" if cnt / len(x) > .01 else "low", category="Outliers", column=c, title=f"Outliers in '{c}'",
                detail=f"{cnt:,} value(s) ({cnt / len(x):.1%}) fall outside the IQR fences; range {x.min():,.4g} → {x.max():,.4g}, median {x.median():,.4g}.",
                fix={"op": "outliers", "params": {"columns": [c], "method": "iqr", "threshold": 1.5, "action": "cap"}, "label": "Cap at IQR fences", "safe": False})
        neg = int((x < 0).sum())
        if neg and neg / len(x) <= .05 and _NONNEG_HINT.search(c) and x.quantile(.05) >= 0:
            add(severity="medium", category="Invalid values", column=c, title=f"Suspicious negative values in '{c}'",
                detail=f"{neg:,} negative value(s) in a column that is otherwise non-negative (min {x.min():,.4g}).",
                fix={"op": "range_rule", "params": {"column": c, "min": 0, "action": "nan"}, "label": "Set negatives to missing", "safe": False})

    # 8) constants & names
    for c in df.columns:
        try:
            nu = df[c].nunique(dropna=True)
        except TypeError:
            continue
        if nu <= 1 and n > 1:
            add(severity="low", category="Structure", column=c, title=f"Constant column '{c}'",
                detail="Contains a single value; it carries no analytical information.",
                fix={"op": "drop_columns", "params": {"columns": [c]}, "label": "Drop column", "safe": False})
    messy = [c for c in df.columns if c != re.sub(r"[^0-9a-zA-Z]+", "_", c.strip()).strip("_").lower()]
    if messy:
        add(severity="low", category="Structure", column=", ".join(messy[:4]) + ("…" if len(messy) > 4 else ""),
            title="Column names are not code-friendly",
            detail=f"{len(messy)} name(s) contain spaces, capitals or punctuation: {', '.join(repr(c) for c in messy[:6])}.",
            fix={"op": "rename", "params": {"snake_case": True}, "label": "Convert to snake_case", "safe": False})

    # 9) key duplicates
    for c in df.columns:
        if re.search(r"(^|_)id$", c.strip().lower()) and n:
            nn = df[c].dropna()
            d = int(nn.duplicated().sum())
            if d and not dup and nn.nunique() / max(len(nn), 1) > 0.9:
                add(severity="medium", category="Duplicates", column=c, title=f"Repeated identifiers in '{c}'",
                    detail=f"{d:,} value(s) of '{c}' occur more than once although other columns differ.", fix=None)

    order = {"high": 0, "medium": 1, "low": 2}
    issues.sort(key=lambda i: (order[i["severity"]], i["category"]))
    for j, i in enumerate(issues):
        i["id"] = f"i{j + 1}"

    # score
    total = max(n * m, 1)
    completeness = 1 - min(1, (int(df.isna().sum().sum()) + n_ph_cells) / total)
    uniqueness = 1 - (dup / n if n else 0)
    consistency = 1 - min(1, (len(cols_with_text_issues) + len(typed_issue_cols)) / max(m, 1))
    validity = 1 - min(1, 3 * outlier_cells / max(num_cells, 1))
    score = 100 * (0.4 * completeness + 0.2 * uniqueness + 0.2 * consistency + 0.2 * validity)
    return {
        "score": round(score, 1),
        "dimensions": {"Completeness": round(completeness * 100, 1), "Uniqueness": round(uniqueness * 100, 1),
                       "Consistency": round(consistency * 100, 1), "Validity": round(validity * 100, 1)},
        "issues": issues,
        "counts": {"high": sum(i["severity"] == "high" for i in issues), "medium": sum(i["severity"] == "medium" for i in issues),
                   "low": sum(i["severity"] == "low" for i in issues), "fixable": sum(bool(i["fix"] and i["fix"]["safe"]) for i in issues)},
    }


# ------------------------------------------------------------------ 3-D data cube payload
def cube(df: pd.DataFrame, max_cols: int = 14, max_rows: int = 24) -> dict:
    n, m = df.shape
    if n == 0:
        return {"cols": [], "heights": [], "states": [], "legend": {}}
    cols = list(df.columns[:max_cols])
    rows_idx = np.unique(np.linspace(0, n - 1, min(n, max_rows)).round().astype(int))
    dup_mask = df.duplicated(keep=False).to_numpy()
    k = kinds(df)
    heights = np.full((len(rows_idx), len(cols)), 0.35)
    states = np.zeros((len(rows_idx), len(cols)), dtype=int)
    for j, c in enumerate(cols):
        s = df[c]
        if k[c] == "numeric":
            heights[:, j] = 0.15 + 0.85 * s.rank(pct=True).fillna(0).to_numpy()[rows_idx]
            om = (outlier_mask(s, "iqr", 1.5).fillna(False).to_numpy() if not is_id_like(c, s) and s.nunique() > 5 else np.zeros(n, bool))
            states[:, j] = np.where(om[rows_idx], 2, 0)
        elif k[c] == "datetime":
            heights[:, j] = 0.15 + 0.85 * s.rank(pct=True).fillna(0).to_numpy()[rows_idx]
        else:
            heights[:, j] = 0.25
        miss = s.isna().to_numpy()
        if s.dtype == object:
            miss = miss | placeholder_mask(s).to_numpy()
        states[:, j] = np.where(miss[rows_idx], 1, states[:, j])
        states[:, j] = np.where((states[:, j] == 0) & dup_mask[rows_idx], 3, states[:, j])
    states_all = states
    heights = np.where(states == 1, 0.06, heights)
    return {"cols": cols, "heights": np.round(heights, 3).tolist(), "states": states_all.tolist(),
            "n_rows_shown": len(rows_idx), "total_cols": m,
            "legend": {"valid": int((states == 0).sum()), "missing": int((states == 1).sum()),
                       "outlier": int((states == 2).sum()), "duplicate": int((states == 3).sum())}}
