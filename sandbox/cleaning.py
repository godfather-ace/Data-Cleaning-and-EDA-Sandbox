"""Data-cleaning operations. Every op: (df, params) -> (new_df, human summary, equivalent pandas code)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .core import (PLACEHOLDERS, kind_of, outlier_bounds, parse_dates, placeholder_mask,
                   to_numeric_clean)


# ------------------------------------------------------------------ helpers
def _cols(df: pd.DataFrame, p: dict, key: str = "columns", default: str = "all") -> list[str]:
    cols = p.get(key) or []
    if isinstance(cols, str):
        cols = [cols]
    bad = [c for c in cols if c not in df.columns]
    if bad:
        raise ValueError(f"Unknown column(s): {', '.join(bad)}")
    if cols:
        return list(cols)
    if default == "numeric":
        return [c for c in df.columns if kind_of(df[c]) == "numeric"]
    if default == "text":
        return [c for c in df.columns if df[c].dtype == object or isinstance(df[c].dtype, pd.CategoricalDtype)]
    return list(df.columns)


def _need(cols: list[str], what: str = "column") -> list[str]:
    if not cols:
        raise ValueError(f"Select at least one {what}.")
    return cols


def _num(p: dict, k: str, default: float | None = None) -> float | None:
    v = p.get(k, default)
    if v in (None, ""):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        raise ValueError(f"'{k}' must be a number.")


def _fmt_cols(cols: list[str]) -> str:
    return "[" + ", ".join(repr(c) for c in cols) + "]"


# ------------------------------------------------------------------ missing values
def op_standardize_missing(df, p):
    cols = _cols(df, p, default="text")
    toks = p.get("tokens")
    if isinstance(toks, str):
        toks = [t.strip() for t in toks.split(",")]
    toks = [t for t in (toks or PLACEHOLDERS)]
    if p.get("include_blank", True) and "" not in toks:
        toks = toks + [""]
    total, per = 0, {}
    for c in cols:
        m = placeholder_mask(df[c], toks)
        k = int(m.sum())
        if k:
            df.loc[m, c] = np.nan
            per[c] = k
            total += k
    summary = (f"Converted {total:,} placeholder value(s) to missing in {len(per)} column(s)"
               + (": " + ", ".join(f"{c} ({k})" for c, k in list(per.items())[:6]) if per else ". Nothing matched."))
    code = (f"_tokens = {sorted({t.strip().lower() for t in toks})!r}\n"
            f"for c in {_fmt_cols(cols)}:\n"
            f"    df.loc[df[c].notna() & df[c].astype(str).str.strip().str.lower().isin(_tokens), c] = np.nan")
    return df, summary, code


def op_drop_missing_rows(df, p):
    cols = _cols(df, p)
    how = p.get("how", "any")
    n0 = len(df)
    if how == "threshold":
        pct = _num(p, "max_missing_pct", 50)
        keep = df[cols].isna().mean(axis=1) * 100 <= pct
        df = df[keep]
        code = f"df = df[df[{_fmt_cols(cols)}].isna().mean(axis=1) * 100 <= {pct}]"
        what = f"more than {pct:g}% missing"
    else:
        df = df.dropna(subset=cols, how="all" if how == "all" else "any")
        code = f"df = df.dropna(subset={_fmt_cols(cols)}, how={('all' if how == 'all' else 'any')!r})"
        what = "all selected values missing" if how == "all" else "any selected value missing"
    return df, f"Dropped {n0 - len(df):,} row(s) with {what} ({len(df):,} remain).", code


def op_drop_missing_cols(df, p):
    pct = _num(p, "threshold_pct", 50)
    miss = df.isna().mean() * 100
    drop = [c for c in df.columns if miss[c] > pct]
    df = df.drop(columns=drop)
    return df, (f"Dropped {len(drop)} column(s) with more than {pct:g}% missing: {', '.join(drop) or 'none'}."), \
        f"df = df.loc[:, df.isna().mean() * 100 <= {pct}]"


def op_impute(df, p):
    cols = _need(_cols(df, p, default="numeric"), "column")
    method = p.get("method", "median")
    fill = p.get("value")
    group = p.get("group_by")
    ind = bool(p.get("add_indicator"))
    done, skipped, code = [], [], []
    if method == "knn":
        return _impute_knn(df, cols, p, ind)
    for c in cols:
        s = df[c]
        n_miss = int(s.isna().sum())
        if n_miss == 0:
            continue
        numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if ind:
            df[f"{c}_was_missing"] = s.isna().astype(int)
        try:
            if method in ("mean", "median", "interpolate", "group_mean", "group_median") and not numeric:
                skipped.append(c)
                continue
            if method == "mean":
                df[c] = s.fillna(s.mean()); code.append(f"df[{c!r}] = df[{c!r}].fillna(df[{c!r}].mean())")
            elif method == "median":
                df[c] = s.fillna(s.median()); code.append(f"df[{c!r}] = df[{c!r}].fillna(df[{c!r}].median())")
            elif method == "mode":
                m = s.mode(dropna=True)
                if m.empty:
                    skipped.append(c); continue
                df[c] = s.fillna(m.iloc[0]); code.append(f"df[{c!r}] = df[{c!r}].fillna(df[{c!r}].mode().iloc[0])")
            elif method == "constant":
                if fill in (None, ""):
                    raise ValueError("Enter a constant value to fill with.")
                v = fill
                if numeric:
                    try:
                        v = float(fill)
                    except ValueError:
                        skipped.append(c); continue
                df[c] = s.fillna(v); code.append(f"df[{c!r}] = df[{c!r}].fillna({v!r})")
            elif method == "ffill":
                df[c] = s.ffill(); code.append(f"df[{c!r}] = df[{c!r}].ffill()")
            elif method == "bfill":
                df[c] = s.bfill(); code.append(f"df[{c!r}] = df[{c!r}].bfill()")
            elif method == "interpolate":
                df[c] = s.interpolate(limit_direction="both"); code.append(f"df[{c!r}] = df[{c!r}].interpolate(limit_direction='both')")
            elif method in ("group_mean", "group_median", "group_mode"):
                if not group or group not in df.columns:
                    raise ValueError("Choose a 'group by' column for group-wise imputation.")
                if method == "group_mode":
                    f = lambda x: x.fillna(x.mode().iloc[0]) if not x.mode().empty else x
                else:
                    f = lambda x, fn=method.split("_")[1]: x.fillna(getattr(x, fn)())
                df[c] = df.groupby(group, dropna=False)[c].transform(f)
                df[c] = df[c].fillna(df[c].median() if numeric else df[c].mode().iloc[0] if not df[c].mode().empty else np.nan)
                code.append(f"df[{c!r}] = df.groupby({group!r})[{c!r}].transform(lambda x: x.fillna(x.{method.split('_')[1]}()))")
            else:
                raise ValueError(f"Unknown imputation method '{method}'.")
            done.append((c, n_miss))
        except ValueError:
            raise
    msg = f"Imputed {sum(k for _, k in done):,} missing value(s) in {len(done)} column(s) using {method.replace('_', ' ')}"
    if done:
        msg += " (" + ", ".join(f"{c}: {k}" for c, k in done[:6]) + ")"
    if skipped:
        msg += f". Skipped (method not applicable): {', '.join(skipped)}"
    if not done:
        msg = "No missing values found in the selected column(s)" + (f"; skipped (method not applicable): {', '.join(skipped)}" if skipped else "") + "."
    return df, msg, "\n".join(code) or "# nothing to impute"


def _impute_knn(df, cols, p, ind):
    try:
        from sklearn.impute import KNNImputer
    except ImportError:
        raise ValueError("KNN imputation needs scikit-learn (pip install scikit-learn).")
    k = int(_num(p, "k", 5))
    num_all = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    targets = [c for c in cols if c in num_all and df[c].isna().any()]
    if len(num_all) < 2:
        raise ValueError("KNN imputation needs at least two numeric columns.")
    if not targets:
        return df, "No missing numeric values to impute with KNN.", "# nothing to impute"
    X = df[num_all].astype(float)
    mu, sd = X.mean(), X.std().replace(0, 1)
    Z = (X - mu) / sd
    usable = [c for c in num_all if Z[c].notna().any()]
    if ind:
        for c in targets:
            df[f"{c}_was_missing"] = df[c].isna().astype(int)
    out = pd.DataFrame(KNNImputer(n_neighbors=k).fit_transform(Z[usable]), columns=usable, index=df.index) * sd[usable] + mu[usable]
    n = 0
    for c in targets:
        n += int(df[c].isna().sum())
        df[c] = df[c].fillna(out[c])
    code = (f"from sklearn.impute import KNNImputer\n_num = {_fmt_cols(num_all)}\n_z = (df[_num] - df[_num].mean()) / df[_num].std()\n"
            f"_imp = KNNImputer(n_neighbors={k}).fit_transform(_z)\n"
            f"_imp = pd.DataFrame(_imp, columns=_num, index=df.index) * df[_num].std() + df[_num].mean()\n"
            f"for c in {_fmt_cols(targets)}:\n    df[c] = df[c].fillna(_imp[c])")
    return df, f"KNN-imputed ({k} neighbours, standardised distance) {n:,} value(s) in {len(targets)} column(s).", code


# ------------------------------------------------------------------ duplicates
def op_drop_duplicates(df, p):
    subset = _cols(df, p, "subset") if p.get("subset") else None
    keep = p.get("keep", "first")
    kp = False if keep == "none" else keep
    n0 = len(df)
    df = df.drop_duplicates(subset=subset, keep=kp)
    where = f"on {', '.join(subset)}" if subset else "(all columns)"
    return df, f"Removed {n0 - len(df):,} duplicate row(s) {where}, keep={keep}. {len(df):,} rows remain.", \
        f"df = df.drop_duplicates(subset={subset!r}, keep={kp!r})"


# ------------------------------------------------------------------ outliers
def outlier_default_cols(df: pd.DataFrame) -> list[str]:
    """Numeric columns worth screening: excludes identifiers and low-cardinality flags / codes."""
    from .core import is_id_like
    return [c for c in df.columns if kind_of(df[c]) == "numeric" and df[c].nunique(dropna=True) > 10 and not is_id_like(c, df[c])]


def op_outliers(df, p):
    explicit = bool(p.get("columns"))
    cols = _need(_cols(df, p, default="numeric") if explicit else outlier_default_cols(df), "numeric column")
    method = p.get("method", "iqr")
    thr = _num(p, "threshold")
    lo_p, hi_p = _num(p, "lower_pct", 1), _num(p, "upper_pct", 99)
    action = p.get("action", "cap")
    n0 = len(df)
    flagged = pd.Series(False, index=df.index)
    per, code, bounds = {}, [], {}
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce")
        if x.notna().sum() < 4:
            continue
        lo, hi = outlier_bounds(x, method, thr, lo_p, hi_p)
        if lo == hi:      # no spread (e.g. a 0/1 flag) - bounds would wipe out the column
            continue
        m = (x < lo) | (x > hi)
        k = int(m.sum())
        per[c] = k
        bounds[c] = (lo, hi)
        if not k:
            continue
        flagged |= m.fillna(False)
        if action == "cap":
            df[c] = x.clip(lower=lo if np.isfinite(lo) else None, upper=hi if np.isfinite(hi) else None)
            code.append(f"df[{c!r}] = pd.to_numeric(df[{c!r}], errors='coerce').clip(lower={float(lo)!r}, upper={float(hi)!r})")
        elif action == "nan":
            df.loc[m.fillna(False), c] = np.nan
            code.append(f"df.loc[(df[{c!r}] < {float(lo)!r}) | (df[{c!r}] > {float(hi)!r}), {c!r}] = np.nan")
        elif action == "median":
            df.loc[m.fillna(False), c] = x.median()
            code.append(f"df.loc[(df[{c!r}] < {float(lo)!r}) | (df[{c!r}] > {float(hi)!r}), {c!r}] = df[{c!r}].median()")
    if action == "remove":
        df = df[~flagged]
        code = [f"_flag = pd.Series(False, index=df.index)"] + [f"_flag |= (pd.to_numeric(df[{c!r}], errors='coerce') < {float(b[0])!r}) | (pd.to_numeric(df[{c!r}], errors='coerce') > {float(b[1])!r})" for c, b in bounds.items()] + ["df = df[~_flag]"]
    verb = {"cap": "Capped (winsorised)", "nan": "Set to missing", "median": "Replaced with median", "remove": "Removed rows with"}[action]
    total = sum(per.values())
    detail = ", ".join(f"{c}: {k}" for c, k in per.items() if k) or "none found"
    summary = (f"{verb} {total:,} outlier value(s) using {method.upper()}"
               + (f" (threshold {thr:g})" if thr is not None and method != "percentile" else "")
               + f" - {detail}." + (f" {n0 - len(df):,} row(s) dropped." if action == "remove" else ""))
    return df, summary, "\n".join(code) or "# no outliers found"


def outlier_preview(df: pd.DataFrame, cols: list[str], method: str, thr, lo_p=1, hi_p=99) -> list[dict]:
    out = []
    for c in cols:
        x = pd.to_numeric(df[c], errors="coerce")
        if x.notna().sum() < 4:
            continue
        lo, hi = outlier_bounds(x, method, thr, lo_p, hi_p)
        if lo == hi:
            continue
        m = (x < lo) | (x > hi)
        out.append({"column": c, "count": int(m.sum()), "pct": float(m.mean() * 100),
                    "lower": lo if np.isfinite(lo) else None, "upper": hi if np.isfinite(hi) else None,
                    "min": float(x.min()), "max": float(x.max())})
    return out


def op_range_rule(df, p):
    c = p.get("column")
    if c not in df.columns:
        raise ValueError("Choose a valid column.")
    lo, hi = _num(p, "min"), _num(p, "max")
    if lo is None and hi is None:
        raise ValueError("Provide a minimum and/or maximum allowed value.")
    x = to_numeric_clean(df[c])
    bad = pd.Series(False, index=df.index)
    if lo is not None:
        bad |= x < lo
    if hi is not None:
        bad |= x > hi
    bad = bad.fillna(False)
    k = int(bad.sum())
    action = p.get("action", "nan")
    rng = f"[{'−∞' if lo is None else f'{lo:g}'}, {'+∞' if hi is None else f'{hi:g}'}]"
    cond = " | ".join(x for x in [f"(df[{c!r}] < {lo})" if lo is not None else "", f"(df[{c!r}] > {hi})" if hi is not None else ""] if x)
    if action == "remove":
        df = df[~bad]
        code = f"df = df[~({cond})]"
        msg = f"Removed {k:,} row(s) where {c} is outside {rng}."
    elif action == "clip":
        df[c] = x.clip(lower=lo, upper=hi)
        code = f"df[{c!r}] = pd.to_numeric(df[{c!r}], errors='coerce').clip(lower={lo}, upper={hi})"
        msg = f"Clipped {k:,} value(s) of {c} into {rng}."
    else:
        df[c] = x.where(~bad)
        code = f"df[{c!r}] = pd.to_numeric(df[{c!r}], errors='coerce')\ndf.loc[{cond}, {c!r}] = np.nan"
        msg = f"Set {k:,} invalid value(s) of {c} (outside {rng}) to missing."
    return df, msg, code


# ------------------------------------------------------------------ types & text
_BOOL_MAP = {"yes": True, "y": True, "true": True, "t": True, "1": True, "1.0": True,
             "no": False, "n": False, "false": False, "f": False, "0": False, "0.0": False}


def op_convert_type(df, p):
    cols = _need(_cols(df, p), "column")
    target = p.get("target", "numeric")
    msgs, code = [], []
    for c in cols:
        s = df[c]
        nn0 = int(s.notna().sum())
        if target in ("numeric", "float", "integer"):
            x = to_numeric_clean(s)
            if target == "integer":
                x = x.round().astype("Int64")
            df[c] = x
            lost = nn0 - int(x.notna().sum())
            code.append(f"df[{c!r}] = pd.to_numeric(df[{c!r}].astype(str).str.replace(r'[\\s,$€£₹¥%()]', '', regex=True), errors='coerce')"
                        + (".round().astype('Int64')" if target == "integer" else ""))
            msgs.append(f"{c} → {target}" + (f" ({lost} unparseable → missing)" if lost else ""))
        elif target == "datetime":
            fmt = p.get("format") or None
            x = parse_dates(s, fmt=fmt, dayfirst=bool(p.get("dayfirst")))
            lost = nn0 - int(x.notna().sum())
            df[c] = x
            code.append(f"df[{c!r}] = pd.to_datetime(df[{c!r}], errors='coerce', format={(fmt or 'mixed')!r}, dayfirst={bool(p.get('dayfirst'))})")
            msgs.append(f"{c} → datetime" + (f" ({lost} unparseable → missing)" if lost else ""))
        elif target == "boolean":
            t = s.astype(str).str.strip().str.lower().map(_BOOL_MAP)
            t = t.where(s.notna())
            lost = nn0 - int(t.notna().sum())
            df[c] = t.astype("boolean")
            code.append(f"df[{c!r}] = df[{c!r}].astype(str).str.strip().str.lower().map({_BOOL_MAP!r}).astype('boolean')")
            msgs.append(f"{c} → boolean" + (f" ({lost} unrecognised → missing)" if lost else ""))
        elif target == "category":
            df[c] = s.astype("category"); code.append(f"df[{c!r}] = df[{c!r}].astype('category')"); msgs.append(f"{c} → category")
        elif target == "string":
            df[c] = s.astype(str).where(s.notna()); code.append(f"df[{c!r}] = df[{c!r}].astype(str).where(df[{c!r}].notna())"); msgs.append(f"{c} → text")
        else:
            raise ValueError(f"Unknown target type '{target}'.")
    return df, "Converted " + "; ".join(msgs) + ".", "\n".join(code)


def op_text_clean(df, p):
    cols = _need(_cols(df, p, default="text"), "text column")
    strip, case = p.get("strip", True), p.get("case", "none")
    collapse, punct = p.get("collapse_spaces", True), p.get("remove_punct", False)
    changed, code = {}, []
    for c in cols:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        orig = s
        t = s.astype(object).where(s.isna(), s.astype(str))
        if strip:
            t = t.str.strip()
        if collapse:
            t = t.str.replace(r"\s+", " ", regex=True)
        if punct:
            t = t.str.replace(r"[^\w\s]", "", regex=True)
        if case == "lower": t = t.str.lower()
        elif case == "upper": t = t.str.upper()
        elif case == "title": t = t.str.title()
        elif case == "sentence": t = t.str.capitalize()
        k = int((t.fillna("§") != orig.astype(object).where(orig.isna(), orig.astype(str)).fillna("§")).sum())
        df[c] = t
        if k:
            changed[c] = k
    steps = []
    if strip: steps.append(".str.strip()")
    if collapse: steps.append(".str.replace(r'\\s+', ' ', regex=True)")
    if punct: steps.append(".str.replace(r'[^\\w\\s]', '', regex=True)")
    steps.append({"lower": ".str.lower()", "upper": ".str.upper()", "title": ".str.title()", "sentence": ".str.capitalize()"}.get(case, ""))
    chain = "".join(steps)
    code = f"for c in {_fmt_cols(cols)}:\n    df[c] = df[c].astype(str).where(df[c].notna()){chain}"
    return df, f"Cleaned text in {len(cols)} column(s); {sum(changed.values()):,} value(s) changed" + \
        (" (" + ", ".join(f"{c}: {k}" for c, k in changed.items()) + ")" if changed else "") + ".", code


def op_map_values(df, p):
    c = p.get("column")
    mapping = {k: v for k, v in (p.get("mapping") or {}).items() if k != v and v not in (None,)}
    if c not in df.columns:
        raise ValueError("Choose a valid column.")
    if not mapping:
        raise ValueError("No value changes to apply.")
    s = df[c]
    str_s = s.astype(object).where(s.isna(), s.astype(str))
    n = int(str_s.isin(list(mapping)).sum())
    df[c] = str_s.map(lambda v: mapping.get(v, v) if isinstance(v, str) else v)
    return df, f"Standardised {n:,} value(s) in '{c}' ({len(mapping)} label(s) re-mapped).", \
        f"df[{c!r}] = df[{c!r}].replace({mapping!r})"


def op_group_rare(df, p):
    c = p.get("column")
    if c not in df.columns:
        raise ValueError("Choose a valid column.")
    mn = _num(p, "min_pct", 1)
    label = p.get("label") or "Other"
    vc = df[c].value_counts(normalize=True) * 100
    rare = vc[vc < mn].index.tolist()
    n = int(df[c].isin(rare).sum())
    df[c] = df[c].where(~df[c].isin(rare), label)
    return df, f"Grouped {len(rare)} rare level(s) of '{c}' (<{mn:g}% each, {n:,} rows) into '{label}'.", \
        f"_rare = df[{c!r}].value_counts(normalize=True).loc[lambda v: v < {mn / 100}].index\ndf.loc[df[{c!r}].isin(_rare), {c!r}] = {label!r}"


def op_rename(df, p):
    if p.get("snake_case"):
        new = []
        for c in df.columns:
            n = re.sub(r"[^0-9a-zA-Z]+", "_", str(c).strip()).strip("_").lower() or "col"
            new.append(n)
        seen: dict[str, int] = {}
        out = []
        for n in new:
            seen[n] = seen.get(n, -1) + 1
            out.append(n if seen[n] == 0 else f"{n}_{seen[n]}")
        changed = sum(a != b for a, b in zip(df.columns, out))
        df.columns = out
        return df, f"Converted column names to snake_case ({changed} renamed).", \
            "df.columns = (df.columns.str.strip().str.replace(r'[^0-9a-zA-Z]+', '_', regex=True).str.strip('_').str.lower())"
    mp = {k: v for k, v in (p.get("mapping") or {}).items() if v and k != v}
    if not mp:
        raise ValueError("Provide at least one new column name.")
    df = df.rename(columns=mp)
    return df, "Renamed " + ", ".join(f"{a} → {b}" for a, b in mp.items()) + ".", f"df = df.rename(columns={mp!r})"


def op_drop_columns(df, p):
    cols = _need(_cols(df, p) if p.get("columns") else [], "column")
    df = df.drop(columns=cols)
    return df, f"Dropped column(s): {', '.join(cols)}.", f"df = df.drop(columns={_fmt_cols(cols)})"


# ------------------------------------------------------------------ transformations
def op_transform(df, p):
    method = p.get("method", "zscore")
    cols = _need(_cols(df, p, default="numeric" if method != "date_parts" else "all"), "column")
    in_place = bool(p.get("in_place"))
    msgs, code, created = [], [], []

    def put(c, suffix, series):
        name = c if in_place else f"{c}_{suffix}"
        df[name] = series
        created.append(name)
        return name

    if method == "date_parts":
        parts = p.get("parts") or ["year", "month", "dayofweek"]
        for c in cols:
            d = parse_dates(df[c])
            for part in parts:
                if part == "quarter": v = d.dt.quarter
                elif part == "week": v = d.dt.isocalendar().week.astype("float")
                elif part == "is_weekend": v = (d.dt.dayofweek >= 5).astype(float).where(d.notna())
                else: v = getattr(d.dt, part)
                df[f"{c}_{part}"] = v
                created.append(f"{c}_{part}")
            code.append(f"_d = pd.to_datetime(df[{c!r}], errors='coerce', format='mixed')\n" +
                        "\n".join(f"df['{c}_{pt}'] = _d.dt.{pt}" for pt in parts if pt not in ('week', 'is_weekend')))
        return df, f"Created {len(created)} date-part column(s): {', '.join(created[:8])}.", "\n".join(code)

    if method in ("one_hot", "label_encode"):
        for c in cols:
            if method == "one_hot":
                d = pd.get_dummies(df[c].astype(object).where(df[c].notna(), "(missing)"), prefix=c, dtype=int,
                                   drop_first=bool(p.get("drop_first")))
                if d.shape[1] > 60:
                    raise ValueError(f"'{c}' has {d.shape[1]} levels - too many for one-hot encoding.")
                df = pd.concat([df, d], axis=1)
                created += d.columns.tolist()
                code.append(f"df = pd.concat([df, pd.get_dummies(df[{c!r}], prefix={c!r}, dtype=int, drop_first={bool(p.get('drop_first'))})], axis=1)")
            else:
                cats = sorted(df[c].dropna().astype(str).unique())
                mp = {v: i for i, v in enumerate(cats)}
                put(c, "code", df[c].astype(object).where(df[c].isna(), df[c].astype(str)).map(mp).astype("Int64"))
                code.append(f"df['{c}_code'] = df[{c!r}].astype(str).map({{v: i for i, v in enumerate(sorted(df[{c!r}].dropna().astype(str).unique()))}})")
        if p.get("drop_original"):
            df = df.drop(columns=cols)
            code.append(f"df = df.drop(columns={_fmt_cols(cols)})")
        return df, f"{method.replace('_', ' ').title()}: created {len(created)} column(s).", "\n".join(code)

    for c in cols:
        x = to_numeric_clean(df[c])
        if method == "log1p":
            if (x.dropna() < -1).any(): raise ValueError(f"'{c}' has values < -1; log1p is undefined there.")
            y, suf, expr = np.log1p(x), "log1p", f"np.log1p(df[{c!r}])"
        elif method == "log":
            if (x.dropna() <= 0).any(): raise ValueError(f"'{c}' has values ≤ 0; use log1p or clean the column first.")
            y, suf, expr = np.log(x), "log", f"np.log(df[{c!r}])"
        elif method == "sqrt":
            if (x.dropna() < 0).any(): raise ValueError(f"'{c}' has negative values; sqrt is undefined there.")
            y, suf, expr = np.sqrt(x), "sqrt", f"np.sqrt(df[{c!r}])"
        elif method == "square":
            y, suf, expr = x ** 2, "sq", f"df[{c!r}] ** 2"
        elif method == "zscore":
            sd = x.std()
            y, suf, expr = (x - x.mean()) / (sd if sd else 1), "z", f"(df[{c!r}] - df[{c!r}].mean()) / df[{c!r}].std()"
        elif method == "minmax":
            rng = x.max() - x.min()
            y, suf, expr = (x - x.min()) / (rng if rng else 1), "minmax", f"(df[{c!r}] - df[{c!r}].min()) / (df[{c!r}].max() - df[{c!r}].min())"
        elif method == "robust":
            iqr = x.quantile(.75) - x.quantile(.25)
            y, suf, expr = (x - x.median()) / (iqr if iqr else 1), "robust", f"(df[{c!r}] - df[{c!r}].median()) / (df[{c!r}].quantile(.75) - df[{c!r}].quantile(.25))"
        elif method in ("boxcox", "yeojohnson"):
            from scipy import stats
            v = x.dropna()
            if len(v) < 5: raise ValueError(f"Not enough data in '{c}'.")
            if method == "boxcox":
                if (v <= 0).any(): raise ValueError(f"Box-Cox needs strictly positive values ('{c}' has ≤ 0); use Yeo-Johnson.")
                t, lam = stats.boxcox(v)
            else:
                t, lam = stats.yeojohnson(v)
            y = pd.Series(np.nan, index=x.index); y[v.index] = t
            suf, expr = ("bc" if method == "boxcox" else "yj"), f"stats.{method}(df[{c!r}].dropna())[0]  # lambda={lam:.4f}"
        elif method in ("bin_equal", "bin_quantile"):
            k = int(_num(p, "bins", 5))
            if k < 2: raise ValueError("Use at least 2 bins.")
            try:
                y = pd.cut(x, k) if method == "bin_equal" else pd.qcut(x, k, duplicates="drop")
            except ValueError as e:
                raise ValueError(f"Could not bin '{c}': {e}")
            y = y.astype(str).where(x.notna())
            suf = f"bin{k}"
            expr = f"pd.{'cut' if method == 'bin_equal' else 'qcut'}(df[{c!r}], {k}).astype(str)"
        else:
            raise ValueError(f"Unknown transformation '{method}'.")
        name = put(c, suf, y)
        code.append(f"df[{name!r}] = {expr}")
        msgs.append(name)
    return df, f"Applied {method} to {len(cols)} column(s) → " + (", ".join(msgs[:8]) + ("…" if len(msgs) > 8 else "")) + ".", "\n".join(code)


def op_derive(df, p):
    name, expr = (p.get("name") or "").strip(), (p.get("expression") or "").strip()
    if not name or not expr:
        raise ValueError("Provide a new column name and an expression (e.g. income / loan_amount).")
    try:
        # backtick-quote column names with spaces:  `Merchant Category`
        df[name] = df.eval(expr, engine="python")
    except Exception as e:
        raise ValueError(f"Could not evaluate expression: {e}")
    return df, f"Created column '{name}' = {expr}.", f"df[{name!r}] = df.eval({expr!r})"


# registry ---------------------------------------------------------------------------------------
OPS = {
    "standardize_missing": op_standardize_missing,
    "drop_missing_rows": op_drop_missing_rows,
    "drop_missing_cols": op_drop_missing_cols,
    "impute": op_impute,
    "drop_duplicates": op_drop_duplicates,
    "outliers": op_outliers,
    "range_rule": op_range_rule,
    "convert_type": op_convert_type,
    "text_clean": op_text_clean,
    "map_values": op_map_values,
    "group_rare": op_group_rare,
    "rename": op_rename,
    "drop_columns": op_drop_columns,
    "transform": op_transform,
    "derive": op_derive,
}
