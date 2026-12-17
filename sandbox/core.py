"""Core utilities: JSON safety, file loading, column kinds, filters, outlier maths and the Session (undo/redo/reset)."""
from __future__ import annotations

import datetime as dt
import io
import json
import math
import re
from collections import OrderedDict
from typing import Any

import numpy as np
import pandas as pd

MAX_ROWS = 1_000_000
MAX_HISTORY = 40

# Strings that usually mean "no value" (used for *detection*; the user chooses what to convert)
PLACEHOLDERS = [
    "", "n/a", "na", "nan", "null", "none", "nil", "missing", "unknown", "?", "-", "--",
    "#n/a", "undefined", "not available", "not applicable", "tbd", "n.a.",
]


# --------------------------------------------------------------------------- JSON
def jsonable(o: Any) -> Any:
    """Recursively convert numpy / pandas objects to plain JSON types (NaN/inf -> None)."""
    if o is None:
        return None
    if isinstance(o, (str, bool)):
        return o
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonable(v) for v in o.tolist()]
    if o is pd.NaT:
        return None
    if isinstance(o, (pd.Timestamp, dt.datetime, dt.date)):
        return o.isoformat()
    if isinstance(o, (pd.Period, pd.Timedelta, pd.Interval)):
        return str(o)
    try:
        if pd.isna(o):
            return None
    except (TypeError, ValueError):
        pass
    return str(o)


def records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> list of JSON-safe dict rows."""
    if df.empty:
        return []
    return json.loads(df.to_json(orient="records", date_format="iso", default_handler=str))


# --------------------------------------------------------------------------- loading
def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return raw.decode("utf-8", errors="replace")


def _sniff_delimiter(text: str) -> str:
    lines = [ln for ln in text.splitlines()[:10] if ln.strip()]
    best, best_score = ",", -1
    for d in [",", ";", "\t", "|"]:
        counts = [ln.count(d) for ln in lines]
        if not counts or counts[0] == 0:
            continue
        consistent = sum(1 for c in counts if c == counts[0])
        score = consistent * 100 + counts[0]
        if score > best_score:
            best, best_score = d, score
    return best


def _read_csv(raw: bytes) -> pd.DataFrame:
    text = _decode(raw)
    sep = _sniff_delimiter(text)
    return pd.read_csv(io.StringIO(text), sep=sep, keep_default_na=False, na_values=[""], low_memory=False)


def _read_json(raw: bytes) -> pd.DataFrame:
    text = _decode(raw).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return pd.read_json(io.StringIO(text), lines=True)  # JSON Lines
    if isinstance(obj, list):
        if obj and all(isinstance(r, dict) for r in obj):
            return pd.json_normalize(obj)
        return pd.DataFrame({"value": obj})
    if isinstance(obj, dict):
        # {"data": [ {...}, ... ]}  /  {"records": [...]}
        for v in obj.values():
            if isinstance(v, list) and v and all(isinstance(r, dict) for r in v):
                return pd.json_normalize(v)
        if all(isinstance(v, list) for v in obj.values()):
            return pd.DataFrame(obj)
        return pd.json_normalize(obj)
    raise ValueError("Unsupported JSON structure (expected a list of records or a dict of columns).")


def read_table(raw: bytes, filename: str, sheet: str | None = None) -> tuple[pd.DataFrame, list[str], str | None]:
    """Parse CSV / Excel / JSON bytes. Returns (df, sheet_names, chosen_sheet)."""
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    sheets: list[str] = []
    chosen = None
    if ext in ("xlsx", "xlsm", "xls"):
        xl = pd.ExcelFile(io.BytesIO(raw))
        sheets = list(xl.sheet_names)
        chosen = sheet if sheet in sheets else sheets[0]
        df = xl.parse(chosen, keep_default_na=False, na_values=[""])
    elif ext == "json":
        df = _read_json(raw)
    elif ext in ("csv", "tsv", "txt", ""):
        df = _read_csv(raw)
    else:
        try:
            df = _read_csv(raw)
        except Exception:
            df = _read_json(raw)
    return _postprocess(df), sheets, chosen


def _postprocess(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.shape[1] == 0:
        raise ValueError("The file contains no columns.")
    if len(df) > MAX_ROWS:
        raise ValueError(f"Dataset has {len(df):,} rows; the sandbox limit is {MAX_ROWS:,}.")
    df = df.copy()
    # unique, string column names
    seen: dict[str, int] = {}
    new_cols = []
    for c in df.columns:
        c = str(c)
        if c in seen:
            seen[c] += 1
            c = f"{c}.{seen[c]}"
        else:
            seen[c] = 0
        new_cols.append(c)
    df.columns = new_cols
    # drop fully empty "Unnamed" columns that Excel/CSV exports often contain
    drop = [c for c in df.columns if c.lower().startswith("unnamed") and df[c].isna().all()]
    df = df.drop(columns=drop)
    # nested objects -> JSON strings so that they stay hashable
    for c in df.columns:
        if df[c].dtype == object:
            sample = df[c].dropna().head(50)
            if any(isinstance(v, (list, dict)) for v in sample):
                df[c] = df[c].map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    if df.shape[1] == 0:
        raise ValueError("No usable columns found.")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- column kinds
def kind_of(s: pd.Series) -> str:
    """numeric | categorical | datetime | boolean | text"""
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    if isinstance(s.dtype, pd.CategoricalDtype):
        return "categorical"
    nn = s.dropna()
    if len(nn) == 0:
        return "categorical"
    try:
        nun = nn.nunique()
    except TypeError:
        return "text"
    if nun <= 50 or nun / len(nn) <= 0.05:
        return "categorical"
    return "text"


def kinds(df: pd.DataFrame) -> dict[str, str]:
    return {c: kind_of(df[c]) for c in df.columns}


def cols_of(df: pd.DataFrame, *wanted: str) -> list[str]:
    k = kinds(df)
    return [c for c in df.columns if k[c] in wanted]


def cat_like(df: pd.DataFrame) -> list[str]:
    return cols_of(df, "categorical", "boolean")


_ID_RE = re.compile(r"(^|[^a-z])id$|^id([^a-z]|$)|_id_|^s\.?no\.?$|^sno$|uuid|^index$", re.I)


def is_id_like(name: str, s: pd.Series) -> bool:
    nn = s.dropna()
    if len(nn) == 0:
        return False
    if not _ID_RE.search(name.strip().lower()):
        return False
    return nn.nunique() > 20 or nn.nunique() / len(nn) > 0.5


# --------------------------------------------------------------------------- cleaning helpers
_NUM_STRIP = re.compile(r"[\s,$€£₹¥%()]")


def to_numeric_clean(s: pd.Series) -> pd.Series:
    """Parse numbers stored as text: '$1,234.50' -> 1234.5, '(12)' -> -12, '15%' -> 15."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    t = s.astype(str).str.strip()
    neg = t.str.match(r"^\(.*\)$")
    t = t.str.replace(_NUM_STRIP, "", regex=True)
    out = pd.to_numeric(t, errors="coerce").astype(float)
    out = out.where(~neg, -out.abs())
    out[s.isna()] = np.nan
    return out


def parse_dates(s: pd.Series, fmt: str | None = None, dayfirst: bool = False) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    t = s.where(s.notna(), None)
    try:
        if fmt:
            out = pd.to_datetime(t, errors="coerce", format=fmt)
        else:
            out = pd.to_datetime(t, errors="coerce", format="mixed", dayfirst=dayfirst)
    except (ValueError, TypeError):
        out = pd.to_datetime(t, errors="coerce", dayfirst=dayfirst)
    try:
        if getattr(out.dt, "tz", None) is not None:
            out = out.dt.tz_convert(None)
    except Exception:
        pass
    return out


def placeholder_mask(s: pd.Series, tokens: list[str] | None = None) -> pd.Series:
    """True where an object value is a placeholder such as 'N/A' or '?' (real NaN excluded)."""
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        return pd.Series(False, index=s.index)
    toks = {t.strip().lower() for t in (tokens if tokens is not None else PLACEHOLDERS)}
    return s.notna() & s.astype(str).str.strip().str.lower().isin(toks)


def outlier_bounds(s: pd.Series, method: str = "iqr", thr: float | None = None,
                   lo_pct: float = 1, hi_pct: float = 99) -> tuple[float, float]:
    x = pd.to_numeric(s, errors="coerce").dropna().astype(float)
    if len(x) < 4:
        return -np.inf, np.inf
    if method == "iqr":
        k = 1.5 if thr is None else float(thr)
        q1, q3 = x.quantile(0.25), x.quantile(0.75)
        iqr = q3 - q1
        return float(q1 - k * iqr), float(q3 + k * iqr)
    if method == "zscore":
        k = 3.0 if thr is None else float(thr)
        sd = x.std()
        if not sd or math.isnan(sd):
            return -np.inf, np.inf
        return float(x.mean() - k * sd), float(x.mean() + k * sd)
    if method == "modz":
        k = 3.5 if thr is None else float(thr)
        med = x.median()
        mad = (x - med).abs().median()
        if not mad:
            return -np.inf, np.inf
        w = k * mad / 0.6745
        return float(med - w), float(med + w)
    if method == "percentile":
        return float(x.quantile(lo_pct / 100)), float(x.quantile(hi_pct / 100))
    raise ValueError(f"Unknown outlier method '{method}'.")


def outlier_mask(s: pd.Series, method="iqr", thr=None, lo_pct=1, hi_pct=99) -> pd.Series:
    x = pd.to_numeric(s, errors="coerce")
    lo, hi = outlier_bounds(x, method, thr, lo_pct, hi_pct)
    return (x < lo) | (x > hi)


# --------------------------------------------------------------------------- filters
def apply_filters(df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    if not filters:
        return df
    mask = pd.Series(True, index=df.index)
    for f in filters:
        c = f.get("col")
        if c not in df.columns:
            continue
        s = df[c]
        t = f.get("type")
        if t == "range":
            lo, hi = f.get("min"), f.get("max")
            if pd.api.types.is_datetime64_any_dtype(s):
                if lo not in (None, ""):
                    mask &= s >= pd.to_datetime(lo)
                if hi not in (None, ""):
                    mask &= s <= pd.to_datetime(hi) + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
            else:
                x = pd.to_numeric(s, errors="coerce")
                if lo not in (None, ""):
                    mask &= x >= float(lo)
                if hi not in (None, ""):
                    mask &= x <= float(hi)
        elif t == "in":
            vals = {str(v) for v in f.get("values", [])}
            txt = s.astype(object).where(s.notna(), "(missing)").astype(str)
            mask &= txt.isin(vals)
        elif t == "contains":
            txt = str(f.get("text", ""))
            if txt:
                mask &= s.astype(str).str.contains(txt, case=False, regex=False, na=False)
        elif t == "missing":
            mask &= s.isna() if f.get("mode") == "missing" else s.notna()
    return df[mask]


def filters_code(filters: list[dict]) -> str:
    """Equivalent pandas code for a list of filters (used in the exported script)."""
    lines = ["_mask = pd.Series(True, index=df.index)"]
    for f in filters:
        c, t = f.get("col"), f.get("type")
        if t == "range":
            lo, hi = f.get("min"), f.get("max")
            ex = f"pd.to_numeric(df[{c!r}], errors='coerce')" if f.get("_numeric", True) else f"df[{c!r}]"
            if lo not in (None, ""):
                lines.append(f"_mask &= {ex} >= {float(lo) if str(lo).replace('.', '', 1).replace('-', '', 1).isdigit() else repr(lo)}" if str(lo).replace('.', '', 1).replace('-', '', 1).isdigit() else f"_mask &= df[{c!r}] >= pd.to_datetime({lo!r})")
            if hi not in (None, ""):
                lines.append(f"_mask &= {ex} <= {float(hi)}" if str(hi).replace('.', '', 1).replace('-', '', 1).isdigit() else f"_mask &= df[{c!r}] <= pd.to_datetime({hi!r})")
        elif t == "in":
            lines.append(f"_mask &= df[{c!r}].astype(str).isin({[str(v) for v in f.get('values', [])]!r})")
        elif t == "contains":
            lines.append(f"_mask &= df[{c!r}].astype(str).str.contains({str(f.get('text', ''))!r}, case=False, regex=False, na=False)")
        elif t == "missing":
            lines.append(f"_mask &= df[{c!r}].{'isna' if f.get('mode') == 'missing' else 'notna'}()")
    lines.append("df = df[_mask]")
    return "\n".join(lines)


def describe_filter(f: dict) -> str:
    t, c = f.get("type"), f.get("col")
    if t == "range":
        return f"{c} ∈ [{f.get('min') or '−∞'}, {f.get('max') or '+∞'}]"
    if t == "in":
        v = f.get("values", [])
        return f"{c} in {', '.join(map(str, v[:3]))}{'…' if len(v) > 3 else ''}"
    if t == "contains":
        return f"{c} contains '{f.get('text')}'"
    if t == "missing":
        return f"{c} is {'missing' if f.get('mode') == 'missing' else 'not missing'}"
    return str(c)


# --------------------------------------------------------------------------- session
class Session:
    """Holds the dataset, the cleaning history (undo / redo / reset), filters and the activity log."""

    def __init__(self) -> None:
        self.name: str | None = None
        self.source_ext: str = "csv"
        self.original: pd.DataFrame | None = None
        self.df: pd.DataFrame | None = None
        self.undo_stack: list[tuple[pd.DataFrame, list[dict]]] = []
        self.redo_stack: list[tuple[pd.DataFrame, list[dict]]] = []
        self.log: list[dict] = []
        self.filters: list[dict] = []
        self.sheets: list[str] = []
        self.sheet: str | None = None
        self.raw: bytes | None = None
        self.version = 0
        self.initial_quality: float | None = None

    # -- state
    @property
    def loaded(self) -> bool:
        return self.df is not None

    def require(self) -> pd.DataFrame:
        if self.df is None:
            raise ValueError("No dataset loaded yet. Upload a file or pick a sample dataset first.")
        return self.df

    def view(self) -> pd.DataFrame:
        return apply_filters(self.require(), self.filters)

    def _bump(self) -> None:
        self.version += 1

    def load(self, df: pd.DataFrame, name: str, ext: str = "csv", sheets=None, sheet=None, raw=None) -> None:
        self.name, self.source_ext = name, ext
        self.original = df.copy()
        self.df = df.copy()
        self.undo_stack, self.redo_stack, self.log, self.filters = [], [], [], []
        self.sheets, self.sheet, self.raw = sheets or [], sheet, raw
        self.initial_quality = None
        self._bump()

    # -- operations
    def apply(self, op: str, params: dict, ops_table: dict) -> dict:
        df = self.require()
        if op == "apply_filters":
            if not self.filters:
                raise ValueError("There are no active filters to apply.")
            before = len(df)
            new = apply_filters(df, self.filters)
            summary = f"Applied {len(self.filters)} filter(s) permanently: kept {len(new):,} of {before:,} rows."
            code = filters_code(self.filters)
            self.filters = []
        else:
            if op not in ops_table:
                raise ValueError(f"Unknown operation '{op}'.")
            before = len(df)
            new, summary, code = ops_table[op](df.copy(), params or {})
        self.undo_stack.append((df, list(self.log)))
        self.undo_stack = self.undo_stack[-MAX_HISTORY:]
        self.redo_stack.clear()
        self.df = new.reset_index(drop=True) if op in ("drop_duplicates", "outliers", "drop_missing_rows", "range_rule", "apply_filters") else new
        entry = {
            "n": len(self.log) + 1,
            "time": dt.datetime.now().strftime("%H:%M:%S"),
            "op": op,
            "params": jsonable(params),
            "summary": summary,
            "code": code,
            "rows_before": before,
            "rows_after": len(self.df),
            "cols_after": self.df.shape[1],
        }
        self.log.append(entry)
        self._bump()
        return entry

    def undo(self) -> bool:
        if not self.undo_stack:
            return False
        self.redo_stack.append((self.df, list(self.log)))
        self.df, self.log = self.undo_stack.pop()
        self._bump()
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        self.undo_stack.append((self.df, list(self.log)))
        self.df, self.log = self.redo_stack.pop()
        self._bump()
        return True

    def reset(self) -> None:
        self.require()
        self.df = self.original.copy()
        self.undo_stack, self.redo_stack, self.log, self.filters = [], [], [], []
        self._bump()


class SessionStore:
    def __init__(self, max_sessions: int = 20) -> None:
        self.sessions: "OrderedDict[str, Session]" = OrderedDict()
        self.max = max_sessions

    def get(self, sid: str | None) -> tuple[str, Session]:
        import uuid
        if sid and sid in self.sessions:
            self.sessions.move_to_end(sid)
            return sid, self.sessions[sid]
        sid = uuid.uuid4().hex
        self.sessions[sid] = Session()
        while len(self.sessions) > self.max:
            self.sessions.popitem(last=False)
        return sid, self.sessions[sid]
