"""Table interpretation for FinQA tables (tools v2).

FinQA tables are lists of string rows produced by FinQA's own preprocessing.
Real formats observed in the train split:
  * period header        ['', '2015', '2014', '2013']
  * corner-unit header   ['( millions of barrels )', '2008']   ['in millions', 'year ended december 2012', ...]
  * text header          ['plan category', 'securities to be issued ...', ...]
  * flattened spans      ['contractual obligations', 'payments due by period ( in thousands ) 2011', ...]
  * multi-row header     header label row followed by a second label/period row
  * no header            first row is already data ['net tangible assets acquired ...', '$ 24800']
  * value annotations    '-30 ( 30 )', '28.6% ( 28.6 % )', '( 3 ) % (  % )', '$ -20 ( 20 )'
  * code-point artifacts FinQA rendered some unicode punctuation as its code point:
                         U+2014 em dash -> '2014', U+2013 en dash -> '2013', U+2019 -> '2019'
                         (e.g. '$ 2014' for a nil cell, "alcoa 2019s").

Principles: every raw cell is preserved verbatim with its evidence id; any
interpretation (header role, numeric parse, unit, dash artifact) is an
annotation with a stated rule, never a replacement of the raw text.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

PARSER_VERSION = "table-parser-v2"

YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")
_UNIT_PATTERNS = [
    (re.compile(r"\bin\s+(thousands|millions|billions)\b", re.I), None),
    (re.compile(r"\b(thousands|millions|billions)\s+of\s+(dollars|barrels|shares|tons|units)\b", re.I), None),
    (re.compile(r"\(\s*(thousands|millions|billions)\s+of\s+[a-z ]+?\)", re.I), None),
    (re.compile(r"\$\s*in\s+(thousands|millions|billions)\b", re.I), None),
    (re.compile(r"\(\s*(thousands|millions|billions)\s*\)", re.I), None),
    (re.compile(r"\b(\$\s*\d*\s*(?:thousands|millions|billions))\b", re.I), None),
]
_PERIOD_WORDS = re.compile(r"\b(fiscal|year|years|ended|quarter|month|months|december|june|september|march|"
                           r"q[1-4]|january|february|april|may|july|august|october|november|as of|period)\b", re.I)
_NUM_CORE = r"-?\$?\s*-?\d[\d,]*(?:\.\d+)?|-?\$?\s*-?\.\d+"
_DASH_ARTIFACT = re.compile(r"^\$?\s*(2014|2013)\s*$")
_NIL = {"", "-", "--", "n/a", "na", "nm", "n/m", "none", "*", "—", "–"}


@dataclass
class ParsedCell:
    raw: str
    value: float | None = None
    is_percent: bool = False
    note: str | None = None


@dataclass
class Column:
    index: int
    label: str
    header_cells: list[str]
    years: list[str]
    unit: str | None = None
    unit_source: str | None = None


@dataclass
class ParsedTable:
    parser_version: str
    header_rows: list[int]
    header_status: str            # detected | missing | single_row_only
    columns: list[Column]
    corner_label: str | None
    data_rows: list[int]
    units: list[dict]
    ragged: bool
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


_MONTHS = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
_DASH_IN_RANGE = re.compile(rf"\b(2013|2014)\s+(?={_MONTHS}\b)", re.I)
_APOS = re.compile(r"(?<=[a-z])\s*2019s\b|\b2019s\b", re.I)


def clean_label(text: str) -> tuple[str, list[str]]:
    """Undo FinQA code-point artifacts inside *labels* (never inside value cells):
    '2013'/'2014' directly before a month name inside a date range -> en/em dash,
    '2019s' -> "'s".  Returns (cleaned, list of applied rules)."""
    applied = []
    t, n = _DASH_IN_RANGE.subn("- ", text)
    if n:
        applied.append("codepoint_dash_in_date_range")
    t, n = _APOS.subn("'s", t)
    if n:
        applied.append("codepoint_apostrophe")
    return t, applied


def _years(text: str) -> list[str]:
    out = []
    for y in YEAR_RE.findall(clean_label(text)[0]):
        if y not in out:
            out.append(y)
    return out


def _strip(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def is_year_like(cell: str) -> bool:
    c = _strip(cell).lower()
    if not c:
        return False
    if re.fullmatch(r"(fy\s*)?(19[5-9]\d|20[0-4]\d)(\s*\(\s*\w+\s*\))?", c):
        return True
    return bool(YEAR_RE.search(c)) and bool(_PERIOD_WORDS.search(c))


def parse_cell(raw: str) -> ParsedCell:
    """Conservative numeric parse.  Primary value = first numeric token before an
    annotation in parentheses; '( x )' alone = negative (accounting convention)."""
    s = _strip(raw)
    low = s.lower()
    if low in _NIL:
        return ParsedCell(raw, None, False, "nil" if low else "empty")
    if _DASH_ARTIFACT.match(s):
        return ParsedCell(raw, None, False, "possible_dash_artifact_or_year")
    m = re.match(r"^\(\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)\s*\)\s*(%?)", s)
    if m:  # '( 3 ) % (  % )' or '( 1,234 )'
        v = -float(m.group(1).replace(",", ""))
        pct = bool(m.group(2)) or s.replace(" ", "").startswith("(") and "%" in s[: m.end() + 2]
        return ParsedCell(raw, v, pct, "parentheses_negative")
    m = re.match(r"^\$?\s*(-?\$?\s*-?\d[\d,]*(?:\.\d+)?|-?\.\d+)\s*(%?)", s)
    if m:
        core = m.group(1).replace("$", "").replace(" ", "").replace(",", "")
        if core.startswith("--"):
            core = core[1:]
        try:
            v = float(core)
        except ValueError:
            return ParsedCell(raw, None, False, "unparsed")
        rest = s[m.end():].strip()
        note = None
        if rest:
            note = "annotation_ignored" if rest.startswith("(") else "trailing_text"
        return ParsedCell(raw, v, bool(m.group(2)), note)
    return ParsedCell(raw, None, False, "text")


def _numeric_share(cells: list[str]) -> float:
    vals = [c for c in cells if _strip(c)]
    if not vals:
        return 0.0
    num = sum(1 for c in vals if parse_cell(c).value is not None and not is_year_like(c))
    return num / len(vals)


def _row_is_header_like(row: list[str]) -> bool:
    body = row[1:] if len(row) > 1 else row
    nonempty = [c for c in body if _strip(c)]
    if not nonempty:
        return bool(_strip(row[0])) and len(row) > 1  # section label row, e.g. ['2014:', '', '']
    if all(is_year_like(c) for c in nonempty):
        return True
    return _numeric_share(body) == 0.0


def find_units(text: str) -> list[str]:
    out = []
    for rx, _ in _UNIT_PATTERNS:
        for m in rx.finditer(text):
            out.append(m.group(1).lower().replace(" ", "") if m.group(1) else m.group(0).lower())
    return out


def _norm_unit(u: str) -> str:
    for w in ("thousands", "millions", "billions"):
        if w in u:
            return w
    return u


def parse_table(table: list[list[str]]) -> ParsedTable:
    if not table:
        return ParsedTable(PARSER_VERSION, [], "missing", [], None, [], [], False, ["empty table"])
    ncols = max(len(r) for r in table)
    ragged = len({len(r) for r in table}) > 1
    header_rows: list[int] = []
    for r in range(min(3, len(table) - 1)):
        if _row_is_header_like(table[r]):
            header_rows.append(r)
        else:
            break
    notes: list[str] = []
    if len(header_rows) == len(table):
        header_rows = header_rows[:1]
    if not header_rows:
        status = "missing"
        notes.append("first row contains numeric data; no header row detected")
    else:
        status = "detected"
    corner = _strip(" ".join(table[r][0] for r in header_rows if table[r])) or None
    # Merged header cells: in all but the last header row, a label followed by empty
    # cells is propagated rightwards (typical spanning layout).  Annotated, not hidden.
    hgrid = [[table[r][c] if c < len(table[r]) else "" for c in range(ncols)] for r in header_rows]
    for i in range(len(hgrid) - 1):
        last = ""
        for c in range(1, ncols):
            if _strip(hgrid[i][c]):
                last = hgrid[i][c]
            elif last:
                hgrid[i][c] = last
                notes.append(f"header row {header_rows[i]}: label {last!r} propagated to column {c}")
    columns = []
    for c in range(ncols):
        hcells = [hgrid[i][c] for i in range(len(header_rows))]
        raw_label = _strip(" ".join(h for h in hcells if _strip(h)))
        label, applied = clean_label(raw_label)
        if applied:
            notes.append(f"column {c} label: {', '.join(applied)}")
        if not label:
            label = f"column_{c}" if c else "row_label"
        years = _years(" ".join(hcells))
        units = [_norm_unit(u) for u in find_units(" ".join(hcells))] if hcells else []
        col = Column(c, label, hcells, years)
        if units:
            col.unit, col.unit_source = units[0], f"header cell column {c}"
        columns.append(col)
    unit_list = []
    if corner:
        for u in find_units(corner):
            unit_list.append({"unit": _norm_unit(u), "scope": "table", "source": "header corner cell",
                              "evidence_id": f"table_0.row_{header_rows[0]}", "span": corner})
    for col in columns[1:]:
        if col.unit:
            unit_list.append({"unit": col.unit, "scope": f"column {col.index}", "source": col.unit_source,
                              "evidence_id": f"table_0.row_{header_rows[0]}" if header_rows else None,
                              "span": col.label})
    data_rows = [r for r in range(len(table)) if r not in header_rows]
    for r in data_rows:
        for u in find_units(table[r][0] if table[r] else ""):
            unit_list.append({"unit": _norm_unit(u), "scope": f"row {r}", "source": "row label",
                              "evidence_id": f"table_0.row_{r}", "span": table[r][0]})
    seen2 = set()
    unit_list = [u for u in unit_list if not ((u["unit"], u["span"], u["scope"]) in seen2
                                              or seen2.add((u["unit"], u["span"], u["scope"])))]
    if ragged:
        notes.append("rows have different lengths")
    return ParsedTable(PARSER_VERSION, header_rows, status, columns, corner, data_rows, unit_list, ragged, notes)


def page_unit_mentions(sentences: list[tuple[str, str]]) -> list[dict]:
    """(evidence_id, text) -> unit phrases found in page text (scope: page, inferred applicability)."""
    out = []
    for eid, text in sentences:
        for u in find_units(text):
            out.append({"unit": _norm_unit(u), "scope": "page_text", "source": "page sentence",
                        "evidence_id": eid, "span": text[:160]})
    return out
