#!/usr/bin/env python3
"""Apply full-line-width, readable, content-weighted LaTeX table layouts.

Only presentation is changed. Cell values, captions, labels and row ordering are
checked before writing. No resizebox or font reduction is used. The formatter
can be re-run after deterministic table reconstruction and handles newly added
tabular, tabularx and longtable fragments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

BEGIN = re.compile(r"\\begin\{(tabularx|tabular|longtable)\}")
SETUP = re.compile(r"\\PublicationTableSetup\{\d+\}\s*")
FONT = re.compile(r"\\(?:scriptsize|footnotesize|small)(?![A-Za-z])")

STYLE = r"""% Full-width publication tables: body-size type, wrapping content and aligned edges.
% Required packages: array and booktabs; longtable for multipage tables.
\newlength{\PublicationTableWidth}
\newcommand{\PublicationTableSetup}[1]{%
  \normalsize
  \setlength{\tabcolsep}{3pt}%
  \renewcommand{\arraystretch}{1.12}%
  \setlength{\extrarowheight}{0.6pt}%
  \setlength{\PublicationTableWidth}{\dimexpr\linewidth-#1\tabcolsep\relax}%
  \ifdefined\LTleft\setlength{\LTleft}{0pt plus 1fill}\setlength{\LTright}{0pt plus 1fill}\setlength{\LTcapwidth}{\linewidth}\fi
}
"""


def group(text: str, start: int) -> tuple[str, int]:
    while start < len(text) and text[start].isspace():
        start += 1
    if start >= len(text) or text[start] != "{":
        raise ValueError(f"Expected a group near {text[start:start+60]!r}")
    depth, i = 1, start + 1
    while i < len(text):
        if text[i] == "\\":
            i += 2
            continue
        if text[i] == "{": depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0: return text[start+1:i], i+1
        i += 1
    raise ValueError("Unclosed LaTeX group")


def table_blocks(text: str) -> list[dict]:
    blocks = []
    for m in BEGIN.finditer(text):
        pos = m.end()
        # Optional vertical-alignment argument is not used in this paper, but
        # accepting it makes the formatter useful for an added table.
        while pos < len(text) and text[pos].isspace(): pos += 1
        if text[pos:pos+1] == "[": pos = text.index("]", pos)+1
        if m.group(1) == "tabularx": _, pos = group(text, pos)
        spec, pos = group(text, pos)
        end_tag = "\\end{" + m.group(1) + "}"
        stop = text.index(end_tag, pos)
        blocks.append({"start": m.start(), "header_end": pos, "body_end": stop,
                       "end": stop+len(end_tag), "env": m.group(1),
                       "spec": spec, "body": text[pos:stop]})
    return blocks


def split_top(text: str, separator: str) -> list[str]:
    depth = 0
    parts, start, i = [], 0, 0
    while i < len(text):
        if depth == 0 and text.startswith(separator, i):
            parts.append(text[start:i]); i += len(separator); start = i
            continue
        ch = text[i]
        if ch == "\\": i += 2; continue
        if ch == "{": depth += 1
        elif ch == "}": depth -= 1
        i += 1
    parts.append(text[start:])
    return parts


def rows(body: str) -> list[list[str]]:
    result = []
    # The caption occurs before the first top rule in existing longtables.
    body = body[body.find("\\toprule"):] if "\\toprule" in body else body
    for row in split_top(body, r"\\"):
        row = re.sub(r"\\(?:toprule|midrule|bottomrule|endfirsthead|endhead|endfoot|endlastfoot)\b", "", row)
        row = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^}]*\}", "", row)
        row = re.sub(r"\\addlinespace(?:\[[^]]*\])?", "", row)
        row = re.sub(r"(?m)^\s*%[^\n]*", "", row).strip()
        if not row or "&" not in row: continue
        result.append([x.strip() for x in split_top(row, "&")])
    return result


def span(cell: str) -> int:
    m = re.match(r"\\multicolumn\{(\d+)\}", cell)
    return int(m.group(1)) if m else 1


def plain(cell: str) -> str:
    # Approximate visible text for width allocation, never for table content.
    if cell.startswith(r"\multicolumn"):
        _, pos = group(cell, len(r"\multicolumn"))
        _, pos = group(cell, pos)
        cell, _ = group(cell, pos)
    cell = cell.replace(r"\allowbreak", "")
    cell = re.sub(r"\\(?:shortstack|parbox)(?:\[[^]]*\])?", "", cell)
    cell = cell.replace(r"\linewidth", "")
    cell = re.sub(r"\\(?:raggedright|raggedleft|centering|arraybackslash)\b", "", cell)
    pairs = {r"\pm": "±", r"\times": "×", r"\rho": "ρ", r"\Gamma": "Γ",
             r"\Delta": "Δ", r"\Lambda": "Λ", r"\widehat": "", r"\hat": "",
             r"\ge": "≥", r"\le": "≤", r"\infty": "∞", r"\%": "%",
             r"\,": " ", r"\;": " ", r"\!": "", r"\|": "|", r"\_": "_"}
    for a, b in pairs.items(): cell = cell.replace(a, b)
    cell = cell.replace(r"\\", " ")
    cell = re.sub(r"\\[A-Za-z]+\*?", "", cell)
    cell = re.sub(r"[{}$]", "", cell)
    cell = cell.replace("~", " ")
    cell = re.sub(r",\s+(?=[+\-\d])", ",", cell)
    return re.sub(r"\s+", " ", cell).strip()


def point_width(text: str) -> float:
    # Times-like character widths at 10 pt. This deliberately allocates by
    # actual content length instead of assuming equal-width numeric columns.
    widths = {"i": 2.78, "l": 2.78, "I": 3.33, "m": 7.78, "w": 7.22,
              "M": 8.89, "W": 9.44, " ": 2.5, ".": 2.5, ",": 2.5,
              ":": 2.78, ";": 2.78, "-": 3.33, "+": 5.64, "±": 5.64,
              "(": 3.33, ")": 3.33, "[": 3.33, "]": 3.33, "/": 2.78}
    return sum(widths.get(ch, 5.0 if ch.isdigit() else 6.67 if ch.isupper() else 4.44) for ch in text)


def infer_columns(body: str) -> tuple[list[float], list[str], dict]:
    rr = rows(body)
    if not rr: raise ValueError("Table has no recognizable rows")
    n = max(sum(span(c) for c in r) for r in rr)
    cc = [[] for _ in range(n)]
    for r in rr:
        if sum(span(c) for c in r) != n: continue
        j = 0
        for c in r:
            s = span(c)
            if s == 1: cc[j].append(plain(c))
            j += s
    minimum, desired, align = [], [], []
    for j, col in enumerate(cc):
        body_col = col[1:] or col
        numeric = sum(not re.search("[A-Za-z]", c) for c in body_col) >= 0.65 * len(body_col)
        alignment = "left" if j == 0 else "right" if j == n-1 or numeric else "left"
        align.append(alignment)
        token_w = []
        for c in col:
            # Wrapped word/number groups set a floor; hyphenated labels may
            # break at hyphens. Semicolon/CI and comma breakpoints are inserted.
            tokens = re.split(r"[\s,;:/]+|(?<=[A-Za-z])-", c)
            token_w.extend(point_width(t) for t in tokens if t)
        low = max(22.0, min(max(token_w, default=22.0) + 2.5, 115.0))
        full = max((point_width(c) for c in col), default=low)
        high = max(low, min(full + 4.0, 205.0 if not numeric else 115.0))
        minimum.append(low); desired.append(high)
    # Both manuscript page widths are close to 490 pt. Fractions subsequently
    # multiply the actual local linewidth, so the final table always fits it.
    available = 487.0 - 6.0 * (n-1)
    sum_min = sum(minimum)
    if sum_min > available:
        widths = [x * available / sum_min for x in minimum]
    elif sum(desired) <= available:
        extra = available - sum(desired)
        widths = [d + extra*d/sum(desired) for d in desired]
    else:
        remaining = available - sum_min
        flex = [d-m for d,m in zip(desired, minimum)]
        widths = [m + remaining*f/sum(flex) for m,f in zip(minimum, flex)]
    weights = [round(x/sum(widths), 6) for x in widths]
    weights[-1] = round(1.0 - sum(weights[:-1]), 6)
    return weights, align, {"columns": n, "rows": len(rr), "minimum_pt": minimum,
                            "desired_pt": desired, "approx_content_widths_pt": widths}


def breakable_shortstacks(body: str, align: list[str]) -> str:
    # Keep explicit header line breaks while permitting further wrapping.
    out, start = [], 0
    for m in re.finditer(r"\\shortstack(?:\[[lcr]\])?", body):
        content, end = group(body, m.end())
        # Use a left-aligned internal block; the column itself sets final-edge
        # alignment. Header content no longer forms an oversized rigid box.
        out.append(body[start:m.start()])
        prefix = body[:m.start()]
        current = split_top(prefix, r"\\")[-1]
        col = sum(span(c.strip()) for c in split_top(current, "&")[:-1])
        a = align[min(col, len(align)-1)]
        atex = r"\raggedleft" if a == "right" else r"\raggedright"
        out.append(r"\parbox[t]{\linewidth}{"+atex+" "+content+"}")
        start = end
    out.append(body[start:])
    return "".join(out)


def presentation_body(body: str, align: list[str], n: int) -> str:
    body = body.replace(r"\allowbreak", "")
    body = breakable_shortstacks(body, align)
    # A full-width explanatory cell must not exceed the table width.
    body = re.sub(r"\\multicolumn\{"+str(n)+r"\}\{>\{\\raggedright\\arraybackslash\}p\{0\.95\\linewidth\}\}",
                  lambda _: r"\multicolumn{"+str(n)+r"}{@{}>{\raggedright\arraybackslash}p{\linewidth}@{}}", body)
    # Allow a displayed point estimate to wrap before its CI. All values and
    # punctuation remain unchanged; no discretionary hyphens enter numbers.
    body = body.replace(r"\;[", r"\;\allowbreak[")
    body = re.sub(r"(?<=\d),\s*(?=[+\-\d])", lambda _: r",\allowbreak ", body)
    return body


def data_fingerprint(text: str) -> str:
    # Captions and labels are handled separately. For all cells, remove only
    # layout wrappers; this guards both data and row/column ordering.
    values = []
    for b in table_blocks(text):
        for r in rows(b["body"]):
            values.append([plain(c) for c in r])
    encoded = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def caption_fingerprint(text: str) -> str:
    captions = []
    for m in re.finditer(r"\\caption(?:\*)?(?![A-Za-z])", text):
        pos = m.end()
        while pos < len(text) and text[pos].isspace(): pos += 1
        if text[pos:pos+1] == "[": pos = text.index("]", pos)+1
        content, _ = group(text, pos)
        captions.append(plain(content))
    return hashlib.sha256(json.dumps(captions, ensure_ascii=False).encode()).hexdigest()


def format_text(text: str) -> tuple[str, list[dict]]:
    text = SETUP.sub("", text)
    text = FONT.sub(r"\\normalsize", text)
    blocks = table_blocks(text)
    records = []
    for b in reversed(blocks):
        weights, aligns, stats = infer_columns(b["body"])
        colspec = "@{}" + "".join(
            ">{\\"+("raggedright" if a == "left" else "raggedleft")+
            "\\arraybackslash}p{"+f"{w:.6f}"+r"\PublicationTableWidth}"
            for w,a in zip(weights, aligns)) + "@{}"
        env = "longtable" if b["env"] == "longtable" else "tabular"
        new = (r"\PublicationTableSetup{"+str(2*(len(weights)-1))+"}\n"+
               "\\begin{"+env+"}{"+colspec+"}"+
               presentation_body(b["body"], aligns, len(weights))+
               "\\end{"+env+"}")
        text = text[:b["start"]] + new + text[b["end"]:]
        records.append({**stats, "environment": env, "weights": weights, "alignments": aligns})
    return text, records[::-1]


def format_directory(latex_dir: Path, report: Path | None = None) -> dict:
    files = sorted((latex_dir / "sections" / "tables").glob("*.tex"))
    files += sorted((latex_dir / "generated_tables").glob("*.tex"))
    info = {"version": "v14", "font": "document normal size (10 pt)",
            "width": "local linewidth, with zero outer padding",
            "allocation": "content-weighted, subject to minimum token widths",
            "files": [], "tables": 0, "cells_unchanged": True}
    for path in files:
        original = path.read_text(encoding="utf-8")
        if not BEGIN.search(original): continue
        new, records = format_text(original)
        before = data_fingerprint(original)
        after = data_fingerprint(new)
        if before != after:
            raise AssertionError(f"Visible cell contents changed: {path}")
        if caption_fingerprint(original) != caption_fingerprint(new):
            raise AssertionError(f"Visible captions changed: {path}")
        if re.findall(r"\\label\{[^}]*\}", original) != re.findall(r"\\label\{[^}]*\}", new):
            raise AssertionError(f"Table labels changed: {path}")
        path.write_text(new, encoding="utf-8")
        info["files"].append({"path": str(path.relative_to(latex_dir)), "cell_sha256": before,
                               "caption_sha256": caption_fingerprint(original),
                               "tables": records})
        info["tables"] += len(records)
    (latex_dir / "publication_tables.tex").write_text(STYLE, encoding="utf-8")
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("latex_dir", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = format_directory(args.latex_dir.resolve(), args.report)
    print(json.dumps({"files": len(result["files"]), "table_blocks": result["tables"],
                      "cells_unchanged": result["cells_unchanged"]}))


if __name__ == "__main__": main()
