"""Parse Markdown pipe tables and HTML tables emitted by VLM OCR engines."""

from __future__ import annotations

import re
from html.parser import HTMLParser

from indicdocai.schemas.document import ReconstructedTable, TableCell

_SEPARATOR_ROW_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{0,}:?\s*\|?\s*$")


def _split_markdown_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _parse_markdown_tables(text: str, page_index: int) -> list[ReconstructedTable]:
    lines = text.splitlines()
    tables: list[ReconstructedTable] = []
    idx = 0
    while idx < len(lines) - 1:
        line = lines[idx]
        next_line = lines[idx + 1]
        if "|" in line and _SEPARATOR_ROW_RE.match(next_line):
            header = _split_markdown_row(line)
            rows: list[list[str]] = [header]
            idx += 2
            while idx < len(lines) and "|" in lines[idx] and lines[idx].strip():
                if not _SEPARATOR_ROW_RE.match(lines[idx]):
                    rows.append(_split_markdown_row(lines[idx]))
                idx += 1

            num_cols = max((len(r) for r in rows), default=0)
            cells: list[TableCell] = []
            for r_idx, row in enumerate(rows):
                for c_idx in range(num_cols):
                    val = row[c_idx] if c_idx < len(row) else ""
                    cells.append(TableCell(row_index=r_idx, col_index=c_idx, text=val))

            tables.append(
                ReconstructedTable(
                    table_id=f"p{page_index}_md_table_{len(tables)}",
                    page_index=page_index,
                    bbox=None,
                    num_rows=len(rows),
                    num_cols=num_cols,
                    cells=cells,
                )
            )
            continue
        idx += 1
    return tables


class _HTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._curr_table: list[list[str]] = []
        self._curr_row: list[str] = []
        self._curr_cell: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        t = tag.lower()
        if t == "table":
            self._in_table = True
            self._curr_table = []
        elif t == "tr" and self._in_table:
            self._in_row = True
            self._curr_row = []
        elif t in {"th", "td"} and self._in_row:
            self._in_cell = True
            self._curr_cell = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._curr_cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in {"th", "td"} and self._in_cell:
            self._curr_row.append("".join(self._curr_cell).strip())
            self._in_cell = False
        elif t == "tr" and self._in_row:
            if self._curr_row:
                self._curr_table.append(self._curr_row)
            self._in_row = False
        elif t == "table" and self._in_table:
            if self._curr_table:
                self.tables.append(self._curr_table)
            self._in_table = False


def _parse_html_tables(text: str, page_index: int, start_idx: int) -> list[ReconstructedTable]:
    if "<table" not in text.lower():
        return []
    parser = _HTMLTableParser()
    parser.feed(text)
    results: list[ReconstructedTable] = []
    for offset, rows in enumerate(parser.tables):
        num_cols = max((len(r) for r in rows), default=0)
        cells: list[TableCell] = []
        for r_idx, row in enumerate(rows):
            for c_idx in range(num_cols):
                val = row[c_idx] if c_idx < len(row) else ""
                cells.append(TableCell(row_index=r_idx, col_index=c_idx, text=val))
        results.append(
            ReconstructedTable(
                table_id=f"p{page_index}_html_table_{start_idx + offset}",
                page_index=page_index,
                bbox=None,
                num_rows=len(rows),
                num_cols=num_cols,
                cells=cells,
            )
        )
    return results


def parse_tables_from_text(text: str, page_index: int = 0) -> list[ReconstructedTable]:
    """Extract Markdown and HTML tables from VLM OCR output text."""
    if not text.strip():
        return []
    md_tables = _parse_markdown_tables(text, page_index=page_index)
    html_tables = _parse_html_tables(text, page_index=page_index, start_idx=len(md_tables))
    return md_tables + html_tables
