# ruff: noqa: E501  (inline HTML/CSS templates)
"""HTML-rendered README figures (worked example, carbon before/after, benchmark charts).

Pillow without libraqm cannot shape Devanagari (vowel signs come out in the wrong order), so
these figures are laid out as HTML and screenshotted with a headless Chromium browser
(Chrome or Edge), which shapes Indic scripts correctly. Images are rendered at 2x for
high-DPI screens.

Used by ``scripts/make_readme_assets.py``; set ``INDICDOCAI_CHROME`` to the browser binary if
it is not found automatically.
"""

from __future__ import annotations

import base64
import html
import json
import os
import shutil
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "docs" / "reports"

_BROWSER_CANDIDATES = [
    os.environ.get("INDICDOCAI_CHROME", ""),
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
    "google-chrome",
    "chromium",
    "chromium-browser",
    "microsoft-edge",
]

CSS = """
:root {
  --bg: #f7f8fa; --card: #ffffff; --ink: #161a22; --muted: #5d6676; --line: #e3e6ec;
  --soft: #eef1f5; --accent: #2557d6; --accent-soft: #c9d6f5; --ok: #15803d; --warn: #b45309;
  --err: #be123c; --grey: #b8bfcb;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: var(--bg); }
body {
  font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, "Nirmala UI", "Noto Sans Devanagari",
    sans-serif;
  color: var(--ink); padding: 36px 40px; -webkit-font-smoothing: antialiased;
}
.mono { font-family: "Cascadia Mono", "Consolas", "SFMono-Regular", "DejaVu Sans Mono", monospace; }
.deva { font-family: "Nirmala UI", "Noto Sans Devanagari", "Mangal", sans-serif; }
h1 { font-size: 28px; font-weight: 700; letter-spacing: -0.01em; }
.sub { color: var(--muted); font-size: 15px; margin-top: 6px; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; }
.label { font-size: 12px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
  color: var(--muted); }
"""


def _browser() -> str:
    for cand in _BROWSER_CANDIDATES:
        if not cand:
            continue
        path = cand if Path(cand).exists() else shutil.which(cand)
        if path:
            return str(path)
    raise RuntimeError(
        "No Chrome/Edge/Chromium found; set INDICDOCAI_CHROME to the browser binary."
    )


def render_html(body: str, out_path: Path, width: int, height: int, scale: int = 2) -> None:
    """Screenshot ``body`` (inner HTML) at ``width`` x ``height`` CSS pixels into ``out_path``."""
    doc = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "figure.html"
        page.write_text(doc, encoding="utf-8")
        shot = Path(tmp) / "shot.png"
        subprocess.run(
            [
                _browser(),
                "--headless=new",
                "--disable-gpu",
                "--hide-scrollbars",
                "--no-first-run",
                "--no-default-browser-check",
                f"--user-data-dir={tmp}/profile",
                f"--force-device-scale-factor={scale}",
                f"--window-size={width},{height}",
                f"--screenshot={shot}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
        img = Image.open(shot).convert("RGB")
        img.save(out_path, optimize=True)
    print(f"wrote {out_path.relative_to(ROOT)} ({out_path.stat().st_size // 1024} KB)")


def img_data_uri(image: Image.Image, max_side: int | None = None, fmt: str = "PNG") -> str:
    im = image.convert("RGB")
    if max_side and max(im.size) > max_side:
        im = im.copy()
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, format=fmt, optimize=True)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buf.getvalue()).decode()}"


def esc(v: Any) -> str:
    return html.escape("—" if v is None else str(v))


def load_overall(report: str, engine: str | None = None) -> dict[str, Any]:
    """Overall metrics of one engine from ``docs/reports/<report>/e2e_summary.json``."""
    data = json.loads((REPORTS / report / "e2e_summary.json").read_text(encoding="utf-8"))
    engines = data["summary"]["engines"]
    key = engine or next(iter(engines))
    return engines[key]["overall"]


# ---------------------------------------------------------------------------
# Worked example
# ---------------------------------------------------------------------------


def _fmt_amount(v: Any) -> str:
    try:
        return f"{float(v):,.2f}"
    except (TypeError, ValueError):
        return esc(v)


def worked_example(
    image: Image.Image,
    out: dict[str, Any],
    meta: dict[str, Any],
    rows: list[tuple[str, str, float | None]],
    dataset_id: str,
    out_path: Path,
) -> None:
    em = out["_example_meta"]
    needs = out["needs_review"]
    issues = out["validation_issues"]
    items = out["extracted"].get("line_items", [])

    field_html = []
    for key, val, cf in rows:
        bar = ""
        if cf is not None:
            colour = "var(--ok)" if cf >= 0.85 else ("var(--warn)" if cf >= 0.6 else "var(--err)")
            bar = (
                f"<div class='conf'><div class='track'><div class='fill' style='width:{cf * 100:.0f}%;"
                f"background:{colour}'></div></div><span class='mono'>{cf:.2f}</span></div>"
            )
        field_html.append(
            f"<div class='frow'><div><div class='fkey mono'>{esc(key)}</div>"
            f"<div class='fval'>{esc(val)}</div></div>{bar}</div>"
        )

    if issues:
        issue_html = "".join(
            f"<div class='issue'><span class='sev {esc(i['severity'])}'>{esc(i['severity'])}</span>"
            f"<span class='mono'>{esc(i['code'])}</span><div class='msg'>{esc(i['message'])}</div></div>"
            for i in issues[:6]
        )
    else:
        issue_html = "<div class='clean'>&#10003; No rule violations: GSTIN checksums, CGST = SGST, line and grand-total arithmetic all pass.</div>"

    item_rows = "".join(
        f"<tr><td class='desc'>{esc(it.get('description'))}</td><td>{esc(it.get('hsn_sac'))}</td>"
        f"<td>{esc(it.get('quantity'))}</td><td>{_fmt_amount(it.get('unit_price'))}</td>"
        f"<td>{esc(it.get('tax_rate_pct'))}</td><td>{_fmt_amount(it.get('taxable_amount'))}</td></tr>"
        for it in items[:8]
    )
    tb = out["extracted"].get("tax_breakup", {})
    decision = "Needs human review" if needs else "Auto-approved"

    body = f"""
<style>
.grid {{ display: grid; grid-template-columns: 560px 1fr 1fr; gap: 22px; margin-top: 24px; }}
.page {{ padding: 14px; }}
.page img {{ width: 100%; display: block; border-radius: 6px; border: 1px solid var(--soft); }}
.cap {{ color: var(--muted); font-size: 13px; margin-top: 10px; }}
.panel {{ padding: 20px 22px; }}
.panel h2 {{ font-size: 18px; font-weight: 650; margin-bottom: 12px; display:flex; justify-content:space-between; align-items:baseline; }}
.panel h2 small {{ font-size: 12px; color: var(--muted); font-weight: 500; }}
.frow {{ display: flex; justify-content: space-between; align-items: center; padding: 8px 0; border-top: 1px solid var(--soft); }}
.frow:first-of-type {{ border-top: 0; }}
.fkey {{ font-size: 12px; color: var(--muted); }}
.fval {{ font-size: 17px; margin-top: 2px; }}
.conf {{ display: flex; align-items: center; gap: 8px; font-size: 13px; }}
.track {{ width: 72px; height: 8px; border-radius: 4px; background: var(--soft); overflow: hidden; }}
.fill {{ height: 100%; border-radius: 4px; }}
.decision {{ border-radius: 12px; padding: 18px 20px; color: #fff; background: {"var(--warn)" if needs else "var(--ok)"}; }}
.decision .big {{ font-size: 26px; font-weight: 700; margin-top: 4px; }}
.decision .row {{ display:flex; justify-content:space-between; font-size: 13px; opacity: .92; }}
.sect {{ margin-top: 20px; }}
.sect h3 {{ font-size: 15px; font-weight: 650; margin-bottom: 8px; }}
.clean {{ color: var(--ok); font-size: 14px; line-height: 1.45; }}
.issue {{ font-size: 13px; margin-bottom: 8px; }}
.sev {{ display:inline-block; color:#fff; border-radius:5px; padding:1px 6px; font-size:11px; font-weight:700; text-transform:uppercase; margin-right:6px; background: var(--muted); }}
.sev.error {{ background: var(--err); }} .sev.warning {{ background: var(--warn); }}
.msg {{ color: var(--muted); margin-top: 2px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th {{ text-align: right; color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: .04em; padding: 4px 4px; border-bottom: 1px solid var(--line); }}
td {{ text-align: right; padding: 5px 4px; border-bottom: 1px solid var(--soft); font-variant-numeric: tabular-nums; }}
th:first-child, td.desc {{ text-align: left; }}
td.desc {{ max-width: 150px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.totals {{ display:grid; grid-template-columns: 1fr auto; gap: 4px 12px; font-size: 14px; }}
.totals .k {{ color: var(--muted); }} .totals .v {{ text-align:right; font-variant-numeric: tabular-nums; }}
.totals .gt {{ font-weight: 700; border-top: 1px solid var(--line); padding-top: 4px; }}
.foot {{ color: var(--muted); font-size: 12px; margin-top: 18px; }}
</style>
<h1>Worked example: one invoice through the full pipeline</h1>
<div class="sub">{esc(dataset_id)} · <span class="mono">{esc(meta["id"])}</span> · {esc(meta["doc_type"])}, {esc(meta["copy_condition"])}, {esc(meta["text_style"])}
 · OCR <span class="mono">{esc(em["engine_key"])}</span> on {esc(em["device"])} · {esc(em["wall_time_s"])} s end to end</div>
<div class="grid">
  <div><div class="card page"><img src="{img_data_uri(image, 1400)}"></div>
  <div class="cap">Input: the page exactly as stored in the dataset (unseen test split).</div></div>
  <div class="card panel"><h2>Extracted fields <small>field confidence</small></h2>{"".join(field_html)}</div>
  <div class="card panel">
    <div class="decision"><div class="row"><span>Review decision</span><span class="mono">overall_confidence {out["overall_confidence"]:.2f}</span></div>
      <div class="big">{decision}</div></div>
    <div class="sect"><h3>Validation ({len(issues)} issues)</h3>{issue_html}</div>
    <div class="sect"><h3>Tax breakup</h3><div class="totals">
      <span class="k">Taxable value</span><span class="v">{_fmt_amount(tb.get("subtotal"))}</span>
      <span class="k">CGST</span><span class="v">{_fmt_amount(tb.get("cgst"))}</span>
      <span class="k">SGST</span><span class="v">{_fmt_amount(tb.get("sgst"))}</span>
      <span class="k">Round-off</span><span class="v">{_fmt_amount(tb.get("round_off"))}</span>
      <span class="k gt">Grand total (₹)</span><span class="v gt">{_fmt_amount(tb.get("grand_total"))}</span></div></div>
    <div class="sect"><h3>Line items ({len(items)}), from the reconstructed table</h3>
      <table><tr><th>Description</th><th>HSN</th><th>Qty</th><th>Rate</th><th>GST %</th><th>Taxable</th></tr>{item_rows}</table></div>
    <div class="foot">Every value is read from <span class="mono">docs/assets/worked_example_output.json</span>; nothing is hand-edited.</div>
  </div>
</div>
"""
    render_html(body, out_path, width=1640, height=968)


# ---------------------------------------------------------------------------
# Carbon-copy before / after
# ---------------------------------------------------------------------------


def carbon_before_after(
    before: Image.Image,
    after: Image.Image,
    meta: dict[str, Any],
    steps: list[str],
    stats: dict[str, str],
    out_path: Path,
) -> None:
    body = f"""
<style>
.pair {{ display: grid; grid-template-columns: 1fr; gap: 18px; margin-top: 22px; }}
.fig {{ padding: 14px 16px 16px; }}
.fig .head {{ display:flex; justify-content:space-between; align-items:baseline; margin-bottom: 10px; }}
.fig .head b {{ font-size: 16px; }}
.fig .head span {{ color: var(--muted); font-size: 13px; }}
.fig img {{ width: 100%; display:block; border-radius: 6px; border: 1px solid var(--soft); }}
.stats {{ display:flex; gap: 14px; margin-top: 18px; }}
.stat {{ flex:1; padding: 14px 16px; }}
.stat .v {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
.stat .v .from {{ color: var(--muted); font-weight: 500; font-size: 16px; }}
</style>
<h1>Carbon-copy cleanup before OCR</h1>
<div class="sub">The offset "ghost" impression of every stroke is detected and removed; clean pages are left untouched.
 Same crop of <span class="mono">{esc(meta["id"])}</span> ({esc(meta["doc_type"])}, {esc(meta["copy_condition"])}), same scale.</div>
<div class="pair">
  <div class="card fig"><div class="head"><b>Before: as scanned</b><span>OCR reads doubled characters: <span class="mono">Valuee, 18%%, 25/07/20266</span></span></div>
    <img src="{img_data_uri(before)}"></div>
  <div class="card fig"><div class="head"><b>After: input to OCR</b><span class="mono">{esc(" → ".join(steps))}</span></div>
    <img src="{img_data_uri(after)}"></div>
</div>
<div class="stats">{"".join(f"<div class='card stat'><div class='label'>{esc(k)}</div><div class='v'>{v}</div></div>" for k, v in stats.items())}</div>
"""
    aspect = before.height / before.width
    img_h = int((1400 - 80 - 32) * aspect)
    render_html(body, out_path, width=1400, height=150 + 2 * (img_h + 62) + 18 + 100)


# ---------------------------------------------------------------------------
# Benchmark charts
# ---------------------------------------------------------------------------


def _hbar(value: float, vmax: float, colour: str, label: str, width: int = 330) -> str:
    w = max(2.0, width * value / vmax)
    return (
        f"<div class='hb'><div class='bar' style='width:{w:.1f}px;background:{colour}'></div>"
        f"<span class='mono'>{label}</span></div>"
    )


def benchmark_overview(
    sets: list[dict[str, Any]], engines: list[dict[str, Any]], out_path: Path
) -> None:
    """Left: field F1 before/after per evaluation set. Right: OCR engine head-to-head."""
    set_rows = "".join(
        f"""<div class='srow'><div class='sname'><b>{esc(s["name"])}</b><span>{esc(s["note"])}</span></div>
        <div class='bars'>{_hbar(s["before"], 1.0, "var(--grey)", f"{s['before']:.2f}")}
        {_hbar(s["after"], 1.0, "var(--accent)", f"<b>{s['after']:.2f}</b>  (+{s['after'] - s['before']:.2f})")}</div></div>"""
        for s in sets
    )

    def metric_block(title: str, key: str, fmt: str, better: str, vmax: float) -> str:
        best = (min if better == "lower" else max)(e[key] for e in engines)
        rows = "".join(
            f"<div class='erow'><span class='ename'>{esc(e['name'])}</span>"
            f"{_hbar(e[key], vmax, 'var(--accent)' if e[key] == best else 'var(--grey)', fmt.format(e[key]), 200)}</div>"
            for e in engines
        )
        return f"<div class='mblock'><div class='label'>{esc(title)} <i>({better} is better)</i></div>{rows}</div>"

    body = f"""
<style>
.wrap {{ display:grid; grid-template-columns: 1.25fr 1fr; gap: 22px; margin-top: 22px; }}
.panel {{ padding: 22px 24px; }}
.panel h2 {{ font-size: 18px; font-weight: 650; }}
.panel .ps {{ color: var(--muted); font-size: 13px; margin: 4px 0 16px; }}
.srow {{ display:grid; grid-template-columns: 210px 1fr; gap: 14px; padding: 12px 0; border-top: 1px solid var(--soft); align-items:center; }}
.srow:first-of-type {{ border-top: 0; }}
.sname b {{ display:block; font-size: 15px; }} .sname span {{ color: var(--muted); font-size: 12px; }}
.hb {{ display:flex; align-items:center; gap: 8px; height: 22px; font-size: 13px; }}
.bar {{ height: 14px; border-radius: 4px; }}
.legend {{ display:flex; gap: 18px; font-size: 13px; color: var(--muted); margin-bottom: 6px; }}
.legend i {{ display:inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 6px; vertical-align: -1px; }}
.mblock {{ margin-bottom: 18px; }} .mblock .label i {{ text-transform:none; font-style: normal; letter-spacing:0; font-weight: 500; }}
.erow {{ display:grid; grid-template-columns: 150px 1fr; align-items:center; margin-top: 6px; font-size: 13px; }}
.note {{ color: var(--muted); font-size: 12px; line-height: 1.5; margin-top: 6px; }}
</style>
<h1>Benchmark results</h1>
<div class="sub">Dataset test split; the model weights are off the shelf (no training on this data). Field F1 = mean token F1 over invoice no., date, seller name, seller GSTIN, grand total.</div>
<div class="wrap">
  <div class="card panel"><h2>Field F1, before vs after this work</h2><div class="ps">Same documents and OCR engine; "before" is the original code.</div>
    <div class="legend"><span><i style="background:var(--grey)"></i>before</span><span><i style="background:var(--accent)"></i>after</span></div>
    {set_rows}</div>
  <div class="card panel"><h2>OCR engines, clean held-out set (15 docs)</h2><div class="ps">Same documents, same extraction and validation code.</div>
    {metric_block("Field F1", "f1", "{:.2f}", "higher", 1.0)}
    {metric_block("Character error rate", "cer", "{:.3f}", "lower", max(e["cer"] for e in engines))}
    {metric_block("Seconds per page (P50)", "sec", "{:.0f} s", "lower", max(e["sec"] for e in engines))}
    <div class="note">{"".join(f"<div>{esc(e['name'])}: {esc(e['hw'])}</div>" for e in engines)}</div>
  </div>
</div>
"""
    render_html(body, out_path, width=1500, height=560)
