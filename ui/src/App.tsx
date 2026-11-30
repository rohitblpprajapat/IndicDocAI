import { useEffect, useState } from "react";
import type {
  BatchItemResult,
  DocumentDetailResponse,
  DocumentSummary,
  ExtractedDocument,
} from "./types";

const ENGINES = ["mock", "ppocr_devanagari", "ppocr_en", "paddleocr_vl", "glm_ocr"];

export function App() {
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<DocumentDetailResponse | null>(null);
  const [engineKey, setEngineKey] = useState<string>("mock");
  const [asyncMode, setAsyncMode] = useState<boolean>(false);
  const [uploading, setUploading] = useState<boolean>(false);
  const [pageIdx, setPageIdx] = useState<number>(0);
  const [showLayout, setShowLayout] = useState<boolean>(true);
  const [showWords, setShowWords] = useState<boolean>(true);
  const [inspectorTab, setInspectorTab] = useState<"fields" | "ocr">("fields");
  const [draft, setDraft] = useState<ExtractedDocument | null>(null);
  const [reviewNotes, setReviewNotes] = useState<string>("");

  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  async function errorText(res: Response): Promise<string> {
    try {
      const body = await res.json();
      return typeof body.detail === "string" ? body.detail : `HTTP ${res.status}`;
    } catch {
      return `HTTP ${res.status}`;
    }
  }

  async function refreshList() {
    try {
      const res = await fetch("/api/v1/documents");
      if (!res.ok) {
        setErrorMsg(`Could not load documents: ${await errorText(res)}`);
        return;
      }
      const items: DocumentSummary[] = await res.json();
      setDocs(items);
      if (!selectedId && items.length > 0) {
        setSelectedId(items[0].document_id);
      }
    } catch (err) {
      setErrorMsg(`Could not load documents: ${String(err)}`);
    }
  }

  async function loadDetail(docId: string) {
    try {
      const res = await fetch(`/api/v1/documents/${docId}`);
      if (!res.ok) {
        setErrorMsg(`Could not load document: ${await errorText(res)}`);
        return;
      }
      const payload: DocumentDetailResponse = await res.json();
      setDetail(payload);
      setDraft(payload.result?.extracted ?? null);
      setReviewNotes(payload.review_notes ?? "");
    } catch (err) {
      setErrorMsg(`Could not load document: ${String(err)}`);
    }
  }

  useEffect(() => {
    void refreshList();
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    setPageIdx(0);
    void loadDetail(selectedId);
  }, [selectedId]);

  const isPending = (s?: string) => s === "queued" || s === "processing";
  const anyPending = docs.some((d) => isPending(d.status)) || isPending(detail?.status);

  useEffect(() => {
    if (!anyPending) return;
    const timer = window.setInterval(() => {
      if (selectedId) void loadDetail(selectedId);
      void refreshList();
    }, 3000);
    return () => window.clearInterval(timer);
  }, [anyPending, selectedId]);

  async function handleUpload(files: FileList | null) {
    if (!files || files.length === 0) return;
    setUploading(true);
    try {
      const form = new FormData();
      if (files.length === 1) {
        form.append("file", files[0]);
        form.append("engine_key", engineKey);
        form.append("async_mode", String(asyncMode));
        const res = await fetch("/api/v1/documents", { method: "POST", body: form });
        if (res.ok) {
          const created: DocumentDetailResponse = await res.json();
          setSelectedId(created.document_id);
          setDetail(created);
          setDraft(created.result?.extracted ?? null);
        } else {
          setErrorMsg(`Upload failed: ${await errorText(res)}`);
        }
        await refreshList();
      } else {
        Array.from(files).forEach((f) => form.append("files", f));
        form.append("engine_key", engineKey);
        form.append("async_mode", String(asyncMode));
        const res = await fetch("/api/v1/documents/batch", { method: "POST", body: form });
        if (res.ok) {
          const items: BatchItemResult[] = await res.json();
          const first = items.find((i) => i.ok && i.document)?.document;
          if (first) {
            setSelectedId(first.document_id);
            setDetail(first);
            setDraft(first.result?.extracted ?? null);
          }
          const failed = items.filter((i) => !i.ok);
          if (failed.length > 0) {
            setErrorMsg(failed.map((i) => `${i.filename}: ${i.error}`).join("; "));
          }
        } else {
          setErrorMsg(`Batch upload failed: ${await errorText(res)}`);
        }
        await refreshList();
      }
    } catch (err) {
      setErrorMsg(`Upload failed: ${String(err)}`);
    } finally {
      setUploading(false);
    }
  }

  async function submitReview(decision: "approved" | "rejected") {
    if (!selectedId || !draft) return;
    const res = await fetch(`/api/v1/documents/${selectedId}/review`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        decision,
        extracted: draft,
        review_notes: reviewNotes,
        reviewer: "finance-reviewer",
      }),
    });
    if (res.ok) {
      const updated: DocumentDetailResponse = await res.json();
      setDetail(updated);
      await refreshList();
    } else {
      setErrorMsg(`Review failed: ${await errorText(res)}`);
    }
  }

  const result = detail?.result;
  const numPages = result?.num_pages ?? 1;
  const safePageIdx = Math.min(pageIdx, Math.max(0, numPages - 1));
  const pageMetrics = result?.quality_metrics?.[safePageIdx];
  const pageOcr = result?.ocr_pages?.[safePageIdx];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <h1>IndicDocAI</h1>
        <div className="card">
          <label className="field">
            OCR / VLM Engine
            <select value={engineKey} onChange={(e) => setEngineKey(e.target.value)}>
              {ENGINES.map((eng) => (
                <option key={eng} value={eng}>
                  {eng}
                </option>
              ))}
            </select>
          </label>
          <label style={{ display: "flex", gap: 8, alignItems: "center", fontSize: "0.8rem", marginBottom: 8 }}>
            <input
              type="checkbox"
              checked={asyncMode}
              onChange={(e) => setAsyncMode(e.target.checked)}
            />
            Async Celery Queue
          </label>
          <label className="field">
            Upload Document(s) (PDF / Image)
            <input
              type="file"
              multiple
              accept=".pdf,.png,.jpg,.jpeg,.webp,.tiff"
              disabled={uploading}
              onChange={(e) => void handleUpload(e.target.files)}
            />
          </label>
        </div>

        {errorMsg && (
          <div className="card" style={{ color: "var(--warn)", fontSize: "0.8rem" }}>
            {errorMsg}{" "}
            <button type="button" onClick={() => setErrorMsg(null)}>
              Dismiss
            </button>
          </div>
        )}

        <h2>Document Queue ({docs.length})</h2>
        {docs.map((doc) => (
          <button
            key={doc.document_id}
            className={`doc-item ${doc.document_id === selectedId ? "active" : ""}`}
            onClick={() => setSelectedId(doc.document_id)}
          >
            <div style={{ fontWeight: 600, fontSize: "0.85rem" }}>{doc.source_filename}</div>
            <div style={{ fontSize: "0.75rem", color: "var(--muted)", marginTop: 4 }}>
              {doc.invoice_number ?? "No Inv #"} · {(doc.overall_confidence * 100).toFixed(0)}%
            </div>
            <div style={{ marginTop: 6 }}>
              <span className={`badge ${doc.needs_review ? "warn" : "ok"}`}>
                {doc.status}
              </span>
            </div>
            {doc.status === "failed" && doc.error_message && (
              <div style={{ fontSize: "0.72rem", color: "var(--warn)", marginTop: 4 }}>
                {doc.error_message}
              </div>
            )}
          </button>
        ))}
      </aside>

      <main className="viewer">
        <div className="viewer-toolbar">
          <strong>Page Inspector</strong>
          {numPages > 1 && (
            <span>
              <button
                type="button"
                disabled={safePageIdx <= 0}
                onClick={() => setPageIdx((p) => Math.max(0, p - 1))}
              >
                Prev
              </button>{" "}
              <span style={{ fontSize: "0.8rem" }}>
                {safePageIdx + 1} / {numPages}
              </span>{" "}
              <button
                type="button"
                disabled={safePageIdx >= numPages - 1}
                onClick={() => setPageIdx((p) => Math.min(numPages - 1, p + 1))}
              >
                Next
              </button>
            </span>
          )}
          <label>
            <input
              type="checkbox"
              checked={showLayout}
              onChange={(e) => setShowLayout(e.target.checked)}
            />{" "}
            Layout Regions
          </label>
          <label>
            <input
              type="checkbox"
              checked={showWords}
              onChange={(e) => setShowWords(e.target.checked)}
            />{" "}
            OCR Words
          </label>
          {pageMetrics && (
            <span style={{ marginLeft: "auto", fontSize: "0.8rem", color: "var(--muted)" }}>
              Blur: {pageMetrics.blur_score} · Skew: {pageMetrics.skew_angle_deg}° ·{" "}
              {pageMetrics.preprocessing_applied.join(", ") || "raw"}
            </span>
          )}
        </div>

        {selectedId && pageMetrics ? (
          <div className="canvas-wrap">
            <img
              src={`/api/v1/documents/${selectedId}/page/${safePageIdx}`}
              alt={`Document page ${safePageIdx + 1}`}
            />
            <svg
              className="canvas-overlay"
              viewBox={`0 0 ${pageMetrics.width_px} ${pageMetrics.height_px}`}
              preserveAspectRatio="none"
            >
              {showLayout &&
                result?.layout_regions
                  .filter((reg) => reg.region_id.startsWith(`p${safePageIdx}_`))
                  .map((reg) => (
                    <rect
                      key={reg.region_id}
                      x={reg.bbox.x1}
                      y={reg.bbox.y1}
                      width={reg.bbox.x2 - reg.bbox.x1}
                      height={reg.bbox.y2 - reg.bbox.y1}
                      fill="none"
                      stroke={reg.label === "table" ? "#10b981" : "#3b82f6"}
                      strokeWidth={3}
                    />
                  ))}
              {showWords &&
                pageOcr?.words.map((word, idx) => (
                  <rect
                    key={`${idx}-${word.text}`}
                    x={word.bbox.x1}
                    y={word.bbox.y1}
                    width={word.bbox.x2 - word.bbox.x1}
                    height={word.bbox.y2 - word.bbox.y1}
                    fill="none"
                    stroke={word.confidence < 0.85 ? "#ef4444" : "#f59e0b"}
                    strokeWidth={1.5}
                    strokeOpacity={0.75}
                  />
                ))}
            </svg>
          </div>
        ) : (
          <div className="card">
            {detail?.status === "queued" || detail?.status === "processing"
              ? `Processing document (${detail.status})...`
              : detail?.status === "failed"
              ? `Processing failed: ${detail.error_message ?? "unknown error"}`
              : "Upload or select a document to inspect bounding boxes."}
          </div>
        )}
      </main>

      <aside className="inspector">
        <div className="tab-row">
          <button
            type="button"
            className={`tab-btn ${inspectorTab === "fields" ? "active" : ""}`}
            onClick={() => setInspectorTab("fields")}
          >
            Fields & Validation
          </button>
          <button
            type="button"
            className={`tab-btn ${inspectorTab === "ocr" ? "active" : ""}`}
            onClick={() => setInspectorTab("ocr")}
          >
            Raw OCR Text
          </button>
        </div>

        {inspectorTab === "ocr" ? (
          <div className="card">
            <div className="raw-ocr">{pageOcr?.full_text || "No OCR output for this page."}</div>
          </div>
        ) : (
          <>
            <h2>Validation & Review Flags</h2>
            {result && (
              <div className="card">
                <div>
                  Confidence: <strong>{(result.overall_confidence * 100).toFixed(1)}%</strong> ·{" "}
                  <span className={`badge ${result.needs_review ? "warn" : "ok"}`}>
                    {result.needs_review ? "Needs Review" : "Auto-Approved"}
                  </span>
                </div>
                {result.review_flags.map((flag, idx) => (
                  <div key={idx} style={{ fontSize: "0.78rem", marginTop: 6, color: "var(--warn)" }}>
                    [{flag.severity.toUpperCase()}] {flag.reason}
                  </div>
                ))}
              </div>
            )}

            <h2>Extracted Fields</h2>
            {draft && (
              <div className="card">
                <label className="field">
                  Invoice Number
                  <input
                    value={draft.invoice_number ?? ""}
                    onChange={(e) => setDraft({ ...draft, invoice_number: e.target.value })}
                  />
                </label>
                <label className="field">
                  Invoice Date (YYYY-MM-DD)
                  <input
                    value={draft.invoice_date ?? ""}
                    onChange={(e) => setDraft({ ...draft, invoice_date: e.target.value || null })}
                  />
                </label>
                <label className="field">
                  Supplier Name
                  <input
                    value={draft.supplier.name ?? ""}
                    onChange={(e) =>
                      setDraft({ ...draft, supplier: { ...draft.supplier, name: e.target.value } })
                    }
                  />
                </label>
                <label className="field">
                  Supplier GSTIN
                  <input
                    value={draft.supplier.gstin ?? ""}
                    onChange={(e) =>
                      setDraft({
                        ...draft,
                        supplier: { ...draft.supplier, gstin: e.target.value || null },
                      })
                    }
                  />
                </label>
                <label className="field">
                  Grand Total (INR)
                  <input
                    value={draft.tax_breakup.grand_total ?? ""}
                    onChange={(e) =>
                      setDraft({
                        ...draft,
                        tax_breakup: { ...draft.tax_breakup, grand_total: e.target.value || null },
                      })
                    }
                  />
                </label>
                <label className="field">
                  Review Notes
                  <textarea
                    rows={2}
                    value={reviewNotes}
                    onChange={(e) => setReviewNotes(e.target.value)}
                  />
                </label>

                <div className="btn-row">
                  <button className="primary" onClick={() => void submitReview("approved")}>
                    Approve
                  </button>
                  <button className="danger" onClick={() => void submitReview("rejected")}>
                    Reject
                  </button>
                </div>
              </div>
            )}

            {draft && draft.line_items.length > 0 && (
              <>
                <h2>Line Items ({draft.line_items.length})</h2>
                <div className="card">
                  <table className="items">
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>Description</th>
                        <th>Qty</th>
                        <th>Total</th>
                      </tr>
                    </thead>
                    <tbody>
                      {draft.line_items.map((item) => (
                        <tr key={item.line_number}>
                          <td>{item.line_number}</td>
                          <td>{item.description}</td>
                          <td>{item.quantity ?? "-"}</td>
                          <td>{item.line_total ?? item.taxable_amount ?? "-"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </>
        )}
      </aside>
    </div>
  );
}
