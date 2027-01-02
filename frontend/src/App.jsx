import { useCallback, useEffect, useRef, useState } from "react";
import { deleteDocument, downloadExcel, getDocument, listDocuments, uploadDocument } from "./api.js";
import AssistantPanel from "./AssistantPanel.jsx";
import "./App.css";

function errorText(error) {
  return error instanceof Error ? error.message : "The request failed.";
}

function DataBlock({ label, value }) {
  if (!value || (Array.isArray(value) && value.length === 0)) {
    return null;
  }

  return (
    <div className="data-section">
      <h3>{label}</h3>
      <pre className="data-view">{JSON.stringify(value, null, 2)}</pre>
    </div>
  );
}

function App() {
  const [documents, setDocuments] = useState([]);
  const [historyError, setHistoryError] = useState("");
  const [requestError, setRequestError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [result, setResult] = useState(null);
  const [selectedDocument, setSelectedDocument] = useState(null);
  const [selectedId, setSelectedId] = useState(null);
  const [deletingId, setDeletingId] = useState(null);
  const historyRequest = useRef(0);
  const detailRequest = useRef(0);

  const refreshDocuments = useCallback((signal) => {
    const request = ++historyRequest.current;
    const current = () => !signal?.aborted && request === historyRequest.current;
    return listDocuments()
      .then((items) => {
        if (!current()) return;
        setDocuments(items);
        setHistoryError("");
      })
      .catch((error) => {
        if (current()) setHistoryError(errorText(error));
      });
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void refreshDocuments(controller.signal);
    return () => controller.abort();
  }, [refreshDocuments]);

  async function handleUpload(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const file = form.elements.document.files[0];
    if (!file) {
      setRequestError("Choose a document to upload.");
      return;
    }

    setUploading(true);
    setRequestError("");
    detailRequest.current++;
    setSelectedDocument(null);
    setSelectedId(null);
    try {
      setResult(await uploadDocument(file));
      form.reset();
      await refreshDocuments();
    } catch (error) {
      setRequestError(errorText(error));
    } finally {
      setUploading(false);
    }
  }

  async function handleSelectDocument(id) {
    const request = ++detailRequest.current;
    setSelectedId(id);
    setResult(null);
    setSelectedDocument(null);
    setRequestError("");
    try {
      const doc = await getDocument(id);
      if (request === detailRequest.current) setSelectedDocument(doc);
    } catch (error) {
      if (request === detailRequest.current) setRequestError(errorText(error));
    }
  }

  async function handleDelete(doc) {
    const confirmed = window.confirm(
      `Delete "${doc.file_name}" (#${doc.id})?\n\n` +
      "This permanently removes the history entry, linked SQL records and generated exports " +
      "for this document. Your original file stays on your computer.",
    );
    if (!confirmed) return;

    setDeletingId(doc.id);
    setHistoryError("");
    historyRequest.current++;
    try {
      await deleteDocument(doc.id, doc.file_hash);
      setDocuments((items) => items.filter((item) => item.id !== doc.id));
      if (selectedId === doc.id) {
        detailRequest.current++;
        setSelectedId(null);
        setSelectedDocument(null);
      }
      setResult((latest) => latest?.document_id === doc.id ? null : latest);
      await refreshDocuments();
    } catch (error) {
      setHistoryError(errorText(error));
    } finally {
      setDeletingId(null);
    }
  }

  async function handleExport() {
    setExporting(true);
    setRequestError("");
    try {
      const blob = await downloadExcel();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "digitized_documents.xlsx";
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (error) {
      setRequestError(errorText(error));
    } finally {
      setExporting(false);
    }
  }

  return (
    <main className="app-shell">
      <header className="page-header">
        <div>
          <p className="eyebrow">Document workspace</p>
          <h1>Document Digitization</h1>
          <p className="subtitle">
            Upload a file, inspect stored extraction results, and export records.
          </p>
        </div>
        <button type="button" onClick={handleExport} disabled={exporting || deletingId !== null}>
          {exporting ? "Preparing export..." : "Download Excel"}
        </button>
      </header>

      {requestError && (
        <p className="notice error" role="alert">
          {requestError}
        </p>
      )}

      <section className="panel" aria-labelledby="upload-heading">
        <h2 id="upload-heading">Upload document</h2>
        <form className="upload-form" onSubmit={handleUpload}>
          <label htmlFor="document">Choose a supported file</label>
          <input
            id="document"
            name="document"
            type="file"
            accept=".png,.jpg,.jpeg,.webp,.bmp,.tif,.tiff,.pdf,.doc,.docx,.ppt,.pptx,.xls,.xlsx,.xlsm,.odt,.ods,.rtf,.txt,.md,.csv,.tsv,.json,.log,.html,.htm,.xml,.epub,.mobi"
            required
          />
          <button type="submit" disabled={uploading || deletingId !== null}>
            {uploading ? "Processing..." : "Upload and process"}
          </button>
        </form>
      </section>

      {result && (
        <section className="panel" aria-labelledby="result-heading">
          <h2 id="result-heading">Latest upload</h2>
          <p>
            <strong>{result.file_name}</strong> -{" "}
            {result.classification?.doc_type || "unknown"} / {result.status}
          </p>
          <p>
            Classification confidence:{" "}
            {result.classification?.confidence ?? "Not available"}
          </p>
          {result.error_message && (
            <p className="notice error">{result.error_message}</p>
          )}
          <DataBlock label="Extracted fields" value={result.extraction?.data} />
          <DataBlock label="Validation issues" value={result.validation?.issues} />
          <DataBlock label="Processing audit" value={result.audit_trail} />
        </section>
      )}

      {selectedDocument && (
        <section className="panel" aria-labelledby="detail-heading">
          <h2 id="detail-heading">Stored document #{selectedDocument.id}</h2>
          <p>
            {selectedDocument.file_name} - {selectedDocument.doc_type} /{" "}
            {selectedDocument.status}
          </p>
          {selectedDocument.db_table && (
            <p>
              <strong>SQL record:</strong> {selectedDocument.db_table} #
              {selectedDocument.db_record_id}
            </p>
          )}
          <p>
            Classification confidence:{" "}
            {selectedDocument.classification_confidence ?? "Not available"}
          </p>
          {selectedDocument.error_message && (
            <p className="notice error">{selectedDocument.error_message}</p>
          )}
          <DataBlock
            label="Extracted fields"
            value={selectedDocument.extracted_json}
          />
          <DataBlock
            label="Validation issues"
            value={selectedDocument.validation_issues}
          />
          <DataBlock label="Processing audit" value={selectedDocument.audit_trail} />
        </section>
      )}

      <AssistantPanel />

      <section className="panel" aria-labelledby="history-heading">
        <div className="section-heading">
          <h2 id="history-heading">Recent documents</h2>
          <button
            type="button"
            className="secondary"
            disabled={deletingId !== null}
            onClick={() => void refreshDocuments()}
          >
            Refresh
          </button>
        </div>
        {historyError && (
          <p className="notice error" role="alert">
            {historyError}
          </p>
        )}
        {documents.length === 0 ? (
          <p className="empty-state">No documents stored yet.</p>
        ) : (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>File</th>
                  <th>Type</th>
                  <th>Status</th>
                  <th>SQL record</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((doc) => (
                  <tr key={doc.id}>
                    <td>
                      <button
                        type="button"
                        className="text-button"
                        disabled={deletingId !== null}
                        aria-pressed={selectedId === doc.id}
                        onClick={() => void handleSelectDocument(doc.id)}
                      >
                        {doc.file_name}
                      </button>
                    </td>
                    <td>{doc.doc_type}</td>
                    <td>{doc.status}</td>
                    <td>
                      {doc.db_table ? (
                        <button
                          type="button"
                          className="text-button"
                          disabled={deletingId !== null}
                          aria-pressed={selectedId === doc.id}
                          onClick={() => void handleSelectDocument(doc.id)}
                        >
                          {doc.db_table} #{doc.db_record_id}
                        </button>
                      ) : (
                        <span>
                          {doc.status === "needs_review"
                            ? "Not written - needs review"
                            : "No domain record"}
                        </span>
                      )}
                    </td>
                    <td>
                      <div className="row-actions">
                        <button
                          type="button"
                          className="text-button"
                          disabled={deletingId !== null}
                          aria-pressed={selectedId === doc.id}
                          onClick={() => void handleSelectDocument(doc.id)}
                        >
                          View
                        </button>
                        <button
                          type="button"
                          className="delete-button"
                          aria-label={`Delete ${doc.file_name} (document ${doc.id})`}
                          disabled={uploading || exporting || deletingId !== null}
                          onClick={() => void handleDelete(doc)}
                        >
                          {deletingId === doc.id ? "Deleting..." : "Delete"}
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </main>
  );
}

export default App;
