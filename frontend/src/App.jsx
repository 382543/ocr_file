import { useCallback, useEffect, useState } from "react";
import { downloadExcel, getDocument, listDocuments, uploadDocument } from "./api.js";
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

  const refreshDocuments = useCallback(async () => {
    try {
      setDocuments(await listDocuments());
      setHistoryError("");
    } catch (error) {
      setHistoryError(errorText(error));
    }
  }, []);

  useEffect(() => {
    let active = true;
    void listDocuments()
      .then((items) => {
        if (active) {
          setDocuments(items);
          setHistoryError("");
        }
      })
      .catch((error) => {
        if (active) {
          setHistoryError(errorText(error));
        }
      });

    return () => {
      active = false;
    };
  }, []);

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
    setSelectedId(id);
    setResult(null);
    setSelectedDocument(null);
    setRequestError("");
    try {
      setSelectedDocument(await getDocument(id));
    } catch (error) {
      setRequestError(errorText(error));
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
        <button type="button" onClick={handleExport} disabled={exporting}>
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
          <button type="submit" disabled={uploading}>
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

      <section className="panel" aria-labelledby="history-heading">
        <div className="section-heading">
          <h2 id="history-heading">Recent documents</h2>
          <button
            type="button"
            className="secondary"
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
                  <th>Details</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((doc) => (
                  <tr key={doc.id}>
                    <td>
                      <button
                        type="button"
                        className="text-button"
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
                      <button
                        type="button"
                        className="text-button"
                        aria-pressed={selectedId === doc.id}
                        onClick={() => void handleSelectDocument(doc.id)}
                      >
                        View
                      </button>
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
