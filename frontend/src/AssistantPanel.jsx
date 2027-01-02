import { useCallback, useEffect, useRef, useState } from "react";
import {
  askAssistant,
  getAssistantStatus,
  listAssistantWorkbooks,
  uploadAssistantWorkbook,
} from "./api.js";
import {
  clearChatHistory,
  latestHistory,
  readChatHistory,
  writeChatHistory,
} from "./chatHistory.js";
import "./AssistantPanel.css";

function errorText(error) {
  return error instanceof Error ? error.message : "The assistant request failed.";
}

function AssistantPanel() {
  const [initialHistory] = useState(() => {
    try {
      return { messages: readChatHistory(), error: "" };
    } catch (error) {
      return { messages: [], error: errorText(error) };
    }
  });
  const [messages, setMessages] = useState(initialHistory.messages);
  const [historyError, setHistoryError] = useState(initialHistory.error);
  const [requestError, setRequestError] = useState("");
  const [status, setStatus] = useState(null);
  const [workbooks, setWorkbooks] = useState([]);
  const [workbookError, setWorkbookError] = useState("");
  const [sending, setSending] = useState(false);
  const [uploading, setUploading] = useState(false);
  const messagesEnd = useRef(null);
  const messagesRef = useRef(initialHistory.messages);

  function updateMessages(update) {
    const next = typeof update === "function" ? update(messagesRef.current) : update;
    messagesRef.current = next;
    setMessages(next);
    try {
      writeChatHistory(next);
      setHistoryError("");
    } catch (error) {
      setHistoryError(errorText(error));
    }
  }

  const refreshWorkbooks = useCallback(async () => {
    try {
      setWorkbooks(await listAssistantWorkbooks());
      setWorkbookError("");
    } catch (error) {
      setWorkbookError(errorText(error));
    }
  }, []);

  useEffect(() => {
    void getAssistantStatus().then(setStatus).catch((error) => {
      setStatus({ ready: false, message: errorText(error) });
    });
    void listAssistantWorkbooks().then(setWorkbooks).catch((error) => {
      setWorkbookError(errorText(error));
    });
  }, []);

  useEffect(() => {
    messagesEnd.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages]);

  async function handleSubmit(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const question = form.elements.question.value.trim();
    if (!question) return;
    const previousMessages = messagesRef.current;
    const userMessage = { role: "user", content: question };
    updateMessages([...previousMessages, userMessage]);
    setSending(true);
    setRequestError("");
    form.elements.question.value = "";
    try {
      const response = await askAssistant(question, latestHistory(previousMessages, 12));
      updateMessages((current) => [
        ...current,
        {
          role: "assistant",
          content: response.answer,
          recommendations: response.recommendations || [],
          metrics: response.metrics || {},
          sources: response.sources || [],
        },
      ]);
    } catch (error) {
      setRequestError(errorText(error));
      updateMessages((current) => current.slice(0, -1));
    } finally {
      setSending(false);
    }
  }

  async function handleWorkbookUpload(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const file = form.elements.workbook.files[0];
    if (!file) return;
    setUploading(true);
    setWorkbookError("");
    try {
      await uploadAssistantWorkbook(file);
      form.reset();
      await refreshWorkbooks();
    } catch (error) {
      setWorkbookError(errorText(error));
    } finally {
      setUploading(false);
    }
  }

  function handleClearHistory() {
    try {
      clearChatHistory();
      messagesRef.current = [];
      setMessages([]);
      setHistoryError("");
      setRequestError("");
    } catch (error) {
      setHistoryError(errorText(error));
    }
  }

  return (
    <section className="panel assistant-panel" aria-labelledby="assistant-heading">
      <div className="section-heading assistant-heading">
        <div>
          <p className="eyebrow">Local AI assistant</p>
          <h2 id="assistant-heading">Ask about your stored data</h2>
        </div>
        <button
          type="button"
          className="secondary"
          disabled={sending}
          onClick={handleClearHistory}
        >
          Clear chat
        </button>
      </div>

      <p className={`assistant-status ${status?.ready ? "ready" : "not-ready"}`} role="status">
        {status?.ready
          ? "LM Studio is ready. Answers use your stored documents, database records, and workbooks."
          : status?.message || "Checking local LM Studio availability..."}
      </p>

      <form className="workbook-form" onSubmit={handleWorkbookUpload}>
        <label htmlFor="assistant-workbook">Add a workbook for questions and comparisons</label>
        <input
          id="assistant-workbook"
          name="workbook"
          type="file"
          accept=".xlsx,.xlsm,.csv"
          disabled={uploading}
        />
        <button type="submit" disabled={uploading}>
          {uploading ? "Uploading..." : "Upload workbook"}
        </button>
      </form>
      {workbookError && <p className="notice error" role="alert">{workbookError}</p>}
      <div className="workbook-list" aria-label="Stored workbooks">
        {workbooks.length === 0 ? (
          <span className="empty-state">No stored workbooks.</span>
        ) : (
          workbooks.map((workbook) => (
            <span className="workbook-chip" key={workbook.file_id}>
              {workbook.file_name}
            </span>
          ))
        )}
      </div>

      <div className="assistant-transcript" aria-label="Conversation">
        {messages.length === 0 ? (
          <p className="empty-state">
            Ask about a resume, electricity usage, invoices, or another stored document.
          </p>
        ) : (
          messages.map((message, index) => (
            <article
              className={`chat-message ${message.role}`}
              key={`${message.role}-${index}`}
            >
              <p className="chat-role">{message.role === "user" ? "You" : "Assistant"}</p>
              <p className="chat-content">{message.content}</p>
              {message.recommendations?.length > 0 && (
                <div className="chat-recommendations">
                  <h3>Recommendations</h3>
                  <ul>
                    {message.recommendations.map((recommendation, itemIndex) => (
                      <li key={`${itemIndex}-${recommendation}`}>{recommendation}</li>
                    ))}
                  </ul>
                </div>
              )}
              {message.metrics && Object.keys(message.metrics).length > 0 && (
                <div className="chat-metrics">
                  <h3>Calculated metrics</h3>
                  <pre>{JSON.stringify(message.metrics, null, 2)}</pre>
                </div>
              )}
              {message.sources?.length > 0 && (
                <div className="citation-list" aria-label="Sources">
                  <h3>Sources</h3>
                  {message.sources.map((source) => (
                    <div className="citation-card" key={source.id}>
                      <strong>{source.id} · {source.label}</strong>
                      <span>{source.locator}</span>
                      {source.status && (
                        <span className={source.status === "needs_review" ? "review-status" : ""}>
                          Status: {source.status}
                        </span>
                      )}
                      <p>{source.excerpt}</p>
                    </div>
                  ))}
                </div>
              )}
            </article>
          ))
        )}
        {sending && <p className="assistant-pending" role="status">Searching stored data...</p>}
        <div ref={messagesEnd} />
      </div>

      {requestError && <p className="notice error" role="alert">{requestError}</p>}
      {historyError && <p className="notice error" role="alert">{historyError}</p>}
      <form className="assistant-composer" onSubmit={handleSubmit}>
        <label htmlFor="assistant-question">Your question</label>
        <textarea
          id="assistant-question"
          name="question"
          rows="3"
          maxLength="4000"
          placeholder="Compare my electricity usage across months..."
          required
          disabled={sending}
        />
        <button type="submit" disabled={sending}>
          {sending ? "Thinking..." : "Ask assistant"}
        </button>
      </form>
      <p className="assistant-privacy">
        Conversation history stays in this browser. Only the latest 12 messages are sent with a question.
      </p>
    </section>
  );
}

export default AssistantPanel;
