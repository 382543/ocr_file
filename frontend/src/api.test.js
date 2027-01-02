import assert from "node:assert/strict";
import test from "node:test";

import {
  askAssistant,
  deleteDocument,
  downloadExcel,
  getAssistantStatus,
  getDocument,
  listAssistantWorkbooks,
  listDocuments,
  uploadAssistantWorkbook,
  uploadDocument,
} from "./api.js";
import {
  clearChatHistory,
  latestHistory,
  readChatHistory,
  writeChatHistory,
} from "./chatHistory.js";

const jsonResponse = (payload, status = 200) =>
  new Response(JSON.stringify(payload), {
    status,
    headers: { "content-type": "application/json" },
  });

test("upload sends multipart data and returns the digitization result", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (url, options) => {
    assert.equal(url, "/api/documents/digitize");
    assert.equal(options.method, "POST");
    assert.ok(options.body instanceof FormData);
    assert.equal(options.body.get("file").name, "sample.txt");
    return jsonResponse({ status: "completed", classification: { doc_type: "invoice" } });
  };

  const result = await uploadDocument(new File(["invoice"], "sample.txt"));
  assert.equal(result.status, "completed");
  assert.equal(result.classification.doc_type, "invoice");
});

test("history and details use existing API routes", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const urls = [];
  globalThis.fetch = async (url) => {
    urls.push(url);
    return jsonResponse(
      url.endsWith("/42")
        ? {
            id: 42,
            file_name: "invoice.pdf",
            status: "completed",
            db_table: "invoices",
            db_record_id: "7",
            extracted_json: { invoice_number: "INV-7", total_amount: 125 },
          }
        : [{ id: 42 }],
    );
  };

  assert.deepEqual(await listDocuments(), [{ id: 42 }]);
  assert.deepEqual(await getDocument(42), {
    id: 42,
    file_name: "invoice.pdf",
    status: "completed",
    db_table: "invoices",
    db_record_id: "7",
    extracted_json: { invoice_number: "INV-7", total_amount: 125 },
  });
  assert.deepEqual(urls, ["/api/documents?limit=100", "/api/documents/42"]);
});

test("delete targets only the selected document and handles an empty response", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => { globalThis.fetch = originalFetch; });
  globalThis.fetch = async (url, options) => {
    assert.equal(url, "/api/documents/42");
    assert.equal(options.method, "DELETE");
    assert.equal(options.headers["If-Match"], '"abc123"');
    return new Response(null, { status: 204 });
  };
  await deleteDocument(42, "abc123");
  globalThis.fetch = async () => jsonResponse({ detail: "Document not found." }, 404);
  await assert.rejects(deleteDocument(42, "abc123"), { message: "Document not found." });
});

test("API detail errors are surfaced and Excel export returns a Blob", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  globalThis.fetch = async (url) => {
    if (url === "/api/export/excel") {
      return new Response("workbook", {
        status: 200,
        headers: {
          "content-type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        },
      });
    }
    return jsonResponse({ detail: "Unsupported document extension." }, 400);
  };

  await assert.rejects(
    uploadDocument(new File(["x"], "bad.bin")),
    { message: "Unsupported document extension." },
  );
  const workbook = await downloadExcel();
  assert.ok(workbook instanceof Blob);
  assert.equal(await workbook.text(), "workbook");
});

test("assistant and workbook API helpers use the existing FastAPI routes", async (t) => {
  const originalFetch = globalThis.fetch;
  t.after(() => {
    globalThis.fetch = originalFetch;
  });
  const requests = [];
  globalThis.fetch = async (url, options = {}) => {
    requests.push({ url, options });
    return jsonResponse({ ready: true, answer: "Grounded." });
  };
  const history = [{ role: "user", content: "Earlier question" }];
  await askAssistant("Current question", history);
  await getAssistantStatus();
  await listAssistantWorkbooks();
  await uploadAssistantWorkbook(new File(["csv"], "usage.csv"));

  assert.deepEqual(
    requests.map(({ url }) => url),
    [
      "/api/assistant/chat",
      "/api/assistant/status",
      "/api/excel-ai/files",
      "/api/excel-ai/upload",
    ],
  );
  assert.deepEqual(JSON.parse(requests[0].options.body), {
    question: "Current question",
    history,
  });
  assert.equal(requests[3].options.body.get("file").name, "usage.csv");
});

test("chat history validates data, keeps full local history, and selects latest turns", () => {
  const values = new Map();
  const storage = {
    getItem: (key) => values.get(key) ?? null,
    setItem: (key, value) => values.set(key, value),
    removeItem: (key) => values.delete(key),
  };
  const history = [
    { role: "user", content: "First" },
    { role: "assistant", content: "Second" },
    { role: "user", content: "Third" },
  ];
  writeChatHistory(history, storage);
  assert.deepEqual(readChatHistory(storage), history);
  assert.deepEqual(latestHistory(history, 2), history.slice(-2));
  assert.deepEqual(latestHistory(history, 0), []);
  clearChatHistory(storage);
  assert.deepEqual(readChatHistory(storage), []);
  assert.throws(() => writeChatHistory([{ role: "system", content: "not allowed" }], storage));
});

test("chat history surfaces malformed JSON and storage failures", () => {
  const malformedStorage = {
    getItem: () => "{",
    setItem: () => {},
    removeItem: () => {},
  };
  assert.throws(() => readChatHistory(malformedStorage), /invalid JSON/i);
  assert.throws(
    () => readChatHistory({ getItem: () => { throw new Error("blocked"); } }),
    /read/i,
  );
  assert.throws(
    () => writeChatHistory([], { setItem: () => { throw new Error("blocked"); } }),
    /write/i,
  );
});
