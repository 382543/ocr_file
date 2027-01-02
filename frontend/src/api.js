const API_PREFIX = "/api";

async function request(path, options) {
  let response;
  try {
    response = await fetch(`${API_PREFIX}${path}`, options);
  } catch {
    throw new Error("Cannot reach FastAPI. Make sure the backend is running on port 8000.");
  }

  if (!response.ok) {
    let message = `Request failed (${response.status}).`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string" && body.detail) {
        message = body.detail;
      }
    } catch {
      // Keep the HTTP status message when the response is not JSON.
    }
    throw new Error(message);
  }
  return response;
}

export async function uploadDocument(file) {
  const form = new FormData();
  form.append("file", file);
  const response = await request("/documents/digitize", {
    method: "POST",
    body: form,
  });
  return response.json();
}

export async function listDocuments() {
  const response = await request("/documents?limit=100");
  return response.json();
}

export async function getDocument(documentId) {
  const response = await request(`/documents/${encodeURIComponent(documentId)}`);
  return response.json();
}

export async function deleteDocument(documentId, fileHash) {
  await request(`/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
    headers: { "If-Match": `"${fileHash}"` },
  });
}

export async function downloadExcel() {
  const response = await request("/export/excel");
  return response.blob();
}

export async function askAssistant(question, history) {
  const response = await request("/assistant/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
  });
  return response.json();
}

export async function getAssistantStatus() {
  const response = await request("/assistant/status");
  return response.json();
}

export async function listAssistantWorkbooks() {
  const response = await request("/excel-ai/files");
  return response.json();
}

export async function uploadAssistantWorkbook(file) {
  const form = new FormData();
  form.append("file", file);
  const response = await request("/excel-ai/upload", {
    method: "POST",
    body: form,
  });
  return response.json();
}
