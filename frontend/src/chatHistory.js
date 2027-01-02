const STORAGE_KEY = "ocr-assistant-chat-v1";

function resolveStorage(storage) {
  if (storage) return storage;
  if (typeof globalThis.localStorage === "undefined") {
    throw new Error("Chat history storage is unavailable in this browser.");
  }
  return globalThis.localStorage;
}

function validateHistory(history) {
  if (
    !Array.isArray(history) ||
    !history.every(
      (message) =>
        message &&
        (message.role === "user" || message.role === "assistant") &&
        typeof message.content === "string" &&
        message.content.length > 0,
    )
  ) {
    throw new Error("Chat history must contain only user and assistant messages.");
  }
  return history;
}

export function readChatHistory(storage) {
  let serialized;
  try {
    serialized = resolveStorage(storage).getItem(STORAGE_KEY);
  } catch (error) {
    throw new Error("Could not read chat history from browser storage.", { cause: error });
  }
  if (serialized === null) return [];
  let history;
  try {
    history = JSON.parse(serialized);
  } catch (error) {
    throw new Error("Chat history contains invalid JSON.", { cause: error });
  }
  return validateHistory(history);
}

export function writeChatHistory(history, storage) {
  const validated = validateHistory(history);
  try {
    resolveStorage(storage).setItem(STORAGE_KEY, JSON.stringify(validated));
  } catch (error) {
    throw new Error("Could not write chat history to browser storage.", { cause: error });
  }
}

export function clearChatHistory(storage) {
  try {
    resolveStorage(storage).removeItem(STORAGE_KEY);
  } catch (error) {
    throw new Error("Could not clear chat history from browser storage.", { cause: error });
  }
}

export function latestHistory(history, limit = 12) {
  validateHistory(history);
  if (!Number.isInteger(limit) || limit < 0) {
    throw new Error("Chat history limit must be a non-negative integer.");
  }
  return limit === 0 ? [] : history.slice(-limit);
}
