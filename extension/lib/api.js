// The local API client. `fetchImpl` is injectable so tests need no network.
import { baseUrl, checkFile } from "./request.js";

export class ApiError extends Error {
  constructor(status, detail) {
    super(detail || `HTTP ${status}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function readError(response) {
  let detail = "";
  try {
    const body = await response.json();
    detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
  } catch {
    detail = response.statusText;
  }
  return new ApiError(response.status, detail);
}

export function makeClient(port, fetchImpl = globalThis.fetch?.bind(globalThis)) {
  const root = baseUrl(port); // throws on a bad port; always 127.0.0.1
  async function call(path, init) {
    const response = await fetchImpl(root + path, init);
    if (!response.ok) throw await readError(response);
    return response.json();
  }
  return {
    root,
    health: () => call("/health"),
    async uploadDocument(file) {
      checkFile(file);
      const form = new FormData();
      form.append("file", file, file.name);
      return call("/documents", { method: "POST", body: form });
    },
    check: (body, signal) =>
      call("/check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal,
      }),
  };
}
