// Pure helpers: where the local server is and what to send it. No chrome.* calls here,
// so node's test runner can import this file.

export const DEFAULT_PORT = 8000; // the same default as `groundcheck serve`
export const NO_QUESTION = "(question not given)";
export const MAX_ANSWER_CHARS = 40000; // the server refuses longer answers
export const MAX_QUESTION_CHARS = 4000;
export const CORRECT_MODES = ["", "remove", "rewrite"];
export const VERIFIERS = ["cascade", "numeric", "hhem", "minicheck", "prompted", "finetuned"];

export function normalizePort(value) {
  const text = String(value ?? "").trim();
  if (!/^\d{1,5}$/.test(text)) throw new Error("The port must be a number from 1 to 65535.");
  const port = Number(text);
  if (port < 1 || port > 65535) throw new Error("The port must be a number from 1 to 65535.");
  return port;
}

// Data is only ever sent to the loopback address.
export function baseUrl(port = DEFAULT_PORT) {
  return `http://127.0.0.1:${normalizePort(port)}`;
}

export function clean(text) {
  return String(text ?? "").replace(/\s+/g, " ").trim();
}

export function buildCheckRequest({ documentId, question, answer, correct = "", verifier = "" }) {
  if (!documentId) throw new Error("Choose a document first.");
  const cleanAnswer = String(answer ?? "").trim();
  if (!cleanAnswer) throw new Error("Select the answer text to check first.");
  if (cleanAnswer.length > MAX_ANSWER_CHARS) {
    throw new Error(`The answer is longer than ${MAX_ANSWER_CHARS} characters; select less.`);
  }
  const cleanQuestion = clean(question) || NO_QUESTION;
  if (cleanQuestion.length > MAX_QUESTION_CHARS) {
    throw new Error(`The question is longer than ${MAX_QUESTION_CHARS} characters.`);
  }
  if (!CORRECT_MODES.includes(correct || "")) throw new Error(`Unknown correction mode ${correct}.`);
  const body = { document_id: documentId, question: cleanQuestion, answer: cleanAnswer };
  if (correct) body.correct = correct;
  if (verifier) {
    if (!VERIFIERS.includes(verifier)) throw new Error(`Unknown verifier ${verifier}.`);
    body.verifier = verifier;
  }
  return body;
}

export const SUPPORTED_FILE = /\.(txt|md|markdown|html?|pdf)$/i;

export function checkFile(file, maxBytes = 25 * 1024 * 1024) {
  if (!file) throw new Error("No file chosen.");
  if (!SUPPORTED_FILE.test(file.name)) {
    throw new Error("Use a .txt, .md, .html or .pdf file.");
  }
  if (file.size > maxBytes) throw new Error("The file is larger than 25 MB; use an excerpt.");
  return file;
}
