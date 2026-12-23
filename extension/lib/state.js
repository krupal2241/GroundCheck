// Settings and the active document, kept in chrome.storage.local. `area` is injectable
// (anything with async get/set/remove), so tests use a plain in-memory object.
import { DEFAULT_PORT, normalizePort } from "./request.js";

export const DEFAULT_SETTINGS = { port: DEFAULT_PORT, correct: "remove", verifier: "cascade" };

export async function loadSettings(area) {
  const stored = (await area.get("settings")).settings ?? {};
  const merged = { ...DEFAULT_SETTINGS, ...stored };
  try {
    merged.port = normalizePort(merged.port);
  } catch {
    merged.port = DEFAULT_PORT;
  }
  return merged;
}

export async function saveSettings(area, settings) {
  const clean = { ...DEFAULT_SETTINGS, ...settings, port: normalizePort(settings.port) };
  await area.set({ settings: clean });
  return clean;
}

// Only what the server returned is remembered (id, name, size); never the file's content.
export function documentRecord(info) {
  return {
    id: info.id,
    name: info.name,
    chunks: info.chunks,
    characters: info.characters,
    uploadedAt: new Date().toISOString(),
  };
}

export async function loadActiveDocument(area) {
  return (await area.get("activeDocument")).activeDocument ?? null;
}

export async function saveActiveDocument(area, info) {
  const record = documentRecord(info);
  await area.set({ activeDocument: record });
  return record;
}

export async function clearActiveDocument(area) {
  await area.remove("activeDocument");
}
