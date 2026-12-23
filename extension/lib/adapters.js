// Adapters read "the chatbot's answer" (and maybe the question) from a page.
//
// Only the generic adapter exists: it returns whatever text the user has selected, on any
// page. Site-specific adapters (for one chatbot's page layout) can be added later by
// pushing another object with the same three members onto ADAPTERS, before the generic
// one: { name, matches(url) -> boolean, read() -> { answer, question? } }. `read` runs
// inside the page (chrome.scripting.executeScript), so it must not use anything from
// this module. Nothing here scrapes any site.

// Runs in the page. Self-contained on purpose.
export function readSelectionInPage() {
  const selection = globalThis.getSelection ? globalThis.getSelection() : null;
  const answer = selection ? selection.toString().trim() : "";
  return { answer };
}

export const genericSelectionAdapter = {
  name: "selection",
  matches: () => true,
  read: readSelectionInPage,
};

export const ADAPTERS = [genericSelectionAdapter];

export function pickAdapter(url, adapters = ADAPTERS) {
  return adapters.find((a) => a.matches(url)) ?? genericSelectionAdapter;
}
