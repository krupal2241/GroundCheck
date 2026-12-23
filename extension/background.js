// The service worker: the "Check with GroundCheck" context-menu item and the toolbar
// button open the side panel. The panel does the work; this file only hands over the
// selected text. No network access happens here.

const MENU_ID = "groundcheck-check-selection";

function setUp() {
  chrome.contextMenus.removeAll(() => {
    chrome.contextMenus.create({
      id: MENU_ID,
      title: "Check with GroundCheck",
      contexts: ["selection"],
    });
  });
  chrome.sidePanel.setPanelBehavior({ openPanelOnActionClick: true }).catch(() => {});
}

chrome.runtime.onInstalled.addListener(setUp);
chrome.runtime.onStartup.addListener(setUp);

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId !== MENU_ID || !tab) return;
  // Open first: the panel may only be opened while the click's user gesture is alive.
  const opened = chrome.sidePanel.open({ tabId: tab.id });
  await chrome.storage.session.set({
    pending: { answer: info.selectionText ?? "", at: Date.now() },
  });
  await opened.catch(() => {});
});
