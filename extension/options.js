import { makeClient } from "./lib/api.js";
import { describeError } from "./lib/format.js";
import { VERIFIERS } from "./lib/request.js";
import { loadSettings, saveSettings } from "./lib/state.js";

const $ = (id) => document.getElementById(id);

async function init() {
  const settings = await loadSettings(chrome.storage.local);
  for (const name of VERIFIERS) $("verifier").append(new Option(name, name));
  $("port").value = settings.port;
  $("correct").value = settings.correct;
  $("verifier").value = settings.verifier;
  $("save").addEventListener("click", async () => {
    try {
      const saved = await saveSettings(chrome.storage.local, {
        port: $("port").value,
        correct: $("correct").value,
        verifier: $("verifier").value,
      });
      $("message").textContent = `Saved. Port ${saved.port}.`;
      $("command").textContent = saved.port === 8000 ? "groundcheck serve" : `groundcheck serve --port ${saved.port}`;
    } catch (error) {
      $("message").textContent = error.message;
    }
  });
  $("test").addEventListener("click", async () => {
    try {
      await makeClient($("port").value).health();
      $("message").textContent = "Connected: the server is running.";
    } catch (error) {
      const info = describeError(error);
      $("message").textContent = `${info.title} ${info.hint}`;
    }
  });
}

init();
