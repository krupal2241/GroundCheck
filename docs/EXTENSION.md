# Browser side panel (Chrome extension)

Select a chatbot's answer on any web page, click a button, and see which claims in it your
own document supports, contradicts or does not mention, with the quoted evidence. Everything
runs on your computer: the extension talks only to the GroundCheck server on `127.0.0.1`.

## Before you start (once)

1. Install GroundCheck with the app extra and the real models you want to use, in the folder
   of the repository: `pip install -e ".[app,embed,verifiers]"`, and have Ollama running with
   the model from `config/llm.yaml` if you use the cascade's judge stage.
2. Start the server and leave the terminal window open:

   ```
   groundcheck serve --warmup
   ```

   `--warmup` loads the models now with one tiny check, so your first real check is not slow
   (without it they load on the first request). To try the extension without any models, use
   `groundcheck serve --dry-run`: it uses offline stand-ins and gives meaningless verdicts.

## Load the extension in Chrome (once)

1. Open `chrome://extensions` in Chrome (version 116 or newer).
2. Switch on **Developer mode** (top right).
3. Click **Load unpacked** and choose the `extension` folder of this repository.
4. Click the puzzle-piece icon and **pin** "GroundCheck side panel".

The extension has a fixed ID, and the server accepts it automatically. If you ever load a
copy with another ID, start the server with `groundcheck serve --allow-origin <that ID>`.

## Use it, step by step

1. Click the GroundCheck button in the toolbar. The side panel opens on the right.
   "Server: running" at the top means it found the server. If it says "not running", the
   panel shows the command to start it.
2. Click **Choose file** and pick the document the chatbot should have used (.txt, .md,
   .html or .pdf). The panel remembers it (its name, not its content). **Switch file**
   replaces it and **Clear** forgets it. The server keeps the 16 most recently used documents
   in memory; after a server restart the panel will ask you to choose the file again.
3. Go to the chatbot's page and **select the answer text** with the mouse. Optionally copy
   the question you asked into the panel's "Question" box.
4. Click **Use selection** and then **Check**, or right-click the selected text and choose
   **Check with GroundCheck**, which does both.
5. Read the result: a count per verdict, the answer coloured sentence by sentence, then
   every claim with its verdict (the word and symbol as well as the colour), the quoted
   evidence and where it is (page or paragraph), and, folded away, the passages that were
   searched. If the evidence is not there, look at the searched passages: the checker may
   simply not have found it.
   - **Supported**: the document says it. **Contradicted**: the document says otherwise.
     **Unsupported**: the document does not say it. **Uncertain**: the checker was not sure
     enough to decide; treat the claim as unchecked.
6. If you chose a corrected answer in **Settings** (default: keep only supported claims), it
   appears under "Corrected answer" with a **Copy** button, and the removed claims are listed
   with the reason. A rewrite is shown only if it passed its own check; otherwise the panel
   says so and shows the kept claims.

**Settings** (the link at the top of the panel): the server port (must match
`groundcheck serve --port`), whether to make a corrected answer, and which checker to use
(default: the cascade).

## Limits

- **You select the text.** There is no scraping of any chatbot site and no knowledge of which
  site you are on. A site-specific reader can be added later in `extension/lib/adapters.js`.
- **Local only.** The extension sends the selected text and the document to
  `http://127.0.0.1:<port>` and to nothing else (no analytics, no remote code). The server
  has no password because it only listens on the loopback address and refuses browser
  requests from any origin except this extension and loopback pages.
- **The document must be uploaded.** GroundCheck judges an answer against one document you
  provide; it cannot look things up on the web or see the chatbot's own sources.
- **A check takes seconds to minutes** on a laptop, longer when it needs the local language
  model. **Stop** cancels the wait in the panel; the server finishes the check it started.
- **Accuracy is not established here.** Use the numbers from `groundcheck report`, not this
  tool, to know how often it is right; the cascade's thresholds are provisional until they are
  calibrated on labeled data.
- **Not tested in real Chrome yet.** The code is unit-tested (`node --test extension/test/*.test.js`
  and `pytest tests/test_extension.py`); loading it in Chrome is a manual step listed in
  docs/DESIGN.md, "Needs verification on a Mac".

## For developers

No build step: the files in `extension/` are what Chrome loads. Logic that does not touch
`chrome.*` lives in `extension/lib/` (`request.js`, `format.js`, `api.js`, `adapters.js`,
`state.js`) and is tested with `node --test extension/test/*.test.js`. The panel builds the page from
text nodes only (never `innerHTML`), the content security policy allows only the extension's
own scripts and connections to `127.0.0.1`, and the permissions are `activeTab`, `storage`,
`sidePanel`, `contextMenus` and `scripting`, with host access only to `http://127.0.0.1/*`.
The manifest's `key` fixes the extension ID; the matching ID is
`groundcheck.check.api.BUNDLED_EXTENSION_ID`, and a test fails if they ever differ.
