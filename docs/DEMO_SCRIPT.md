# Demo script (about 3 minutes, for a screen recording)

Goal of the recording: show that GroundCheck checks an answer claim by claim against *your*
document, shows its evidence, says "uncertain" when it is not sure, and runs entirely on the
laptop. It uses the fictional files in `examples/`, so nothing private is on screen. Do not
say any accuracy number in the recording; there is a slide-free way to talk about it (scene 6).

## Before recording (not on camera)

- Terminal 1: `groundcheck serve --warmup` finished loading (it prints the port).
- Chrome: the extension is loaded and pinned (docs/EXTENSION.md), side panel closed.
- A browser tab with any chatbot (or a text file) containing the answer from
  `examples/northwind-report/cases.json`, first case. Select-able text is all that is needed.
- Close notifications. Zoom the browser to about 125% so text is readable.

## Scenes

| # | Time | What is on screen | What to say | Takeaway (one sentence) |
|---|---|---|---|---|
| 1 | 0:00 to 0:20 | The chatbot's answer about Northwind Cascade (fictional) | "A chatbot answered a question about this annual report. Four sentences, and it sounds confident. Which parts can I trust?" | Fluent answers hide wrong numbers. |
| 2 | 0:20 to 0:45 | Click the extension button; the side panel opens; click **Choose file** and pick `examples/northwind-report/document.html`; the panel shows the file name | "I give GroundCheck the source document once. Everything stays on this machine: the panel only talks to a server on 127.0.0.1." | You supply the ground truth; nothing leaves the laptop. |
| 3 | 0:45 to 1:30 | Select the answer text, right-click, **Check with GroundCheck**; the panel shows the progress text, then the verdict list | "It splits the answer into single claims and checks each one. This one is supported, here is the exact quote and where it is. This one says operating income was 12.5 million; the report says 9.8, so it is contradicted, with the sentence that proves it." | Claim-level verdicts, each with a quote you can verify. |
| 4 | 1:30 to 2:00 | Scroll to the claim about a Polish factory; open **Passages searched** | "This claim is unsupported: the document never mentions it. And I can see which passages were searched, so if the evidence were there and missed, I would notice." | "Not in the document" is different from "wrong", and retrieval misses are visible. |
| 5 | 2:00 to 2:30 | Show an **Uncertain** claim if one appeared (otherwise the "Gross margin rose 2%" claim of the third question); then the **Corrected answer** with **Copy** | "When the checker is not sure it says uncertain instead of guessing. The corrected answer keeps only what the document supports, and I can copy it." | It abstains rather than bluffs, and it can hand back a safe answer. |
| 6 | 2:30 to 3:00 | Terminal: `groundcheck report` output or the README results table (whatever exists); then `docs/THREATS_TO_VALIDITY.md` | "I measured it on a hand-labeled set of claims, and on public datasets, and I wrote down where those numbers can mislead: one annotator, small set, an assumed label mapping. [MEASURED: macro-F1 on gold set] is in the README." | Numbers come from real runs and come with their limits. |

## If something goes wrong on camera

- The panel says "Server: not running": switch to terminal 1, run `groundcheck serve`, click
  the panel again. (Leave it in the recording: it shows the error message is helpful.)
- A verdict is surprising: say so. "That one is a wrong call; this is why the error report
  exists." Do not edit it out.
- The first check is slow: that is the model loading; `--warmup` avoids it.

## One-liner to close

"GroundCheck is a local hallucination checker for RAG answers: verdicts per claim, evidence
you can verify, an honest 'uncertain', and measured limits."
