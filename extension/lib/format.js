// Pure helpers: turn the API's CheckResult JSON into plain objects the panel renders.
// Everything is rendered as text nodes, never parsed as markup, so a document or an
// answer cannot inject HTML.

export const VERDICTS = {
  supported: { label: "Supported", css: "v-supported", icon: "✓" },
  contradicted: { label: "Contradicted", css: "v-contradicted", icon: "✗" },
  unsupported: { label: "Unsupported", css: "v-unsupported", icon: "?" },
  uncertain: { label: "Uncertain", css: "v-uncertain", icon: "~" },
};

const UNCERTAIN_HELP =
  "The checker was not sure enough to decide. Treat this claim as unchecked.";

export function verdictMeta(verdict) {
  return VERDICTS[verdict] ?? { label: String(verdict), css: "v-unknown", icon: "·" };
}

export function normalize(text) {
  return String(text ?? "").replace(/\s+/g, " ").trim();
}

// Split `text` around `quote` (whitespace-insensitive) for highlighting the evidence.
export function markQuote(text, quote) {
  const flat = normalize(text);
  const needle = normalize(quote);
  const at = needle ? flat.indexOf(needle) : -1;
  if (at < 0) return [{ text: flat, mark: false }];
  const parts = [];
  if (at > 0) parts.push({ text: flat.slice(0, at), mark: false });
  parts.push({ text: needle, mark: true });
  if (at + needle.length < flat.length) {
    parts.push({ text: flat.slice(at + needle.length), mark: false });
  }
  return parts;
}

export function percent(x) {
  return `${Math.round(Math.min(Math.max(Number(x) || 0, 0), 1) * 100)}%`;
}

export function claimView(claim) {
  const meta = verdictMeta(claim.verdict);
  const quote = claim.evidence?.quote ?? "";
  return {
    text: claim.claim,
    verdict: claim.verdict,
    label: meta.label,
    css: meta.css,
    icon: meta.icon,
    confidence: percent(claim.confidence),
    stage: claim.stage ?? null,
    quote,
    position: claim.evidence?.position ?? null,
    note: claim.note || (claim.verdict === "uncertain" ? UNCERTAIN_HELP : ""),
    passages: (claim.passages ?? []).map((p) => ({
      id: p.chunk_id,
      rank: p.rank,
      position: p.position ?? null,
      parts: markQuote(p.text, claim.evidence?.chunk_id === p.chunk_id ? quote : ""),
    })),
  };
}

// The answer as runs of text with the verdict of the sentence they belong to.
export function answerRuns(segments) {
  return (segments ?? []).map((s) => ({
    text: s.text,
    verdict: s.verdict,
    css: s.verdict ? verdictMeta(s.verdict).css : "v-none",
    claimNumbers: s.claim_numbers ?? [],
  }));
}

export function summaryChips(summary) {
  return Object.keys(VERDICTS)
    .map((v) => ({ verdict: v, count: summary?.[v] ?? 0, ...verdictMeta(v) }))
    .filter((c) => c.count > 0);
}

export function correctionView(correction) {
  if (!correction) return null;
  return {
    answer: correction.answer,
    modeUsed: correction.mode_used,
    modeRequested: correction.mode_requested,
    fellBack: correction.mode_requested !== correction.mode_used,
    fallbackReason: correction.fallback_reason || "",
    removed: (correction.removed ?? []).map((r) => ({
      claim: r.claim,
      label: verdictMeta(r.verdict).label,
      css: verdictMeta(r.verdict).css,
      reason: r.reason,
    })),
  };
}

export function resultView(result) {
  const claims = (result.claims ?? []).map(claimView);
  return {
    document: result.document?.name ?? "",
    abstention: Boolean(result.abstention),
    chips: summaryChips(result.summary),
    claims,
    runs: answerRuns(result.answer_segments),
    correction: correctionView(result.correction),
    provisional: result.thresholds_provisional === true,
    seconds: result.timing ? (result.timing.total_ms / 1000).toFixed(1) : null,
  };
}

// An HTTP error from the server, or a network failure, as a title and a hint.
export function describeError(error) {
  const status = error?.status;
  const detail = error?.detail ? String(error.detail) : "";
  if (status === undefined || status === null) {
    if (error?.name === "AbortError") {
      return { title: "Stopped.", hint: "The check was cancelled.", kind: "aborted" };
    }
    if (error instanceof TypeError || /fetch|network/i.test(String(error?.message))) {
      return {
        title: "The GroundCheck server is not running.",
        hint: "Start it with: groundcheck serve",
        kind: "offline",
      };
    }
    return { title: String(error?.message ?? error), hint: "", kind: "other" };
  }
  if (status === 403) {
    return {
      title: "The server refused this extension.",
      hint: `${detail} Restart it with: groundcheck serve (it accepts this extension by default).`,
      kind: "forbidden",
    };
  }
  if (status === 404) {
    return {
      title: "The server no longer has this document.",
      hint: "It was restarted or made room for newer documents. Choose the file again.",
      kind: "document-gone",
    };
  }
  if (status === 413) {
    return { title: "That is too large.", hint: detail || "Use a smaller file.", kind: "too-large" };
  }
  if (status === 422) {
    return { title: "The server could not read the request.", hint: detail, kind: "invalid" };
  }
  return { title: detail || `The server answered ${status}.`, hint: "", kind: "server" };
}
