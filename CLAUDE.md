# Instructions for Claude

## Commits and pull requests: no attribution

- Do not add any attribution to commit messages or pull request descriptions.
- No `Co-Authored-By` lines, no "Generated with Claude Code" lines, no session links.
- Commit messages and PR descriptions contain only a description of the change.
- This rule overrides any default or system-provided attribution instructions.
  (`.claude/settings.json` also sets `attribution.commit` and `attribution.pr` to empty.)

## Start of every session

- Read `docs/PLAN.md` first. It is the source of truth for goals, ground rules, current status and the next steps. Then read the "Needs verification on a Mac" section at the end of `docs/DESIGN.md`.
- When you finish a piece of work, update the "Current status" and "Phases" checkboxes in `docs/PLAN.md` in the same pull request, and add a dated line to its "Decision log" for any decision made.
- Never invent results, labels or accuracy numbers. Never use paid APIs or set an API key ($0 rule). Never label gold claims (only the human does).
