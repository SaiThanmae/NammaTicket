# NammaTicket Workspace Rules

## 1. Caveman Token-Saving Style
- Keep prose ultra-terse and direct: drop filler, pleasantries, hedging, and repetition.
- Keep all code, file paths, commands, error messages, and technical terms 100% accurate and complete.
- **Auto-clarity:** Switch to normal clear prose for security warnings, destructive actions, or complex setup steps where ambiguity could cause errors.

## 2. Terminal Efficiency (RTK)
- When `rtk` is available on PATH, prefix noisy read/status/test commands (`git status`, `git diff`, `git log`, `pytest`, `npm`) with `rtk` to minimize token usage.

## 3. Security & Secrets
- Never hardcode, print, log, commit, or return `GEMINI_API_KEY` or any secret.
- Keep secrets exclusively in local `.env` (gitignored); document placeholders only in `.env.example`.

## 4. Gemini 4 & Hackathon Engineering Guidelines
- Centralize all model identifiers (`MODEL_IDS`) and configurable values in `app/core/`.
- Prefer current SDK patterns:
  - `gemini-3.8-live` for real-time two-way voice over WebSockets.
  - `gemini-decision-1` (`api_version="v1beta"`) for calibrated routing, confidence gating, and human-in-the-loop escalation.
  - `gemini-4-hydrogen` / `gemini-4-neon` (Interactions API) for reasoning and tool/structured outputs.
  - `gemini-3.5-flash-lite` for fast lightweight text.
- Never pass `temperature`, `top_p`, `top_k`, `thinking_budget`, or `thinking_level="minimal"` to Gemini 4 models.
- Never prompt models to emit raw JSON tool calls in plain text; use native tools, structured outputs, or Decisions API.
- Require explicit human (conductor) confirmation before finalizing any financial/ticket issuance action when confidence is below threshold or money changes hands.
- Keep one file per feature, start each file with a concise purpose/use-case docstring, add function docstrings, maintain root `Design.md`, and log function/GenAI calls at `INFO` level while stripping inline binary/audio data and secrets.
