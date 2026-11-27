# NammaTicket — System Design

**NammaTicket** is a voice-first AI ticketing copilot for public transport bus conductors (designed around Bengaluru BMTC routes), enabling fast, hands-free, multilingual ticket preparation with calibrated confidence gating and explicit human-in-the-loop confirmation before money changes hands.

---

## 1. Target Persona & Core Problem
- **Persona:** Public transport bus conductor operating in crowded, noisy buses while handling cash, change, and multilingual passengers (Kannada, English, Hindi, Tamil, Telugu).
- **Problem:** Manual Electronic Ticketing Machine (ETM) button presses slow boarding, cause stage/fare errors, and make handling concession/Shakti passes error-prone.
- **Demo Goal (< 3 minutes):** Speak a natural multilingual ticket request → Gemini parses stops, passenger types, fare, and change due → `gemini-decision-1` scores confidence & safety → Conductor confirms on a one-handed high-contrast screen → Ticket issues and shift totals update live.

---

## 2. Multi-Model Gemini 4 Architecture

All verified model strings are centralized in `app/core/models.py` (`MODEL_IDS`):

| Role | Model ID | API Version | Purpose in NammaTicket |
| :--- | :--- | :--- | :--- |
| **Live Voice** | `gemini-3.8-live` | `v1` | Two-way low-latency voice over WebSockets (`/api/voice/live`) with interruptions |
| **Multimodal Audio & Reasoning** | `gemini-4-hydrogen` / `gemini-4-neon` | `v1` (Interactions API) | Direct noisy-bus audio + multilingual text parsing into structured BMTC orders |
| **Calibrated Gating** | `gemini-decision-1` | `v1beta` | Fast (150–250 ms, 0 output tokens) confidence & routing gate: auto-ready vs. clarify ambiguous stop / verify pass |
| **Spoken Reply (TTS)** | `gemini-3.8-flash-lite-tts` | `v1beta` (Interactions API) | Sub-second WAV spoken fare & return-change confirmations (`Kore` voice) |
| **Lightweight Text** | `gemini-3.5-flash-lite` | `v1` | Sub-second text verification & simple prompts (`/gemini/test`) |

### Guardrails
- **Human-in-the-Loop:** No financial ticket issuance or void action finalizes silently when money changes hands or when `decision.confidence < DECISION_CONFIDENCE_THRESHOLD` (`0.75`).
- **Secret Safety:** `GEMINI_API_KEY` lives exclusively in local `.env` (gitignored), never exposed to clients or logs.
- **Gemini 4 Parameter Safety:** Never pass `temperature`, `top_p`, `top_k`, `thinking_budget`, or `thinking_level="minimal"` to Gemini 4 models.

---

## 3. Current Backend Architecture

```text
NammaTicket/
├── Design.md                      # Living architecture & feature documentation
├── GEMINI.md                      # Workspace rules (Caveman, RTK, Gemini 4 guardrails)
├── Dockerfile                     # Python 3.12 Cloud Run production container
├── .dockerignore                  # Excludes .env, .venv, and local caches from images
├── app/
│   ├── main.py                    # FastAPI app factory, router registration, and GET /app UI
│   ├── core/
│   │   ├── config.py              # Environment-backed Settings (pydantic + dotenv)
│   │   ├── models.py              # Centralized MODEL_IDS and confidence thresholds
│   │   ├── genai_clients.py       # Stable v1 and v1beta Google GenAI client factory
│   │   └── logging_utils.py       # INFO-level function/GenAI logger stripping secrets & binary data
│   ├── services/
│   │   ├── gemini_service.py       # Async text generation with 503 retry & sanitized errors
│   │   ├── fare_service.py         # BMTC 500D stages, deterministic fare/change engine, shift ledger
│   │   ├── ticket_agent_service.py # Gemini 4 Hydrogen parser + gemini-decision-1 confidence gate
│   │   ├── voice_service.py        # Multimodal audio parser + gemini-3.8-flash-lite-tts + 3.8 Live config
│   │   └── pass_verify_service.py  # In-memory multimodal Shakti/concession ID check via gemini-decision-1
│   ├── api/
│   │   └── routes/
│   │       ├── health.py           # GET / and GET /health
│   │       ├── gemini.py           # POST /gemini/test
│   │       ├── tickets.py          # GET /api/route, POST /api/tickets/{parse,resolve,issue,void}
│   │       ├── voice.py            # POST /api/voice/parse-audio, POST /api/voice/tts, WS /api/voice/live
│   │       └── passes.py           # POST /api/passes/verify (multimodal ID verification)
│   └── static/
│       └── index.html              # BMTC Daylight cockpit + Audio/TTS + 82mm Receipt + Sandbox UPI QR + ID Check
└── requirements.txt
```

---

## 4. Hackathon Upgrade Roadmap Tracker
- [x] **Step 1 — True Gemini Audio + Spoken Reply:** `MediaRecorder` raw audio -> `gemini-4-hydrogen` inline audio understanding + `gemini-decision-1` gate + `gemini-3.8-flash-lite-tts` WAV spoken confirmation + `WS /api/voice/live` (`gemini-3.8-live`).
- [x] **Step 2 — Realistic BMTC 82mm Thermal Ticket Stub + Sandbox UPI QR Modal:** Perforated 82mm BMTC thermal receipt stub (with Kannada header, barcode SVG, fare/change breakdown, and reprint from Audit/Drawer) + clearly badged **DEMO SANDBOX** UPI QR modal (`demo.500d@nammaticket.sandbox`, fake non-bank handle, no real charge).
- [x] **Step 3 — Non-PII BMTC Pass Check + Active UIDAI/DPDP Privacy Shield:** Shakti Free Passes use a zero-camera 1-tap `Visual Glance ✓` (never scanning Aadhaar). `POST /api/passes/verify` (`gemini-decision-1`, `v1beta`) inspects non-PII BMTC Daily/Student passes in-memory and actively blocks Aadhaar/personal Govt IDs (`block_pii_visual_only`).
- [x] **Step 4 — Cloud Run Deployment & Git Init:** Added Cloud Run `Dockerfile` + `.dockerignore`, updated `README.md` with `gcloud run deploy` instructions, and initialized local Git repository with `.env` strictly gitignored.

### Phase 2 — Real-Life Agentic & Multi-Screen Upgrades
- [x] **Step 5 — True Tool-Calling Conductor Agent (`gemini-4-neon` + Native Tools):** `POST /api/agent/assist` (`conductor_agent_service.py`) executing 4 native tools (`calculate_group_split_fare`, `advance_bus_stage`, `get_shift_cash_ledger`, `find_bmtc_transfer_guidance`) with live UI **Tool Trace** chips, human-in-the-loop split ticket confirmation, and `gemini-3.8-flash-lite-tts` spoken replies.
- [x] **Step 6 — Multi-Route Switcher + Live Route Timeline (`500D`, `335E`, `KIA-7A`):** Added `POST /api/route/select`, 3 live Bengaluru BMTC routes (`500D` ORR Express, `335E` Majestic–Kadugodi, `KIA-7A` Vayu Vajra AC with real non-Shakti AC fare slab), live vertical bus timeline with per-stop boarding counts, and 1-tap `Next Stop` advancement.
- [x] **Step 7 — Depot Handover & Shakti Govt Reimbursement Audit (`gemini-4-neon` + `gemini-decision-1`):** `POST /api/audit/handover` (`audit_service.py`) deterministically computes Cash Deposit, UPI Settled, Voids, and Karnataka Shakti Govt Claim ₹, gates anomaly risk via `gemini-decision-1`, and produces a bilingual English + Kannada (ಕನ್ನಡ) cashier brief via `gemini-4-neon`.
- [x] **Step 8 — Hands-Free `gemini-3.8-live` Mode + Passenger Translator Card:** Wired browser 16kHz PCM mic + 24kHz PCM playback directly to `WS /api/voice/live` (`gemini-3.8-live` with barge-in interruption handling) and added `POST /api/voice/translate` (`gemini-4-hydrogen` + `gemini-3.8-flash-lite-tts`) for Hindi/Kannada/Tamil/Telugu/English passenger announcements.
