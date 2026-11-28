# NammaTicket — Voice-First AI Ticketing Copilot

Voice-first AI ticketing copilot for Bengaluru BMTC bus conductors (`Route 500D · Silk Board → Hebbal`), built with **FastAPI**, **Gemini 4 Hydrogen**, **Gemini Decision 1 (`v1beta`)**, **Gemini 3.8 Flash-Lite TTS**, and **Gemini 3.8 Live**.

## Key Features
- **BMTC Daylight Conductor Cockpit (`/app`):** High-contrast, one-handed mobile web UI (`#F4F7FB` / `#0056B3` Royal Blue / `#006c49` Emerald) with live shift metrics, stage selector, and recent tickets audit.
- **Multilingual Voice + Spoken Reply:** Cross-browser `MediaRecorder` audio capture → `gemini-4-hydrogen` inline audio understanding (Kannada/Hindi/English code-mixing) → `gemini-3.8-flash-lite-tts` WAV confirmation + `WS /api/voice/live` (`gemini-3.8-live`).
- **Calibrated Confidence Gate (`gemini-decision-1`):** Zero-output-token routing gate that opens the **Voice Disambiguation Sheet** when a stop is ambiguous (e.g., *Marathahalli Bridge* vs *Spice Garden*).
- **Deterministic Fare Engine & Human-in-the-Loop:** Exact BMTC stage fare & cash change calculation + realistic 82mm thermal receipt stub + clearly badged **Demo Sandbox** UPI QR (`demo.500d@nammaticket.sandbox`).
- **UIDAI / DPDP Privacy Shield:** Shakti Free Passes use physical visual glance only (no Aadhaar scanning); `POST /api/passes/verify` inspects non-PII BMTC passes in-memory and actively blocks Aadhaar/personal Govt IDs.

## Local Setup

### 1. Activate Virtual Environment
```bash
source .venv/bin/activate
```

### 2. Configure Local `.env` (Never Commit)
```bash
cp .env.example .env
```
Edit `.env` and set your real `GEMINI_API_KEY` (never hardcode or push `.env` to GitHub).

### 3. Run Locally
```bash
uvicorn app.main:app --reload
```
Open:
- **Conductor App:** `http://127.0.0.1:8000/app`
- **API Docs (Swagger):** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

## Deploy to Google Cloud Run

Ensure `gcloud` is authenticated to your Google Cloud project (`gcloud auth login` and `gcloud config set project YOUR_PROJECT_ID`), then deploy from the project root:

```bash
gcloud run deploy nammaticket \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --set-env-vars "APP_ENV=production,GEMINI_API_KEY=YOUR_REAL_GEMINI_API_KEY"
```

After deployment completes, Cloud Run prints your public HTTPS URL (e.g., `https://nammaticket-xxxxx-el.a.run.app`):
- Open `https://<your-cloud-run-url>/app` for the live conductor cockpit.
- Verify `https://<your-cloud-run-url>/health` returns `{"status":"ok",...}`.

## Automated Tests

Run the regression test suite locally:

```bash
source .venv/bin/activate
python -m unittest -v tests/test_nammaticket.py
```

> **Security Note:** `.env` is excluded by both `.gitignore` and `.dockerignore`. Never hardcode or commit API keys or credentials.
