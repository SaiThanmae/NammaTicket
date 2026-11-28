"""Automated regression test suite for NammaTicket backend & Gemini 4 pipelines.

Feature & Use Cases:
- Verifies deterministic BMTC multi-route fare rules (`500D`, `335E`, `KIA-7A`
  Vayu Vajra AC non-Shakti enforcement) and shift ledger issue/void math.
- Verifies `gemini-decision-1` cross-talk detection (`has_crosstalk_or_noise`)
  and UIDAI/DPDP Aadhaar Privacy Shield (`block_pii_visual_only`).
- Verifies `gemini-4-neon` multi-turn tool-calling Conductor Agent, Depot
  Handover Shakti Govt Claim reconciliation, Passenger Translator, and secret /
  inline-data log stripping.
"""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from app.api.routes.agent import AgentAssistRequest, conductor_agent_assist
from app.api.routes.audit import DepotHandoverRequest, create_depot_handover
from app.api.routes.health import health_check, read_root
from app.api.routes.passes import PassVerifyRequest, verify_pass_endpoint
from app.api.routes.tickets import (
    IssueTicketRequest,
    ParseVoiceRequest,
    ResolveTicketRequest,
    SelectRouteRequest,
    get_route_state,
    issue_confirmed_ticket,
    parse_ticket_utterance,
    resolve_ticket_draft,
    select_active_route,
    void_issued_ticket,
)
from app.api.routes.voice import TranslateRequest, translate_passenger_endpoint
from app.core.config import get_settings
from app.core.logging_utils import sanitize_for_log
from app.main import app


class NammaTicketTestSuite(unittest.IsolatedAsyncioTestCase):
    """End-to-end unit and mocked-SDK tests for NammaTicket."""

    def setUp(self) -> None:
        os.environ["GEMINI_API_KEY"] = "dummy-test-key"
        get_settings.cache_clear()
        select_active_route(SelectRouteRequest(route_code="500D"))

    def test_health_and_openapi_routes(self) -> None:
        """System health endpoints, root browser UI, and all 15 OpenAPI paths work."""
        from fastapi.responses import FileResponse
        from starlette.requests import Request

        api_req = Request({"type": "http", "headers": [(b"accept", b"application/json")]})
        browser_req = Request({"type": "http", "headers": [(b"accept", b"text/html")]})
        self.assertEqual(read_root(api_req)["status"], "running")
        self.assertIsInstance(read_root(browser_req), FileResponse)
        self.assertEqual(health_check()["status"], "ok")
        paths = set(app.openapi()["paths"].keys())
        expected = {
            "/",
            "/health",
            "/gemini/test",
            "/api/route",
            "/api/route/select",
            "/api/tickets/parse",
            "/api/tickets/resolve",
            "/api/tickets/issue",
            "/api/tickets/{ticket_id}/void",
            "/api/voice/parse-audio",
            "/api/voice/tts",
            "/api/voice/translate",
            "/api/passes/verify",
            "/api/agent/assist",
            "/api/audit/handover",
        }
        self.assertTrue(expected.issubset(paths))

    def test_multi_route_and_ac_non_shakti_rule(self) -> None:
        """KIA-7A Vayu Vajra AC enforces non-Shakti adult AC fare billing."""
        state_500 = get_route_state()
        self.assertEqual(state_500.active_route.route_code, "500D")
        self.assertEqual(len(state_500.available_routes), 3)

        select_active_route(SelectRouteRequest(route_code="KIA-7A"))
        fare_ac = resolve_ticket_draft(
            ResolveTicketRequest(
                boarding_stage_id="hsr_bda",
                destination_stage_id="kia_airport",
                adult_count=1,
                shakti_pass_count=1,
                payment_method="cash",
                cash_tendered=600,
            )
        )
        self.assertFalse(fare_ac.shakti_eligible)
        self.assertEqual(fare_ac.shakti_pass_count, 0)
        self.assertEqual(fare_ac.adult_count, 2)
        self.assertEqual(fare_ac.total_fare, 540)
        self.assertEqual(fare_ac.change_due, 60)

    def test_issue_and_void_ledger_accounting(self) -> None:
        """Issuing and voiding tickets accurately updates cash & ticket counters."""
        before = get_route_state().shift
        issued = issue_confirmed_ticket(
            IssueTicketRequest(
                boarding_stage_id="agara_junction",
                destination_stage_id="marathahalli_bridge",
                adult_count=2,
                shakti_pass_count=1,
                payment_method="cash",
                cash_tendered=100,
            )
        )
        self.assertEqual(issued.shift.tickets_issued, before.tickets_issued + 1)
        self.assertEqual(issued.shift.cash_collected, before.cash_collected + 40)
        self.assertEqual(issued.shift.shakti_passes, before.shakti_passes + 1)

        voided = void_issued_ticket(issued.ticket.ticket_id.lstrip("#"))
        self.assertTrue(voided.ticket.voided)
        self.assertEqual(voided.shift.tickets_issued, before.tickets_issued)
        self.assertEqual(voided.shift.cash_collected, before.cash_collected)

    async def test_crosstalk_gate_forces_disambiguation(self) -> None:
        """gemini-decision-1 cross-talk probability >= 0.55 opens Disambiguation Sheet."""
        mock_v1 = MagicMock()
        mock_v1.aio.interactions.create = AsyncMock(
            return_value=SimpleNamespace(
                output_text=json.dumps(
                    {
                        "destination_stage_id": "marathahalli_bridge",
                        "candidate_stage_ids": ["bellandur", "marathahalli_bridge"],
                        "adult_count": 2,
                        "child_count": 0,
                        "shakti_pass_count": 0,
                        "payment_method": "cash",
                        "cash_tendered": None,
                        "detected_language": "English",
                        "clarification_prompt": "Bellandur or Marathahalli?",
                    }
                )
            )
        )
        mock_beta = MagicMock()
        mock_beta.aio.decisions.create = AsyncMock(
            return_value=SimpleNamespace(
                answers={
                    "needs_disambiguation": SimpleNamespace(noul=0.35, confidence=0.80),
                    "needs_pass_check": SimpleNamespace(noul=0.05, confidence=0.95),
                    "has_crosstalk_or_noise": SimpleNamespace(noul=0.81, confidence=0.92),
                    "route_action": SimpleNamespace(choice="ready_to_issue", confidence=0.84),
                }
            )
        )
        with (
            patch("app.services.ticket_agent_service.get_genai_client", return_value=mock_v1),
            patch("app.services.ticket_agent_service.get_beta_genai_client", return_value=mock_beta),
        ):
            res = await parse_ticket_utterance(
                ParseVoiceRequest(
                    transcript="Bellandur... wait no Marathahalli two adults",
                    boarding_stage_id="agara_junction",
                )
            )
        self.assertTrue(res.decision_gate.requires_disambiguation_sheet)
        self.assertGreaterEqual(res.decision_gate.crosstalk_prob, 0.8)

    async def test_uidai_dpdp_privacy_shield_blocks_govt_id(self) -> None:
        """gemini-decision-1 actively blocks Aadhaar/Govt IDs in Pass Scan."""
        mock_beta = MagicMock()
        mock_beta.aio.decisions.create = AsyncMock(
            return_value=SimpleNamespace(
                answers={
                    "contains_personal_govt_id": SimpleNamespace(noul=0.95, confidence=0.96),
                    "is_legible_pass": SimpleNamespace(noul=0.90, confidence=0.90),
                    "pass_eligibility": SimpleNamespace(choice="pii_govt_id_blocked", confidence=0.96),
                    "verification_quality": SimpleNamespace(score=0.10, confidence=0.90),
                }
            )
        )
        with patch("app.services.pass_verify_service.get_beta_genai_client", return_value=mock_beta):
            res = await verify_pass_endpoint(
                PassVerifyRequest(image_base64="/9j/4AAQSkZJRgABAQAAAQABAAD")
            )
        self.assertTrue(res.pii_blocked)
        self.assertEqual(res.recommended_action, "block_pii_visual_only")

    async def test_conductor_agent_split_group_order(self) -> None:
        """gemini-4-neon tool loop executes calculate_group_split_fare accurately."""
        turn1 = SimpleNamespace(
            id="inter_1",
            steps=[
                SimpleNamespace(
                    type="function_call",
                    id="call_1",
                    name="calculate_group_split_fare",
                    arguments={
                        "legs": [
                            {"destination_stage_id": "bellandur", "adult_count": 3},
                            {"destination_stage_id": "kr_puram", "adult_count": 2},
                        ],
                        "payment_method": "cash",
                        "cash_tendered": 500,
                    },
                )
            ],
            output_text="",
        )
        turn2 = SimpleNamespace(
            id="inter_2",
            steps=[],
            output_text="Total ₹105, return ₹395 from ₹500.",
        )
        mock_v1 = MagicMock()
        mock_v1.aio.interactions.create = AsyncMock(side_effect=[turn1, turn2])
        with patch("app.services.conductor_agent_service.get_genai_client", return_value=mock_v1):
            res = await conductor_agent_assist(
                AgentAssistRequest(
                    query="Split 500 for 3 Bellandur and 2 KR Puram",
                    boarding_stage_id="agara_junction",
                    speak_reply=False,
                )
            )
        self.assertEqual(res.tool_trace[0].tool_name, "calculate_group_split_fare")
        self.assertIsNotNone(res.split_ticket_plan)
        self.assertEqual(res.split_ticket_plan.grand_total, 105)
        self.assertEqual(res.split_ticket_plan.change_due, 395)

    async def test_depot_handover_and_passenger_translate(self) -> None:
        """Depot Handover computes Shakti claim and Translator returns localized text."""
        mock_beta = MagicMock()
        mock_beta.aio.decisions.create = AsyncMock(
            return_value=SimpleNamespace(
                answers={
                    "has_audit_anomaly": SimpleNamespace(noul=0.05, confidence=0.95),
                    "handover_status": SimpleNamespace(choice="clear_for_signoff", confidence=0.95),
                    "audit_risk": SimpleNamespace(score=0.08, confidence=0.93),
                }
            )
        )
        mock_v1 = MagicMock()
        mock_v1.aio.interactions.create = AsyncMock(
            side_effect=[
                SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "english_summary": "Clean shift ready for cash drop.",
                            "kannada_summary": "ಪಾಳಿ ಯಶಸ್ವಿಯಾಗಿ ಪೂರ್ಣಗೊಂಡಿದೆ.",
                            "action_checklist": ["Deposit cash", "Log Shakti claim"],
                        }
                    )
                ),
                SimpleNamespace(
                    output_text=json.dumps(
                        {
                            "source_language": "English",
                            "target_language": "Hindi",
                            "translated_text": "अगला स्टॉप मराठाहल्ली है।",
                            "romanized_text": "Agla stop Marathahalli hai.",
                        }
                    )
                ),
            ]
        )
        with (
            patch("app.services.audit_service.get_beta_genai_client", return_value=mock_beta),
            patch("app.services.audit_service.get_genai_client", return_value=mock_v1),
            patch("app.services.voice_service.get_genai_client", return_value=mock_v1),
        ):
            rep = await create_depot_handover(DepotHandoverRequest())
            tr = await translate_passenger_endpoint(
                TranslateRequest(text="Next stop is Marathahalli.", target_language="Hindi", speak_reply=False)
            )
        self.assertGreaterEqual(rep.shakti_govt_claim_inr, 260)
        self.assertEqual(tr.target_language, "Hindi")

    def test_log_sanitizer_strips_secrets_and_binary(self) -> None:
        """sanitize_for_log strips API keys and inline binary/audio payloads."""
        safe = sanitize_for_log(
            {"api_key": "AIzaSecret", "data": "base64audio", "msg": "leak AIzaSecret"},
            secret_values=("AIzaSecret",),
        )
        self.assertEqual(safe["api_key"], "[REDACTED]")
        self.assertTrue(str(safe["data"]).startswith("<inline_data_stripped:"))
        self.assertNotIn("AIzaSecret", safe["msg"])


if __name__ == "__main__":
    unittest.main()
