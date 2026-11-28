"""Tool-calling Gemini 4 Neon Conductor Copilot Agent with live tool trace.

Feature & Use Cases:
- Runs a real multi-turn stateful Interactions API tool-calling loop using
  `gemini-4-neon` (`MODEL_IDS["frontier_fast"]`) with 4 native backend tools:
  1. `calculate_group_split_fare` — Multi-destination group orders + single cash change.
  2. `advance_bus_stage` — Voice-driven bus stage advancement along BMTC 500D.
  3. `get_shift_cash_ledger` — Live cash pouch, UPI, Shakti, and void reconciliation.
  4. `find_bmtc_transfer_guidance` — Real Bengaluru BMTC transfer advice for passengers.
- Returns structured `tool_trace` records so the UI displays every tool call
  executed by the agent, plus optional `gemini-3.8-flash-lite-tts` spoken reply.
- Human-in-the-loop: group split tickets are prepared as drafts and require
  explicit conductor confirmation before issuing into `shift_ledger`.
"""

import asyncio
import json
import time
from typing import Any, Literal

from google.genai import types
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.core.genai_clients import get_genai_client
from app.core.logging_utils import log_function_call, log_genai_call
from app.core.models import MODEL_IDS
from app.services.fare_service import (
    FareBreakdown,
    calculate_fare,
    get_active_route,
    get_all_stages,
    get_stage,
    shift_ledger,
)
from app.services.voice_service import synthesize_conductor_speech

MAX_AGENT_TOOL_TURNS = 4


class AgentToolTrace(BaseModel):
    """Single tool execution trace entry surfaced in the conductor UI."""

    tool_name: str
    arguments: dict[str, Any]
    result_summary: str
    duration_ms: int


class SplitTicketPlan(BaseModel):
    """Multi-leg group ticket plan awaiting conductor confirmation."""

    legs: list[FareBreakdown]
    grand_total: int
    payment_method: Literal["cash", "upi"] = "cash"
    cash_tendered: int | None = None
    change_due: int | None = None


class ConductorAgentResponse(BaseModel):
    """Final response from the Gemini 4 Neon tool-calling Conductor Agent."""

    model: str
    query: str
    reply_text: str
    tool_trace: list[AgentToolTrace] = Field(default_factory=list)
    new_current_stage_id: str | None = None
    split_ticket_plan: SplitTicketPlan | None = None
    tts_audio_base64: str | None = None
    tts_mime_type: str | None = None


BMTC_TRANSFER_KB: list[dict[str, Any]] = [
    {
        "keywords": ["airport", "kia", "kempegowda", "devanahalli", "flight"],
        "destination": "Kempegowda International Airport (KIA)",
        "on_route_500d": False,
        "interchange_stage": "Hebbal (or Bellandur / Marathahalli)",
        "connecting_buses": ["KIA-7A (from HSR/Agara/Bellandur)", "KIA-8 (from ORR/Marathahalli/Hebbal)"],
        "approx_fare_inr": "₹240–₹290 (Vajra AC)",
        "tip": "Direct KIA-7A / KIA-8 Vayu Vajra AC buses stop on Outer Ring Road at Bellandur, Marathahalli, and Hebbal.",
    },
    {
        "keywords": ["majestic", "kempegowda bus", "ksrtc", "city railway", "sbc"],
        "destination": "Majestic (Kempegowda Bus Station)",
        "on_route_500d": False,
        "interchange_stage": "Silk Board or Marathahalli Bridge",
        "connecting_buses": ["335E (from Marathahalli)", "356CW / 342F (from Silk Board)"],
        "approx_fare_inr": "₹25–₹30",
        "tip": "Get down at Marathahalli Bridge and board 335E straight to Majestic.",
    },
    {
        "keywords": ["whitefield", "itpl", "kadugodi", "hope farm", "hoodi"],
        "destination": "Whitefield / ITPL / Kadugodi",
        "on_route_500d": False,
        "interchange_stage": "Marathahalli Bridge or Mahadevapura",
        "connecting_buses": ["335E", "500F", "333P"],
        "approx_fare_inr": "₹15–₹20",
        "tip": "Alight at Marathahalli Bridge (Stage 08) and take 335E or 500F toward ITPL/Whitefield.",
    },
    {
        "keywords": ["electronic city", "ecity", "infosys", "hosur"],
        "destination": "Electronic City",
        "on_route_500d": False,
        "interchange_stage": "Silk Board (Stage 01)",
        "connecting_buses": ["356CW", "600F", "360B"],
        "approx_fare_inr": "₹20–₹25",
        "tip": "Change at Silk Board Junction toward Hosur Road for frequent 356CW/600F buses.",
    },
    {
        "keywords": ["indiranagar", "domlur", "mg road", "trinity"],
        "destination": "Indiranagar / MG Road",
        "on_route_500d": False,
        "interchange_stage": "Marathahalli Bridge or KR Puram",
        "connecting_buses": ["335E (via HAL/Domlur)", "Purple Line Metro from KR Puram"],
        "approx_fare_inr": "₹20–₹25",
        "tip": "Alight at KR Puram (Stage 11) for Namma Metro Purple Line to Indiranagar/MG Road.",
    },
]

CONDUCTOR_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "calculate_group_split_fare",
        "description": (
            "Calculate exact BMTC 500D fares for a group buying tickets to multiple destinations "
            "(or a complex split order) and compute a single combined cash return change."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "legs": {
                    "type": "array",
                    "description": "List of destination legs in the group order.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "destination_stage_id": {
                                "type": "string",
                                "description": "Canonical BMTC 500D stage_id.",
                            },
                            "adult_count": {"type": "integer", "description": "Adult tickets for this stop."},
                            "child_count": {"type": "integer", "description": "Child/half tickets for this stop."},
                            "shakti_pass_count": {"type": "integer", "description": "Shakti free passes for this stop."},
                        },
                        "required": ["destination_stage_id"],
                    },
                },
                "payment_method": {
                    "type": "string",
                    "enum": ["cash", "upi"],
                    "description": "Payment mode for the combined order.",
                },
                "cash_tendered": {
                    "type": "integer",
                    "description": "Total cash note handed by passenger in INR, if mentioned.",
                },
            },
            "required": ["legs"],
        },
    },
    {
        "type": "function",
        "name": "advance_bus_stage",
        "description": (
            "Advance the bus's current boarding stage to the next stop along Route 500D, "
            "or set it to a specific stage_id when the conductor says 'Next stop' or 'Reached Bellandur'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target_stage_id": {
                    "type": "string",
                    "description": "Optional canonical stage_id to jump to; omit to advance by 1 stage.",
                },
            },
        },
    },
    {
        "type": "function",
        "name": "get_shift_cash_ledger",
        "description": (
            "Read the live conductor shift ledger: total tickets issued, cash in pouch, "
            "UPI collected, Shakti free pass count, voided count, and last 3 tickets."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "type": "function",
        "name": "find_bmtc_transfer_guidance",
        "description": (
            "Look up whether a Bengaluru destination is directly on BMTC 500D or which "
            "interchange stop and connecting BMTC bus / Metro line a passenger should take."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "destination_query": {
                    "type": "string",
                    "description": "Destination asked by the passenger (e.g., Airport, Majestic, Whitefield, Indiranagar).",
                },
            },
            "required": ["destination_query"],
        },
    },
]


def _execute_tool(
    name: str,
    arguments: dict[str, Any],
    boarding_stage_id: str,
) -> tuple[dict[str, Any], str, str | None, SplitTicketPlan | None]:
    """Execute one local conductor tool deterministically and return summary + UI hooks."""
    if name == "calculate_group_split_fare":
        raw_legs = arguments.get("legs") or []
        payment_method: Literal["cash", "upi"] = (
            "upi" if arguments.get("payment_method") == "upi" else "cash"
        )
        cash_tendered = arguments.get("cash_tendered")
        if cash_tendered is not None:
            cash_tendered = int(cash_tendered)

        valid_ids = {s.stage_id for s in get_all_stages()}
        computed_legs: list[FareBreakdown] = []
        for leg in raw_legs:
            dest_id = str(leg.get("destination_stage_id", "")).strip()
            if dest_id not in valid_ids:
                dest_id = "marathahalli_bridge"
            fare = calculate_fare(
                boarding_stage_id=boarding_stage_id,
                destination_stage_id=dest_id,
                adult_count=int(leg.get("adult_count", 1) or 0),
                child_count=int(leg.get("child_count", 0) or 0),
                shakti_pass_count=int(leg.get("shakti_pass_count", 0) or 0),
                payment_method=payment_method,
            )
            computed_legs.append(fare)

        grand_total = sum(l.total_fare for l in computed_legs)
        change_due = (
            max(0, cash_tendered - grand_total)
            if payment_method == "cash" and cash_tendered is not None
            else None
        )
        plan = SplitTicketPlan(
            legs=computed_legs,
            grand_total=grand_total,
            payment_method=payment_method,
            cash_tendered=cash_tendered,
            change_due=change_due,
        )
        payload = {
            "legs": [
                {
                    "destination": l.destination_stage.name,
                    "adult_count": l.adult_count,
                    "child_count": l.child_count,
                    "shakti_pass_count": l.shakti_pass_count,
                    "leg_total_inr": l.total_fare,
                }
                for l in computed_legs
            ],
            "grand_total_inr": grand_total,
            "payment_method": payment_method,
            "cash_tendered_inr": cash_tendered,
            "change_due_inr": change_due,
        }
        summary = f"{len(computed_legs)} legs · Total ₹{grand_total}" + (
            f" (Return ₹{change_due})" if change_due is not None else ""
        )
        return payload, summary, None, plan

    if name == "advance_bus_stage":
        stages = get_all_stages()
        target_id = arguments.get("target_stage_id")
        if target_id and any(s.stage_id == target_id for s in stages):
            new_stage = get_stage(str(target_id))
        else:
            idx = next((i for i, s in enumerate(stages) if s.stage_id == boarding_stage_id), 0)
            new_stage = stages[min(idx + 1, len(stages) - 1)]
        next_idx = min(new_stage.stage_number, len(stages) - 1)
        next_stage = stages[next_idx]
        payload = {
            "new_current_stage_id": new_stage.stage_id,
            "new_current_stage_name": new_stage.name,
            "stage_number": new_stage.stage_number,
            "next_stage_name": next_stage.name,
        }
        summary = f"Stage {new_stage.stage_number:02d} → {new_stage.name}"
        return payload, summary, new_stage.stage_id, None

    if name == "get_shift_cash_ledger":
        s = shift_ledger.summary()
        recent = shift_ledger.list_recent(limit=5)
        voided_count = sum(1 for t in recent if t.voided)
        payload = {
            "tickets_issued": s.tickets_issued,
            "cash_in_pouch_inr": s.cash_collected,
            "upi_collected_inr": s.upi_collected,
            "shakti_free_passes": s.shakti_passes,
            "recent_voided_count": voided_count,
            "last_ticket_id": recent[0].ticket_id if recent else None,
        }
        summary = f"{s.tickets_issued} tkts · ₹{s.cash_collected} cash · {s.shakti_passes} Shakti"
        return payload, summary, None, None

    if name == "find_bmtc_transfer_guidance":
        q = str(arguments.get("destination_query", "")).lower().strip()
        for stage in get_all_stages():
            if q in stage.name.lower() or any(q in a for a in stage.aliases):
                fare = calculate_fare(boarding_stage_id=boarding_stage_id, destination_stage_id=stage.stage_id)
                payload = {
                    "on_route_500d": True,
                    "destination": stage.name,
                    "stage_number": stage.stage_number,
                    "adult_fare_inr": fare.adult_unit_fare,
                    "tip": f"Direct stop on Route 500D at Stage {stage.stage_number:02d} ({stage.landmark}).",
                }
                return payload, f"Direct on 500D: {stage.name} (₹{fare.adult_unit_fare})", None, None

        for entry in BMTC_TRANSFER_KB:
            if any(k in q for k in entry["keywords"]):
                return entry, f"Transfer at {entry['interchange_stage']}", None, None

        payload = {
            "on_route_500d": False,
            "destination": arguments.get("destination_query", ""),
            "interchange_stage": "Marathahalli Bridge or Silk Board",
            "connecting_buses": ["335E", "356CW", "500C"],
            "tip": "Transfer at Marathahalli Bridge (East/Central) or Silk Board (South) for citywide connections.",
        }
        return payload, "Transfer via Marathahalli / Silk Board", None, None

    return {"error": f"Unknown tool '{name}'"}, "Unknown tool", None, None


async def run_conductor_agent(
    query: str,
    boarding_stage_id: str = "agara_junction",
    speak_reply: bool = True,
) -> ConductorAgentResponse:
    """Run the Gemini 4 Neon multi-turn tool-calling loop for conductor & passenger ops."""
    settings = get_settings()
    secret_tuple = (settings.gemini_api_key,) if settings.gemini_api_key else ()
    model_id = MODEL_IDS["text_fast_lite"]
    boarding = get_stage(boarding_stage_id)

    log_function_call(
        "run_conductor_agent",
        params={"model": model_id, "query": query, "boarding_stage_id": boarding_stage_id},
        secret_values=secret_tuple,
    )

    route_cfg = get_active_route()
    stages_ref = ", ".join(f"{s.stage_id} ({s.name})" for s in get_all_stages())
    system_instruction = (
        f"You are NammaTicket Conductor Agent on BMTC Route {route_cfg.route_code} ({route_cfg.title}) in Bengaluru. "
        f"Current boarding stage: {boarding.name} (stage_id='{boarding.stage_id}', Stage {boarding.stage_number:02d}).\n"
        f"Valid stage_ids: {stages_ref}.\n"
        "ALWAYS call the appropriate tool(s) to compute split group fares, advance the bus stage, "
        "check live cash pouch / shift ledger, or look up Bengaluru BMTC transfers. "
        "Never invent fare math or cash totals yourself. "
        "Keep your final reply concise (1–2 crisp sentences) so it can be spoken aloud to a busy conductor."
    )

    tool_declarations = [
        types.FunctionDeclaration(
            name=t["name"],
            description=t["description"],
            parameters_json_schema=t["parameters"],
        )
        for t in CONDUCTOR_TOOLS
    ]
    gen_config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[types.Tool(function_declarations=tool_declarations)],
    )

    client = get_genai_client()
    contents: list[Any] = [types.Content(role="user", parts=[types.Part.from_text(text=query)])]
    tool_trace: list[AgentToolTrace] = []
    new_stage_id: str | None = None
    split_plan: SplitTicketPlan | None = None
    response = None

    for _ in range(MAX_AGENT_TOOL_TURNS):
        response = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=model_id,
                contents=contents,
                config=gen_config,
            ),
            timeout=12.0,
        )

        fn_calls = list(getattr(response, "function_calls", None) or [])
        if not fn_calls:
            break

        # Append model turn containing function calls
        candidates = getattr(response, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None):
            contents.append(candidates[0].content)

        response_parts: list[types.Part] = []
        for fc in fn_calls:
            fn_name = str(getattr(fc, "name", ""))
            fn_args = dict(getattr(fc, "args", None) or {})

            t0 = time.perf_counter()
            result_data, summary, updated_stage, plan = _execute_tool(
                name=fn_name,
                arguments=fn_args,
                boarding_stage_id=boarding_stage_id,
            )
            elapsed_ms = max(1, int((time.perf_counter() - t0) * 1000))

            if updated_stage:
                new_stage_id = updated_stage
                boarding_stage_id = updated_stage
            if plan:
                split_plan = plan

            tool_trace.append(
                AgentToolTrace(
                    tool_name=fn_name,
                    arguments=fn_args,
                    result_summary=summary,
                    duration_ms=elapsed_ms,
                )
            )
            response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response={"result": result_data},
                )
            )

        contents.append(types.Content(role="user", parts=response_parts))

    reply_text = (getattr(response, "text", None) or "").strip()
    if not reply_text:
        reply_text = "Action completed. Check the tool trace above."

    log_genai_call(
        operation="models.generate_content.conductor_agent",
        model=model_id,
        params={"query": query, "tools_called": [t.tool_name for t in tool_trace]},
        output={"reply_text": reply_text},
        secret_values=secret_tuple,
    )

    tts_b64: str | None = None
    if speak_reply and reply_text:
        try:
            _, tts_b64 = await synthesize_conductor_speech(reply_text)
        except Exception:
            tts_b64 = None

    return ConductorAgentResponse(
        model=model_id,
        query=query,
        reply_text=reply_text,
        tool_trace=tool_trace,
        new_current_stage_id=new_stage_id,
        split_ticket_plan=split_plan,
        tts_audio_base64=tts_b64 or None,
        tts_mime_type="audio/wav" if tts_b64 else None,
    )
