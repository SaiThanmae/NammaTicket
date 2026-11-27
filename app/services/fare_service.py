"""BMTC Route 500D fare matrix, change calculator, and shift ticket ledger.

Feature & Use Cases:
- Stores the official-style BMTC 500D (Silk Board -> Hebbal) stage list and
  deterministic stage-based fare rules (Adult, Child/Half, Shakti Free Pass).
- Guarantees financial math (stage distance, total collectible, cash return
  change) is computed deterministically rather than by an LLM.
- Tracks issued and voided tickets in an in-memory shift ledger for the live
  conductor cockpit and audit sheet.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.core.logging_utils import log_function_call


class RouteStage(BaseModel):
    """Single stage stop along BMTC Route 500D."""

    stage_id: str
    stage_number: int
    name: str
    aliases: list[str] = Field(default_factory=list)
    distance_km: float
    landmark: str


class FareBreakdown(BaseModel):
    """Deterministic fare calculation for a ticket draft."""

    boarding_stage: RouteStage
    destination_stage: RouteStage
    stages_traveled: int
    distance_km: float
    adult_count: int
    adult_unit_fare: int
    child_count: int
    child_unit_fare: int
    shakti_pass_count: int
    total_fare: int
    payment_method: Literal["cash", "upi"] = "cash"
    cash_tendered: int | None = None
    change_due: int | None = None


class DisambiguationOption(BaseModel):
    """Candidate destination stop shown in the Voice Disambiguation Sheet."""

    stage_id: str
    stage_number: int
    name: str
    landmark: str
    distance_km: float
    adult_unit_fare: int
    child_unit_fare: int
    estimated_total: int


class IssuedTicket(BaseModel):
    """Finalized ticket record stored in the conductor shift ledger."""

    ticket_id: str
    issued_at: str
    route_code: str = "500D"
    boarding_name: str
    destination_name: str
    stages_traveled: int
    adult_count: int
    child_count: int
    shakti_pass_count: int
    total_fare: int
    payment_method: Literal["cash", "upi"] = "cash"
    cash_tendered: int | None = None
    change_due: int | None = None
    voided: bool = False
    confidence_pct: int = 96


class ShiftSummary(BaseModel):
    """Live conductor shift totals displayed in the Shift Pulse Strip."""

    route_code: str = "500D"
    route_title: str = "Silk Board → Hebbal"
    route_subtitle: str = "Outer Ring Road Express"
    pos_id: str = "BMTC POS #412"
    trip_code: str = "R-335E"
    tickets_issued: int
    cash_collected: int
    upi_collected: int
    shakti_passes: int


ROUTE_500D_STAGES: list[RouteStage] = [
    RouteStage(
        stage_id="silk_board",
        stage_number=1,
        name="Silk Board",
        aliases=["silk board", "silkboard", "central silk board"],
        distance_km=0.0,
        landmark="Central Silk Board Flyover",
    ),
    RouteStage(
        stage_id="hsr_layout",
        stage_number=2,
        name="HSR Layout",
        aliases=["hsr", "hsr layout", "hsr bda", "bda complex"],
        distance_km=2.1,
        landmark="HSR Sector 2 / BDA Complex",
    ),
    RouteStage(
        stage_id="agara_junction",
        stage_number=3,
        name="Agara Junction",
        aliases=["agara", "agara junction", "agara lake"],
        distance_km=3.8,
        landmark="Agara Flyover Junction",
    ),
    RouteStage(
        stage_id="iblur",
        stage_number=4,
        name="Iblur",
        aliases=["iblur", "iblur junction", "sarjapur junction"],
        distance_km=5.2,
        landmark="Iblur Outer Ring Road",
    ),
    RouteStage(
        stage_id="bellandur",
        stage_number=5,
        name="Bellandur",
        aliases=["bellandur", "bellandur gate", "central mall"],
        distance_km=7.4,
        landmark="Bellandur Gate / Central",
    ),
    RouteStage(
        stage_id="ecospace",
        stage_number=6,
        name="Ecospace",
        aliases=["ecospace", "rmz ecospace", "devarabeesanahalli"],
        distance_km=8.9,
        landmark="RMZ Ecospace Tech Park",
    ),
    RouteStage(
        stage_id="kadubeesanahalli",
        stage_number=7,
        name="Kadubeesanahalli",
        aliases=["kadubeesanahalli", "kadubeesanahalli flyover", "jp morgan"],
        distance_km=10.3,
        landmark="Kadubeesanahalli Flyover",
    ),
    RouteStage(
        stage_id="marathahalli_bridge",
        stage_number=8,
        name="Marathahalli Bridge",
        aliases=["marathahalli", "marathahalli bridge", "multiplex", "kalamandir"],
        distance_km=11.2,
        landmark="Next stop after Kadubeesanahalli",
    ),
    RouteStage(
        stage_id="spice_garden",
        stage_number=9,
        name="Spice Garden",
        aliases=["spice garden", "marathahalli spice garden", "kundalahalli gate"],
        distance_km=12.8,
        landmark="Near Kundalahalli Gate",
    ),
    RouteStage(
        stage_id="mahadevapura",
        stage_number=10,
        name="Mahadevapura",
        aliases=["mahadevapura", "phoenix", "bagmane"],
        distance_km=15.4,
        landmark="More Megastore / EMC",
    ),
    RouteStage(
        stage_id="kr_puram",
        stage_number=11,
        name="KR Puram",
        aliases=["kr puram", "tin factory", "hanging bridge"],
        distance_km=18.2,
        landmark="KR Puram Railway Station",
    ),
    RouteStage(
        stage_id="hebbal",
        stage_number=12,
        name="Hebbal",
        aliases=["hebbal", "hebbal flyover", "manyata"],
        distance_km=24.6,
        landmark="Hebbal Ring Road Terminal",
    ),
]

_STAGE_BY_ID: dict[str, RouteStage] = {s.stage_id: s for s in ROUTE_500D_STAGES}


def _stage_adult_fare(stages_traveled: int) -> int:
    """Compute BMTC ordinary/express adult fare in INR from stage count."""
    if stages_traveled <= 1:
        return 10
    if stages_traveled <= 2:
        return 15
    if stages_traveled <= 5:
        return 20
    if stages_traveled <= 7:
        return 25
    return 30


def _stage_child_fare(adult_fare: int) -> int:
    """Compute BMTC half/child ticket fare (rounded up to nearest ₹5)."""
    raw = (adult_fare + 1) // 2
    return ((raw + 4) // 5) * 5


def get_all_stages() -> list[RouteStage]:
    """Return ordered list of BMTC 500D stages."""
    return ROUTE_500D_STAGES


def get_stage(stage_id: str) -> RouteStage:
    """Lookup a stage by its canonical stage_id, raising KeyError if unknown."""
    if stage_id not in _STAGE_BY_ID:
        raise KeyError(f"Unknown stage_id '{stage_id}'.")
    return _STAGE_BY_ID[stage_id]


def calculate_fare(
    boarding_stage_id: str,
    destination_stage_id: str,
    adult_count: int = 1,
    child_count: int = 0,
    shakti_pass_count: int = 0,
    payment_method: Literal["cash", "upi"] = "cash",
    cash_tendered: int | None = None,
) -> FareBreakdown:
    """Deterministically calculate BMTC fare, stage distance, and cash return change."""
    log_function_call(
        "calculate_fare",
        params={
            "boarding_stage_id": boarding_stage_id,
            "destination_stage_id": destination_stage_id,
            "adult_count": adult_count,
            "child_count": child_count,
            "shakti_pass_count": shakti_pass_count,
            "payment_method": payment_method,
            "cash_tendered": cash_tendered,
        },
    )
    boarding = get_stage(boarding_stage_id)
    destination = get_stage(destination_stage_id)

    stages_traveled = max(1, abs(destination.stage_number - boarding.stage_number))
    distance_km = round(max(1.2, abs(destination.distance_km - boarding.distance_km)), 1)

    adult_unit = _stage_adult_fare(stages_traveled)
    child_unit = _stage_child_fare(adult_unit)
    total_fare = (adult_count * adult_unit) + (child_count * child_unit)

    change_due: int | None = None
    if payment_method == "cash" and cash_tendered is not None:
        change_due = max(0, cash_tendered - total_fare)

    return FareBreakdown(
        boarding_stage=boarding,
        destination_stage=destination,
        stages_traveled=stages_traveled,
        distance_km=distance_km,
        adult_count=adult_count,
        adult_unit_fare=adult_unit,
        child_count=child_count,
        child_unit_fare=child_unit,
        shakti_pass_count=shakti_pass_count,
        total_fare=total_fare,
        payment_method=payment_method,
        cash_tendered=cash_tendered,
        change_due=change_due,
    )


def build_disambiguation_options(
    boarding_stage_id: str,
    candidate_stage_ids: list[str],
    adult_count: int,
    child_count: int,
) -> list[DisambiguationOption]:
    """Build fare-enriched stop options for the Voice Disambiguation Sheet."""
    options: list[DisambiguationOption] = []
    seen: set[str] = set()
    for stage_id in candidate_stage_ids:
        if stage_id in seen or stage_id not in _STAGE_BY_ID:
            continue
        seen.add(stage_id)
        fare = calculate_fare(
            boarding_stage_id=boarding_stage_id,
            destination_stage_id=stage_id,
            adult_count=adult_count,
            child_count=child_count,
        )
        stage = fare.destination_stage
        options.append(
            DisambiguationOption(
                stage_id=stage.stage_id,
                stage_number=stage.stage_number,
                name=stage.name,
                landmark=stage.landmark,
                distance_km=stage.distance_km,
                adult_unit_fare=fare.adult_unit_fare,
                child_unit_fare=fare.child_unit_fare,
                estimated_total=fare.total_fare,
            )
        )
    return options


class ShiftLedger:
    """In-memory shift ticket ledger tracking live conductor totals."""

    def __init__(self) -> None:
        """Initialize the shift ledger with realistic baseline shift data."""
        self._base_tickets = 39
        self._base_cash = 1240
        self._base_upi = 0
        self._base_shakti = 13
        self._next_number = 9843
        self._tickets: list[IssuedTicket] = [
            IssuedTicket(
                ticket_id="#BMTC-9842",
                issued_at="10:42 AM",
                boarding_name="Silk Board",
                destination_name="Marathahalli Bridge",
                stages_traveled=7,
                adult_count=2,
                child_count=0,
                shakti_pass_count=0,
                total_fare=40,
                payment_method="cash",
                cash_tendered=100,
                change_due=60,
                confidence_pct=96,
            ),
            IssuedTicket(
                ticket_id="#BMTC-9841",
                issued_at="10:39 AM",
                boarding_name="HSR Layout",
                destination_name="Bellandur",
                stages_traveled=3,
                adult_count=0,
                child_count=0,
                shakti_pass_count=1,
                total_fare=0,
                payment_method="cash",
                confidence_pct=98,
            ),
            IssuedTicket(
                ticket_id="#BMTC-9840",
                issued_at="10:36 AM",
                boarding_name="Agara Junction",
                destination_name="Marathahalli Bridge",
                stages_traveled=5,
                adult_count=1,
                child_count=1,
                shakti_pass_count=0,
                total_fare=30,
                payment_method="upi",
                confidence_pct=94,
            ),
        ]

    def list_recent(self, limit: int = 10) -> list[IssuedTicket]:
        """Return the most recently issued tickets (newest first)."""
        return self._tickets[:limit]

    def summary(self) -> ShiftSummary:
        """Compute live shift counters combining baseline + newly issued tickets."""
        active = [t for t in self._tickets if not t.voided]
        tickets_issued = self._base_tickets + len(active)
        cash_collected = self._base_cash + sum(
            t.total_fare for t in active if t.payment_method == "cash"
        )
        upi_collected = self._base_upi + sum(
            t.total_fare for t in active if t.payment_method == "upi"
        )
        shakti_passes = self._base_shakti + sum(t.shakti_pass_count for t in active)
        return ShiftSummary(
            tickets_issued=tickets_issued,
            cash_collected=cash_collected,
            upi_collected=upi_collected,
            shakti_passes=shakti_passes,
        )

    def issue(self, fare: FareBreakdown, confidence_pct: int = 96) -> IssuedTicket:
        """Record a conductor-confirmed ticket into the live ledger."""
        ticket_id = f"#BMTC-{self._next_number}"
        self._next_number += 1
        ticket = IssuedTicket(
            ticket_id=ticket_id,
            issued_at=datetime.now().strftime("%I:%M %p").lstrip("0"),
            boarding_name=fare.boarding_stage.name,
            destination_name=fare.destination_stage.name,
            stages_traveled=fare.stages_traveled,
            adult_count=fare.adult_count,
            child_count=fare.child_count,
            shakti_pass_count=fare.shakti_pass_count,
            total_fare=fare.total_fare,
            payment_method=fare.payment_method,
            cash_tendered=fare.cash_tendered,
            change_due=fare.change_due,
            confidence_pct=confidence_pct,
        )
        self._tickets.insert(0, ticket)
        log_function_call(
            "ShiftLedger.issue",
            params={"ticket_id": ticket_id, "total_fare": fare.total_fare},
        )
        return ticket

    def void(self, ticket_id: str) -> IssuedTicket:
        """Mark an issued ticket as voided so shift totals adjust immediately."""
        normalized = ticket_id if ticket_id.startswith("#") else f"#{ticket_id}"
        for ticket in self._tickets:
            if ticket.ticket_id == normalized:
                ticket.voided = True
                log_function_call("ShiftLedger.void", params={"ticket_id": normalized})
                return ticket
        raise KeyError(f"Ticket '{normalized}' not found.")


shift_ledger = ShiftLedger()
