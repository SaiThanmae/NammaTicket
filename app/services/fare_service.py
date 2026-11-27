"""BMTC multi-route fare matrix (500D, 335E, KIA-7A), change calculator, and shift ledger.

Feature & Use Cases:
- Supports 3 live Bengaluru BMTC routes:
  - `500D`: Silk Board -> Hebbal (Outer Ring Road Express, Non-AC, Shakti eligible).
  - `335E`: Majestic -> Kadugodi (City to ITPL Express, Non-AC, Shakti eligible).
  - `KIA-7A`: HSR Layout -> Kempegowda Airport (Vayu Vajra AC Volvo, Shakti NOT eligible).
- Computes deterministic stage-based fares, distance, and cash return change so
  no LLM ever performs financial arithmetic.
- Tracks issued/voided tickets and stage-wise boarding counts in `ShiftLedger`.
"""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.core.logging_utils import log_function_call


class RouteStage(BaseModel):
    """Single stage stop along a BMTC bus route."""

    stage_id: str
    stage_number: int
    name: str
    aliases: list[str] = Field(default_factory=list)
    distance_km: float
    landmark: str


class BusRouteConfig(BaseModel):
    """Configuration and stage catalog for a BMTC route."""

    route_code: str
    title: str
    subtitle: str
    trip_code: str
    bus_tier: Literal["ordinary_express", "vajra_ac"] = "ordinary_express"
    shakti_eligible: bool = True
    default_boarding_stage_id: str
    default_destination_stage_id: str
    stages: list[RouteStage]


class RouteMeta(BaseModel):
    """Compact route metadata for the UI route switcher."""

    route_code: str
    title: str
    subtitle: str
    trip_code: str
    bus_tier: Literal["ordinary_express", "vajra_ac"]
    shakti_eligible: bool
    stage_count: int
    default_boarding_stage_id: str
    default_destination_stage_id: str


class FareBreakdown(BaseModel):
    """Deterministic fare calculation for a ticket draft."""

    route_code: str = "500D"
    boarding_stage: RouteStage
    destination_stage: RouteStage
    stages_traveled: int
    distance_km: float
    adult_count: int
    adult_unit_fare: int
    child_count: int
    child_unit_fare: int
    shakti_pass_count: int
    shakti_eligible: bool = True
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
    bus_tier: Literal["ordinary_express", "vajra_ac"] = "ordinary_express"
    shakti_eligible: bool = True
    pos_id: str = "BMTC POS #412"
    trip_code: str = "R-335E"
    tickets_issued: int
    cash_collected: int
    upi_collected: int
    shakti_passes: int


ROUTE_500D_STAGES: list[RouteStage] = [
    RouteStage(stage_id="silk_board", stage_number=1, name="Silk Board", aliases=["silk board", "silkboard"], distance_km=0.0, landmark="Central Silk Board Flyover"),
    RouteStage(stage_id="hsr_layout", stage_number=2, name="HSR Layout", aliases=["hsr", "hsr layout", "bda complex"], distance_km=2.1, landmark="HSR Sector 2 / BDA Complex"),
    RouteStage(stage_id="agara_junction", stage_number=3, name="Agara Junction", aliases=["agara", "agara junction", "agara lake"], distance_km=3.8, landmark="Agara Flyover Junction"),
    RouteStage(stage_id="iblur", stage_number=4, name="Iblur", aliases=["iblur", "iblur junction", "sarjapur junction"], distance_km=5.2, landmark="Iblur Outer Ring Road"),
    RouteStage(stage_id="bellandur", stage_number=5, name="Bellandur", aliases=["bellandur", "bellandur gate", "central mall"], distance_km=7.4, landmark="Bellandur Gate / Central"),
    RouteStage(stage_id="ecospace", stage_number=6, name="Ecospace", aliases=["ecospace", "rmz ecospace", "devarabeesanahalli"], distance_km=8.9, landmark="RMZ Ecospace Tech Park"),
    RouteStage(stage_id="kadubeesanahalli", stage_number=7, name="Kadubeesanahalli", aliases=["kadubeesanahalli", "jp morgan"], distance_km=10.3, landmark="Kadubeesanahalli Flyover"),
    RouteStage(stage_id="marathahalli_bridge", stage_number=8, name="Marathahalli Bridge", aliases=["marathahalli", "marathahalli bridge", "multiplex"], distance_km=11.2, landmark="Next stop after Kadubeesanahalli"),
    RouteStage(stage_id="spice_garden", stage_number=9, name="Spice Garden", aliases=["spice garden", "marathahalli spice garden", "kundalahalli gate"], distance_km=12.8, landmark="Near Kundalahalli Gate"),
    RouteStage(stage_id="mahadevapura", stage_number=10, name="Mahadevapura", aliases=["mahadevapura", "phoenix", "bagmane"], distance_km=15.4, landmark="More Megastore / EMC"),
    RouteStage(stage_id="kr_puram", stage_number=11, name="KR Puram", aliases=["kr puram", "tin factory", "hanging bridge"], distance_km=18.2, landmark="KR Puram Railway Station"),
    RouteStage(stage_id="hebbal", stage_number=12, name="Hebbal", aliases=["hebbal", "hebbal flyover", "manyata"], distance_km=24.6, landmark="Hebbal Ring Road Terminal"),
]

ROUTE_335E_STAGES: list[RouteStage] = [
    RouteStage(stage_id="majestic", stage_number=1, name="Majestic", aliases=["majestic", "kbs", "kempegowda bus station"], distance_km=0.0, landmark="Kempegowda Bus Station Platform 12"),
    RouteStage(stage_id="corporation", stage_number=2, name="Corporation", aliases=["corporation", "hudson circle"], distance_km=2.4, landmark="BBMP Head Office Circle"),
    RouteStage(stage_id="richmond_circle", stage_number=3, name="Richmond Circle", aliases=["richmond", "richmond circle", "shanthinagar"], distance_km=4.1, landmark="Richmond Flyover"),
    RouteStage(stage_id="domlur", stage_number=4, name="Domlur", aliases=["domlur", "domlur flyover", "indiranagar"], distance_km=8.2, landmark="Domlur TTMC / Inner Ring Rd"),
    RouteStage(stage_id="hal_gate", stage_number=5, name="HAL Main Gate", aliases=["hal", "hal gate", "old airport road"], distance_km=11.0, landmark="HAL Heritage Centre"),
    RouteStage(stage_id="marathahalli_335", stage_number=6, name="Marathahalli", aliases=["marathahalli", "marathahalli bridge"], distance_km=14.1, landmark="Marathahalli Junction"),
    RouteStage(stage_id="kundalahalli_gate", stage_number=7, name="Kundalahalli Gate", aliases=["kundalahalli", "kundalahalli gate", "brookefield"], distance_km=16.5, landmark="Brookefield / AECS Layout"),
    RouteStage(stage_id="itpl", stage_number=8, name="ITPL", aliases=["itpl", "whitefield", "international tech park"], distance_km=19.8, landmark="ITPB Main Gate"),
    RouteStage(stage_id="hope_farm", stage_number=9, name="Hope Farm", aliases=["hope farm", "hopefarm", "channasandra"], distance_km=22.0, landmark="Hope Farm Circle"),
    RouteStage(stage_id="kadugodi", stage_number=10, name="Kadugodi", aliases=["kadugodi", "kadugodi bus stand", "whitefield metro"], distance_km=24.2, landmark="Kadugodi Tree Park Terminal"),
]

ROUTE_KIA7A_STAGES: list[RouteStage] = [
    RouteStage(stage_id="hsr_bda", stage_number=1, name="HSR BDA Complex", aliases=["hsr", "hsr bda", "hsr layout"], distance_km=0.0, landmark="HSR Sector 2 Vajra Bay"),
    RouteStage(stage_id="agara_kia", stage_number=2, name="Agara Junction", aliases=["agara", "agara junction"], distance_km=2.0, landmark="Agara ORR Pickup"),
    RouteStage(stage_id="bellandur_kia", stage_number=3, name="Bellandur", aliases=["bellandur", "ecospace"], distance_km=5.8, landmark="Bellandur Gate AC Stop"),
    RouteStage(stage_id="marathahalli_kia", stage_number=4, name="Marathahalli", aliases=["marathahalli", "marathahalli bridge"], distance_km=9.6, landmark="Marathahalli ORR"),
    RouteStage(stage_id="hebbal_kia", stage_number=5, name="Hebbal", aliases=["hebbal", "esteems mall", "manyata"], distance_km=22.4, landmark="Hebbal Flyover Airport Bay"),
    RouteStage(stage_id="yelahanka", stage_number=6, name="Yelahanka", aliases=["yelahanka", "kogilu cross", "byatarayanapura"], distance_km=29.5, landmark="Kogilu Cross / Yelahanka"),
    RouteStage(stage_id="trumpet_flyover", stage_number=7, name="Trumpet Flyover", aliases=["trumpet", "sadahalli", "toll gate"], distance_km=41.0, landmark="Sadahalli Toll / Trumpet"),
    RouteStage(stage_id="kia_airport", stage_number=8, name="Kempegowda Airport", aliases=["airport", "kia", "terminal 1", "terminal 2", "t1", "t2"], distance_km=48.5, landmark="KIA Terminal 1 & Terminal 2"),
]

ROUTES_CATALOG: dict[str, BusRouteConfig] = {
    "500D": BusRouteConfig(
        route_code="500D",
        title="Silk Board → Hebbal",
        subtitle="Outer Ring Road Express",
        trip_code="R-500D",
        bus_tier="ordinary_express",
        shakti_eligible=True,
        default_boarding_stage_id="agara_junction",
        default_destination_stage_id="marathahalli_bridge",
        stages=ROUTE_500D_STAGES,
    ),
    "335E": BusRouteConfig(
        route_code="335E",
        title="Majestic → Kadugodi",
        subtitle="City – HAL – ITPL Express",
        trip_code="R-335E",
        bus_tier="ordinary_express",
        shakti_eligible=True,
        default_boarding_stage_id="domlur",
        default_destination_stage_id="itpl",
        stages=ROUTE_335E_STAGES,
    ),
    "KIA-7A": BusRouteConfig(
        route_code="KIA-7A",
        title="HSR Layout → Airport",
        subtitle="Vayu Vajra AC Volvo (Non-Shakti)",
        trip_code="V-KIA7A",
        bus_tier="vajra_ac",
        shakti_eligible=False,
        default_boarding_stage_id="hsr_bda",
        default_destination_stage_id="kia_airport",
        stages=ROUTE_KIA7A_STAGES,
    ),
}

_STAGE_TO_ROUTE: dict[str, tuple[BusRouteConfig, RouteStage]] = {
    stage.stage_id: (route, stage)
    for route in ROUTES_CATALOG.values()
    for stage in route.stages
}


def _stage_adult_fare(stages_traveled: int, bus_tier: Literal["ordinary_express", "vajra_ac"]) -> int:
    """Compute BMTC adult fare in INR from stage count and bus tier."""
    if bus_tier == "vajra_ac":
        # Vayu Vajra AC airport corridor slab
        if stages_traveled <= 1:
            return 60
        if stages_traveled <= 2:
            return 100
        if stages_traveled <= 4:
            return 170
        if stages_traveled <= 6:
            return 230
        return 270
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


def list_routes() -> list[RouteMeta]:
    """Return compact metadata for all supported BMTC routes."""
    return [
        RouteMeta(
            route_code=r.route_code,
            title=r.title,
            subtitle=r.subtitle,
            trip_code=r.trip_code,
            bus_tier=r.bus_tier,
            shakti_eligible=r.shakti_eligible,
            stage_count=len(r.stages),
            default_boarding_stage_id=r.default_boarding_stage_id,
            default_destination_stage_id=r.default_destination_stage_id,
        )
        for r in ROUTES_CATALOG.values()
    ]


def get_route_config(route_code: str) -> BusRouteConfig:
    """Return BusRouteConfig for a route_code or raise KeyError."""
    code = route_code.upper().strip()
    if code not in ROUTES_CATALOG:
        raise KeyError(f"Unknown route_code '{route_code}'. Valid: {list(ROUTES_CATALOG)}")
    return ROUTES_CATALOG[code]


def get_active_route() -> BusRouteConfig:
    """Return the currently active BMTC route from shift_ledger."""
    return ROUTES_CATALOG[shift_ledger.active_route_code]


def get_all_stages(route_code: str | None = None) -> list[RouteStage]:
    """Return ordered stages for route_code (or active route if omitted)."""
    cfg = get_route_config(route_code) if route_code else get_active_route()
    return cfg.stages


def get_stage(stage_id: str) -> RouteStage:
    """Lookup any stage across all BMTC routes by its canonical stage_id."""
    if stage_id not in _STAGE_TO_ROUTE:
        raise KeyError(f"Unknown stage_id '{stage_id}'.")
    return _STAGE_TO_ROUTE[stage_id][1]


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
    if boarding_stage_id not in _STAGE_TO_ROUTE:
        raise KeyError(f"Unknown boarding_stage_id '{boarding_stage_id}'.")
    if destination_stage_id not in _STAGE_TO_ROUTE:
        raise KeyError(f"Unknown destination_stage_id '{destination_stage_id}'.")

    route_cfg, boarding = _STAGE_TO_ROUTE[boarding_stage_id]
    _, destination = _STAGE_TO_ROUTE[destination_stage_id]

    # Enforce real Karnataka BMTC rule: Shakti free pass is not valid on AC Vayu Vajra buses
    effective_shakti = shakti_pass_count if route_cfg.shakti_eligible else 0
    effective_adults = adult_count + (shakti_pass_count if not route_cfg.shakti_eligible else 0)

    stages_traveled = max(1, abs(destination.stage_number - boarding.stage_number))
    distance_km = round(max(1.2, abs(destination.distance_km - boarding.distance_km)), 1)

    adult_unit = _stage_adult_fare(stages_traveled, route_cfg.bus_tier)
    child_unit = _stage_child_fare(adult_unit)
    total_fare = (effective_adults * adult_unit) + (child_count * child_unit)

    change_due: int | None = None
    if payment_method == "cash" and cash_tendered is not None:
        change_due = max(0, cash_tendered - total_fare)

    return FareBreakdown(
        route_code=route_cfg.route_code,
        boarding_stage=boarding,
        destination_stage=destination,
        stages_traveled=stages_traveled,
        distance_km=distance_km,
        adult_count=effective_adults,
        adult_unit_fare=adult_unit,
        child_count=child_count,
        child_unit_fare=child_unit,
        shakti_pass_count=effective_shakti,
        shakti_eligible=route_cfg.shakti_eligible,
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
        if stage_id in seen or stage_id not in _STAGE_TO_ROUTE:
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
    """In-memory shift ticket ledger tracking live conductor totals and active route."""

    def __init__(self) -> None:
        """Initialize the shift ledger with realistic baseline shift data."""
        self.active_route_code: str = "500D"
        self._base_tickets = 39
        self._base_cash = 1240
        self._base_upi = 0
        self._base_shakti = 13
        self._next_number = 9843
        self._boardings_by_stage: dict[str, int] = {
            "silk_board": 14,
            "hsr_layout": 11,
            "agara_junction": 9,
            "domlur": 6,
            "hsr_bda": 5,
        }
        self._tickets: list[IssuedTicket] = [
            IssuedTicket(
                ticket_id="#BMTC-9842",
                issued_at="10:42 AM",
                route_code="500D",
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
                route_code="500D",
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
                route_code="500D",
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

    def set_active_route(self, route_code: str) -> BusRouteConfig:
        """Switch the active BMTC route for the handheld cockpit."""
        cfg = get_route_config(route_code)
        self.active_route_code = cfg.route_code
        log_function_call("ShiftLedger.set_active_route", params={"route_code": cfg.route_code})
        return cfg

    def boardings_map(self) -> dict[str, int]:
        """Return live passenger boarding counts keyed by stage_id."""
        return dict(self._boardings_by_stage)

    def list_recent(self, limit: int = 12) -> list[IssuedTicket]:
        """Return the most recently issued tickets (newest first)."""
        return self._tickets[:limit]

    def summary(self) -> ShiftSummary:
        """Compute live shift counters combining baseline + newly issued tickets."""
        cfg = ROUTES_CATALOG[self.active_route_code]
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
            route_code=cfg.route_code,
            route_title=cfg.title,
            route_subtitle=cfg.subtitle,
            bus_tier=cfg.bus_tier,
            shakti_eligible=cfg.shakti_eligible,
            trip_code=cfg.trip_code,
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
            route_code=fare.route_code,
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
        pax_total = fare.adult_count + fare.child_count + fare.shakti_pass_count
        sid = fare.boarding_stage.stage_id
        self._boardings_by_stage[sid] = self._boardings_by_stage.get(sid, 0) + max(1, pax_total)
        log_function_call(
            "ShiftLedger.issue",
            params={"ticket_id": ticket_id, "route_code": fare.route_code, "total_fare": fare.total_fare},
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
