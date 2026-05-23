"""
Deterministic 2D Euler simulator for GravityProbe.

All units: pixels (position), pixels/step (velocity), pixels/step² (acceleration).
dt = 0.01 seconds. max_steps = 800. No randomness.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Discrete hidden-rule value tables
# ---------------------------------------------------------------------------

GRAVITY_ZONE_VALUES = {
    "reversed": (0.0, +9.8),
    "left":     (-9.8, 0.0),
    "right":    (+9.8, 0.0),
    "zero_g":   (0.0, 0.0),
}

DRAG_ZONE_VALUES = {
    "medium": 0.95,
    "high":   0.88,
}

WIND_ZONE_VALUES = {
    "left":  (-8.0, 0.0),
    "right": (+8.0, 0.0),
    "up":    (0.0, +8.0),
}

SURFACE_RESTITUTION_VALUES = {
    "sticky":  0.05,
    "elastic": 1.00,
}

DEFAULT_GRAVITY     = (0.0, -9.8)
DEFAULT_RESTITUTION = 0.70
DEFAULT_DRAG        = 1.0

DT        = 0.01
MAX_STEPS = 800
STOP_SPEED = 0.5   # units/s threshold for "stopped"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class EventRecord:
    t: float
    event: str
    details: dict = field(default_factory=dict)


@dataclass
class SimResult:
    landing_bin:     Optional[str]  # "bin_left" | "bin_center" | "bin_right" | None
    first_collision: Optional[str]  # wall_id or None
    target_hit:      bool
    final_region:    str            # zone_id or "open"
    escape:          bool
    event_trace:     list           # list of dicts (for API response)
    final_pos:       tuple          # (x, y) at simulation end
    final_vel:       tuple          # (vx, vy) at simulation end
    steps_run:       int


# ---------------------------------------------------------------------------
# Helper: zone / bin / target containment
# ---------------------------------------------------------------------------

def _in_zone(x: float, y: float, zone: dict) -> bool:
    """Object center inside rectangle (inclusive on boundary)."""
    return zone["x1"] <= x <= zone["x2"] and zone["y1"] <= y <= zone["y2"]


def _in_bin(x: float, y: float, b: dict) -> bool:
    return b["x1"] <= x <= b["x2"] and b["y1"] <= y <= b["y2"]


def _dist_to_target(x: float, y: float, tgt: dict) -> float:
    return ((x - tgt["x"]) ** 2 + (y - tgt["y"]) ** 2) ** 0.5


# ---------------------------------------------------------------------------
# Core simulator
# ---------------------------------------------------------------------------

def simulate(
    world: dict,
    hidden_rules: list[dict],
    object_type: str,
    start_x: float,
    start_y: float,
    velocity_x: float,
    velocity_y: float,
) -> SimResult:
    """
    Run one simulation and return a SimResult.

    world        — world config dict (same schema as get_world_layout output)
    hidden_rules — list of active rule dicts (type, zone_id/wall_id, value)
    object_type  — "light" | "medium" | "heavy"
    start_x/y   — initial position
    velocity_x/y — initial velocity (pixels/s)
    """

    w = world["world"]
    W, H = w["width"], w["height"]
    dt = w.get("timestep", DT)
    max_steps = w.get("max_steps", MAX_STEPS)

    # Build rule lookup tables
    gravity_overrides: dict[str, tuple] = {}
    drag_overrides: dict[str, float] = {}
    wind_additions: dict[str, tuple] = {}
    wall_restitution: dict[str, float] = {}

    for rule in hidden_rules:
        rt = rule["type"]
        if rt == "gravity_zone":
            gravity_overrides[rule["zone_id"]] = GRAVITY_ZONE_VALUES[rule["value"]]
        elif rt == "drag_zone":
            drag_overrides[rule["zone_id"]] = DRAG_ZONE_VALUES[rule["value"]]
        elif rt == "wind_zone":
            wind_additions[rule["zone_id"]] = WIND_ZONE_VALUES[rule["value"]]
        elif rt == "surface_restitution":
            wall_restitution[rule["wall_id"]] = SURFACE_RESTITUTION_VALUES[rule["value"]]

    zones   = world.get("zones", [])
    bins    = world.get("bins", [])
    walls   = world.get("walls", [])
    targets = world.get("targets", [])

    # State
    x, y   = float(start_x), float(start_y)
    vx, vy = float(velocity_x), float(velocity_y)

    # Event tracking
    event_trace: list[dict] = []
    in_zones: set[str] = set()
    landing_bin: Optional[str] = None
    first_collision: Optional[str] = None
    target_hit_flag = False
    escape_flag = False

    # Determine initial zone membership
    for zone in zones:
        if _in_zone(x, y, zone):
            in_zones.add(zone["id"])

    t = 0.0
    steps = 0

    while steps < max_steps:
        steps += 1
        t = round(steps * dt, 6)

        # 1. Determine containing zones (object center)
        current_zones = {zone["id"] for zone in zones if _in_zone(x, y, zone)}

        # 2. Net gravity — last gravity_zone in config wins if multiple
        gx, gy = DEFAULT_GRAVITY
        for zone in zones:  # iterate in config order; last override wins
            if zone["id"] in current_zones and zone["id"] in gravity_overrides:
                gx, gy = gravity_overrides[zone["id"]]

        # 3. Net drag — product of all drag multipliers
        drag = DEFAULT_DRAG
        for zid in current_zones:
            if zid in drag_overrides:
                drag *= drag_overrides[zid]

        # 4. Net wind acceleration — sum of all wind forces (wind is acceleration, mass-independent)
        wx_acc, wy_acc = 0.0, 0.0
        for zid in current_zones:
            if zid in wind_additions:
                wx_acc += wind_additions[zid][0]
                wy_acc += wind_additions[zid][1]

        # 5. Update velocity (gravity + wind as accelerations)
        vx += (gx + wx_acc) * dt
        vy += (gy + wy_acc) * dt

        # 6. Apply drag
        vx *= drag
        vy *= drag

        # 7. Update position
        x += vx * dt
        y += vy * dt

        # 8. Zone enter/exit events
        new_zones = {zone["id"] for zone in zones if _in_zone(x, y, zone)}
        for zid in new_zones - in_zones:
            event_trace.append({"t": t, "event": "zone_enter", "zone": zid})
        for zid in in_zones - new_zones:
            event_trace.append({"t": t, "event": "zone_exit", "zone": zid})
        in_zones = new_zones

        # 9. Target hit
        if not target_hit_flag:
            for tgt in targets:
                if _dist_to_target(x, y, tgt) <= tgt["radius"]:
                    target_hit_flag = True
                    event_trace.append({"t": t, "event": "target_hit", "target": tgt["id"]})

        # 10. Wall collisions (check after position update)
        # Walls: left (x=0), right (x=W), bottom (y=0), top (y=H)
        # We check each wall that has a segment covering the object's coordinate
        collided = False
        for wall in walls:
            hit = False
            wall_id = wall["id"]

            if "x" in wall:
                wx = wall["x"]
                y1 = wall.get("y1", 0)
                y2 = wall.get("y2", H)
                if y1 <= y <= y2:
                    rest = wall_restitution.get(wall_id, DEFAULT_RESTITUTION)
                    if wx == 0 and x <= 0:
                        x = 0.0
                        vx = abs(vx) * rest
                        hit = True
                    elif wx == W and x >= W:
                        x = float(W)
                        vx = -abs(vx) * rest
                        hit = True
            elif "y" in wall:
                wy = wall["y"]
                x1 = wall.get("x1", 0)
                x2 = wall.get("x2", W)
                if x1 <= x <= x2:
                    rest = wall_restitution.get(wall_id, DEFAULT_RESTITUTION)
                    if wy == 0 and y <= 0:
                        y = 0.0
                        vy = abs(vy) * rest
                        hit = True
                    elif wy == H and y >= H:
                        y = float(H)
                        vy = -abs(vy) * rest
                        hit = True

            if hit and not collided:
                collided = True
                if first_collision is None:
                    first_collision = wall_id
                event_trace.append({"t": t, "event": "wall_hit", "wall": wall_id})

        # 11. Bin check (object lands in bin — y near bottom)
        if landing_bin is None:
            for b in bins:
                if _in_bin(x, y, b):
                    landing_bin = b["id"]
                    event_trace.append({"t": t, "event": "bin_land", "bin": landing_bin})
                    break

        # 12. Escape check (object exits world without bin)
        if x < 0 or x > W or y < 0 or y > H:
            escape_flag = True
            event_trace.append({"t": t, "event": "escape"})
            break

        # 13. Stop condition
        speed = (vx ** 2 + vy ** 2) ** 0.5
        touching_surface = (y <= 0 or y >= H or x <= 0 or x >= W)
        if speed < STOP_SPEED and touching_surface:
            event_trace.append({"t": t, "event": "stop"})
            break

        # 14. Bin stop (once landed in bin and slow enough)
        if landing_bin is not None:
            if speed < STOP_SPEED:
                event_trace.append({"t": t, "event": "stop"})
                break

    # Final region
    final_region = "open"
    for zone in zones:
        if _in_zone(x, y, zone):
            final_region = zone["id"]
            break  # first zone in config that contains the object

    return SimResult(
        landing_bin=landing_bin,
        first_collision=first_collision,
        target_hit=target_hit_flag,
        final_region=final_region,
        escape=escape_flag,
        event_trace=event_trace,
        final_pos=(x, y),
        final_vel=(vx, vy),
        steps_run=steps,
    )


def sim_result_to_fields(result: SimResult) -> dict:
    """Extract the 5 scored event fields from a SimResult."""
    return {
        "landing_bin":     result.landing_bin,
        "first_collision": result.first_collision,
        "target_hit":      result.target_hit,
        "final_region":    result.final_region,
        "escape":          result.escape,
    }


def simulate_fields(
    world: dict,
    hidden_rules: list[dict],
    object_type: str,
    start_x: float,
    start_y: float,
    velocity_x: float,
    velocity_y: float,
) -> dict:
    """Convenience wrapper returning only the 5 event fields."""
    return sim_result_to_fields(
        simulate(world, hidden_rules, object_type, start_x, start_y, velocity_x, velocity_y)
    )


# ---------------------------------------------------------------------------
# Quick determinism / sanity test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json

    WORLD = {
        "world": {"width": 600, "height": 500, "default_gravity": [0, -9.8],
                  "default_restitution": 0.70, "timestep": 0.01, "max_steps": 800},
        "object_types": {
            "light":  {"mass": 1.0, "radius": 8},
            "medium": {"mass": 3.0, "radius": 10},
            "heavy":  {"mass": 8.0, "radius": 13},
        },
        "walls": [
            {"id": "wall_left",   "x": 0,   "y1": 0,   "y2": 500},
            {"id": "wall_right",  "x": 600, "y1": 0,   "y2": 500},
            {"id": "wall_top",    "y": 500, "x1": 0,   "x2": 600},
            {"id": "wall_bottom", "y": 0,   "x1": 0,   "x2": 600},
        ],
        "zones": [
            {"id": "zone_A", "x1": 50,  "y1": 300, "x2": 250, "y2": 490},
            {"id": "zone_B", "x1": 350, "y1": 200, "x2": 550, "y2": 420},
        ],
        "bins": [
            {"id": "bin_left",   "x1": 0,   "x2": 200, "y1": 0, "y2": 15},
            {"id": "bin_center", "x1": 200, "x2": 400, "y1": 0, "y2": 15},
            {"id": "bin_right",  "x1": 400, "x2": 600, "y1": 0, "y2": 15},
        ],
        "targets": [
            {"id": "target_A", "x": 300, "y": 250, "radius": 25},
        ],
    }

    # No hidden rules — ball drops under normal gravity
    r1 = simulate(WORLD, [], "medium", 300, 400, 0, 0)
    print("Test 1 (no rules, drop from center):")
    print(f"  landing_bin={r1.landing_bin}, escape={r1.escape}, final_region={r1.final_region}")
    print(f"  first_collision={r1.first_collision}, target_hit={r1.target_hit}")

    # Reversed gravity — ball should rise and hit ceiling
    r2 = simulate(WORLD, [{"type": "gravity_zone", "zone_id": "zone_A", "value": "reversed"}],
                  "medium", 150, 400, 0, 0)
    print("\nTest 2 (reversed gravity in zone_A, start inside zone_A):")
    print(f"  landing_bin={r2.landing_bin}, escape={r2.escape}, final_region={r2.final_region}")
    print(f"  first_collision={r2.first_collision}, target_hit={r2.target_hit}")

    # Determinism check
    r3 = simulate(WORLD, [], "medium", 300, 400, 0, 0)
    assert r1.landing_bin == r3.landing_bin
    assert r1.event_trace == r3.event_trace
    print("\nDeterminism check passed.")

    # dt stability check (simulate_fields with dt=0.005 vs 0.01)
    import copy
    world_fine = copy.deepcopy(WORLD)
    world_fine["world"]["timestep"] = 0.005
    world_fine["world"]["max_steps"] = 1600
    f1 = simulate_fields(WORLD, [], "medium", 300, 400, 0, 0)
    f2 = simulate_fields(world_fine, [], "medium", 300, 400, 0, 0)
    print(f"\ndt stability: dt=0.01 fields={f1}")
    print(f"              dt=0.005 fields={f2}")
    print(f"  Match: {f1 == f2}")
