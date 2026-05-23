"""
World config and hidden rule sampler for GravityProbe.

Generates deterministic world configs (fixed structure) and samples hidden rules.
All hidden rule values are non-default (i.e., they always deviate from baseline).
"""

from __future__ import annotations
import random
from copy import deepcopy

# ---------------------------------------------------------------------------
# Fixed world template (structure never changes; content may vary by seed)
# ---------------------------------------------------------------------------

BASE_WORLD: dict = {
    "world": {
        "width": 600,
        "height": 500,
        "default_gravity": [0.0, -9.8],
        "default_restitution": 0.70,
        "timestep": 0.01,
        "max_steps": 800,
    },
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

# ---------------------------------------------------------------------------
# Rule option tables (non-default values only)
# ---------------------------------------------------------------------------

GRAVITY_OPTIONS  = ["reversed", "left", "right", "zero_g"]
DRAG_OPTIONS     = ["medium", "high"]
WIND_OPTIONS     = ["left", "right", "up"]
RESTITUTION_OPTIONS = ["sticky", "elastic"]

# Assignable zone and wall IDs
ZONE_IDS = ["zone_A", "zone_B"]
WALL_IDS = ["wall_left", "wall_right", "wall_top", "wall_bottom"]

RULE_TYPES = ["gravity_zone", "drag_zone", "wind_zone", "surface_restitution"]


# ---------------------------------------------------------------------------
# Difficulty configs
# ---------------------------------------------------------------------------

DIFFICULTY_CONFIGS = {
    "easy": {
        "n_rules": 1,
        "allowed_combos": [
            ["gravity_zone"],
            ["drag_zone"],
            ["wind_zone"],
            ["surface_restitution"],
        ],
    },
    "medium": {
        "n_rules": 2,
        "allowed_combos": [
            ["gravity_zone", "wind_zone"],
            ["gravity_zone", "drag_zone"],
            ["drag_zone", "surface_restitution"],
            ["wind_zone", "surface_restitution"],
        ],
    },
    "hard": {
        "n_rules": 3,
        # Both combos use 2 zone slots + 1 wall slot — fits the 2-zone world.
        "allowed_combos": [
            ["gravity_zone", "drag_zone", "surface_restitution"],
            ["gravity_zone", "wind_zone", "surface_restitution"],
        ],
    },
}


# ---------------------------------------------------------------------------
# Samplers
# ---------------------------------------------------------------------------

def _sample_rule(rng: random.Random, rule_type: str, used_zones: set, used_walls: set) -> dict | None:
    """Sample one hidden rule of the given type. Returns None if no targets available."""
    if rule_type == "gravity_zone":
        available = [z for z in ZONE_IDS if z not in used_zones]
        if not available:
            return None
        zone_id = rng.choice(available)
        used_zones.add(zone_id)
        return {"type": "gravity_zone", "zone_id": zone_id, "value": rng.choice(GRAVITY_OPTIONS)}

    elif rule_type == "drag_zone":
        available = [z for z in ZONE_IDS if z not in used_zones]
        if not available:
            return None
        zone_id = rng.choice(available)
        used_zones.add(zone_id)
        return {"type": "drag_zone", "zone_id": zone_id, "value": rng.choice(DRAG_OPTIONS)}

    elif rule_type == "wind_zone":
        available = [z for z in ZONE_IDS if z not in used_zones]
        if not available:
            return None
        zone_id = rng.choice(available)
        used_zones.add(zone_id)
        return {"type": "wind_zone", "zone_id": zone_id, "value": rng.choice(WIND_OPTIONS)}

    elif rule_type == "surface_restitution":
        available = [w for w in WALL_IDS if w not in used_walls]
        if not available:
            return None
        wall_id = rng.choice(available)
        used_walls.add(wall_id)
        return {"type": "surface_restitution", "wall_id": wall_id, "value": rng.choice(RESTITUTION_OPTIONS)}

    return None


def sample_hidden_rules(seed: int, difficulty: str = "medium") -> list[dict]:
    """
    Sample a set of hidden rules for the given difficulty level.
    Always returns non-default rules that deviate from baseline.
    """
    rng = random.Random(seed)
    config = DIFFICULTY_CONFIGS[difficulty]
    combo = rng.choice(config["allowed_combos"])
    rng.shuffle(combo)

    used_zones: set = set()
    used_walls: set = set()
    rules = []

    for rule_type in combo:
        rule = _sample_rule(rng, rule_type, used_zones, used_walls)
        if rule is not None:
            rules.append(rule)

    return rules


def get_world() -> dict:
    """Return a deep copy of the base world config."""
    return deepcopy(BASE_WORLD)


def sample_initial_conditions(
    seed: int,
    n: int = 1,
    obj_types: list[str] | None = None,
) -> list[dict]:
    """
    Sample n sets of initial conditions (object_type, start_x, start_y, vx, vy).

    Conditions are chosen to produce interesting trajectories:
    - Launch position: upper portion of world, away from zone boundaries
    - Velocity: significant magnitude so events occur within 800 steps
    - Start positions are at least 30 px from zone/wall boundaries (QA-filter safe)
    """
    rng = random.Random(seed)
    world = get_world()
    W = world["world"]["width"]
    H = world["world"]["height"]
    zones = world["zones"]
    walls = world["walls"]

    if obj_types is None:
        obj_types = ["light", "medium", "heavy"]

    def _boundary_clear(x: float, y: float, margin: float = 30.0) -> bool:
        """Return True if (x,y) is at least margin px from all zone and wall boundaries."""
        for zone in zones:
            if (abs(x - zone["x1"]) < margin or abs(x - zone["x2"]) < margin or
                    abs(y - zone["y1"]) < margin or abs(y - zone["y2"]) < margin):
                return False
        # Wall boundaries
        if x < margin or x > W - margin or y < margin or y > H - margin:
            return False
        return True

    results = []
    attempts = 0
    while len(results) < n and attempts < 10000:
        attempts += 1
        otype = rng.choice(obj_types)

        # Sample launch from upper 2/3 of world
        x = rng.uniform(50, W - 50)
        y = rng.uniform(H * 0.4, H - 50)

        if not _boundary_clear(x, y):
            continue

        # Velocity: significant horizontal and/or downward component
        vx = rng.uniform(-300, 300)
        vy = rng.uniform(-200, 50)  # mostly downward or slightly upward

        # Ensure there's enough kinetic energy to reach events within 800 steps
        speed = (vx**2 + vy**2) ** 0.5
        if speed < 50:
            continue

        results.append({
            "object_type": otype,
            "start_x": round(x, 2),
            "start_y": round(y, 2),
            "velocity_x": round(vx, 2),
            "velocity_y": round(vy, 2),
        })

    return results


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    world = get_world()
    print("World zones:", [z["id"] for z in world["zones"]])
    print("World walls:", [w["id"] for w in world["walls"]])
    print("World bins:", [b["id"] for b in world["bins"]])

    for diff in ["easy", "medium", "hard"]:
        rules = sample_hidden_rules(seed=42, difficulty=diff)
        print(f"\n{diff} rules (seed=42):")
        for r in rules:
            print(f"  {r}")

    conds = sample_initial_conditions(seed=99, n=5)
    print("\nSampled initial conditions (seed=99):")
    for c in conds:
        print(f"  {c}")
