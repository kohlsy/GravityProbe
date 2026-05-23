"""
Task packager for GravityProbe.

A task consists of:
  - world config (always the same structure)
  - hidden rules (sampled by difficulty + seed)
  - 3 passive observations (structured for rule inference)
  - 5 prediction scenarios with field names (no gold values shown to agent)
  - gold answers for scoring

Observation design (hidden from model):
  - 1 control: trajectory stays outside ALL zones → shows default physics
  - 1 per active zone rule: trajectory starts inside each rule zone → isolates each effect
  - For hard tasks (2 zone rules): control + zone_A obs + zone_B obs = 3 total

Scenario design:
  - ≥ 3 of 5 scenarios start INSIDE an active rule zone (deep penetration → strong causal signal)
  - For hard tasks with 2 zone rules: ≥ 1 scenario passes through BOTH zones (composition)
  - 1 slot reserved for target_hit=True (when feasible)
  - Remaining slots: random QA-passing scenarios
"""

from __future__ import annotations
import copy
import random
from typing import Optional

from simulator import simulate, sim_result_to_fields, SimResult, DT, MAX_STEPS, _in_zone
from world_generator import get_world, sample_hidden_rules, ZONE_IDS
from scorer import SCORED_FIELDS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _zone_coverage(result: SimResult, world: dict, sx: float, sy: float,
                   zone_rule_ids: set) -> set:
    """Return set of active rule zone IDs the trajectory visited (start or entry)."""
    covered = set()
    for zone in world.get("zones", []):
        if zone["id"] in zone_rule_ids and _in_zone(sx, sy, zone):
            covered.add(zone["id"])
    for ev in result.event_trace:
        if ev["event"] == "zone_enter" and ev.get("zone") in zone_rule_ids:
            covered.add(ev["zone"])
    return covered


def _steps_in_zone(result: SimResult, world: dict, zone_id: str,
                   sx: float, sy: float) -> int:
    """Count timesteps spent in zone_id, accounting for ball starting inside the zone."""
    dt_val = world["world"].get("timestep", DT)
    zone = next((z for z in world["zones"] if z["id"] == zone_id), None)
    if zone is None:
        return 0

    started_in = _in_zone(sx, sy, zone)
    total_time = 0.0
    enter_t: Optional[float] = 0.0 if started_in else None

    for ev in result.event_trace:
        if ev["event"] == "zone_enter" and ev.get("zone") == zone_id:
            enter_t = ev["t"]
        elif ev["event"] == "zone_exit" and ev.get("zone") == zone_id:
            if enter_t is not None:
                total_time += ev["t"] - enter_t
                enter_t = None

    # Still inside zone at end of simulation
    if enter_t is not None:
        total_time += result.steps_run * dt_val - enter_t

    return int(round(total_time / dt_val))


# ---------------------------------------------------------------------------
# Passive observation generator
# ---------------------------------------------------------------------------

def _make_observation(
    world: dict,
    hidden_rules: list[dict],
    seed: int,
    strategy: str = "random",
    avoid_all_zones: bool = False,
) -> Optional[dict]:
    """
    Try up to 300 seeds to find an observation with at least 2 non-trivial events.

    Strategies:
      "control"   — center channel (x=265-335), above both zones → default physics
      "zone_A"    — starts inside zone_A (x=70-230, y=320-470)
      "zone_B"    — starts inside zone_B (x=370-530, y=220-400)
      "wall_left" / "wall_right" / "wall_bottom" / "wall_top"  — targets that wall
      "random"    — open region
    """
    rng = random.Random(seed)
    W = world["world"]["width"]
    H = world["world"]["height"]

    def _try(sub_seed: int) -> Optional[dict]:
        r = random.Random(sub_seed)
        otype = r.choice(["light", "medium", "heavy"])

        if strategy == "control":
            # Center channel between zone_A (x2=250) and zone_B (x1=350)
            # Above zone_B top (y2=420) to avoid both zones
            x = r.uniform(265, 335)
            y = r.uniform(425, 485)
            vx = r.uniform(-80, 80)
            vy = r.uniform(-200, -80)

        elif strategy == "zone_A":
            # Inside zone_A (x1=50,y1=300,x2=250,y2=490) with 20px margin
            x = r.uniform(70, 230)
            y = r.uniform(320, 470)
            vx = r.uniform(-250, 250)
            vy = r.uniform(-150, 100)

        elif strategy == "zone_B":
            # Inside zone_B (x1=350,y1=200,x2=550,y2=420) with 20px margin
            x = r.uniform(370, 530)
            y = r.uniform(220, 400)
            vx = r.uniform(-250, 250)
            vy = r.uniform(-150, 100)

        elif strategy == "wall_left":
            x = r.uniform(40, 150)
            y = r.uniform(80, 420)
            vx = r.uniform(-200, -50)
            vy = r.uniform(-80, 80)

        elif strategy == "wall_right":
            x = r.uniform(450, 560)
            y = r.uniform(80, 420)
            vx = r.uniform(50, 200)
            vy = r.uniform(-80, 80)

        elif strategy == "wall_bottom":
            x = r.uniform(50, 550)
            y = r.uniform(80, 280)
            vx = r.uniform(-100, 100)
            vy = r.uniform(-200, -60)

        elif strategy == "wall_top":
            x = r.uniform(50, 550)
            y = r.uniform(300, 460)
            vx = r.uniform(-100, 100)
            vy = r.uniform(60, 200)

        else:  # "random" — open region
            x = r.uniform(50, W - 50)
            y = r.uniform(H * 0.4, H - 50)
            vx = r.uniform(-250, 250)
            vy = r.uniform(-200, 30)

        speed = (vx**2 + vy**2) ** 0.5
        if speed < 80:
            return None

        result = simulate(world, hidden_rules, otype, x, y, vx, vy)

        # Control: reject if trajectory enters any zone (want pure default physics)
        if avoid_all_zones:
            zones = world.get("zones", [])
            zone_ids = {z["id"] for z in zones}
            entered = {ev.get("zone") for ev in result.event_trace if ev["event"] == "zone_enter"}
            started_in = {z["id"] for z in zones if _in_zone(x, y, z)}
            if (entered | started_in) & zone_ids:
                return None

        if len(result.event_trace) < 2:
            return None

        return {
            "object_type": otype,
            "start": [round(x, 2), round(y, 2)],
            "velocity": [round(vx, 2), round(vy, 2)],
            "event_trace": result.event_trace,
            "final_region": result.final_region,
            "escape": result.escape,
        }

    for i in range(300):
        obs = _try(seed * 10000 + i)
        if obs is not None:
            return obs
    return None


def generate_passive_observations(
    world: dict,
    hidden_rules: list[dict],
    seed: int,
) -> list[dict]:
    """
    Generate 3 structured passive observations for rule inference.

    Layout (hidden from model):
      obs 0 — control: stays outside ALL zones (shows default physics)
      obs 1 — zone_A isolating: starts inside zone_A (if zone_A has a rule)
               else zone_B, else wall-targeted, else random
      obs 2 — zone_B isolating: starts inside zone_B (if zone_B has a rule)
               else zone_A, else random

    For hard tasks (both zones active): control + zone_A + zone_B = 3 ideal observations.
    """
    zone_rule_ids = sorted({r["zone_id"] for r in hidden_rules if "zone_id" in r})
    wall_rule_ids = sorted({r["wall_id"] for r in hidden_rules if "wall_id" in r})

    # Build strategy list
    # Position 0: always control
    strats = [("control", True)]  # (strategy, avoid_all_zones)

    # Positions 1+: one per active zone rule
    for zone_id in zone_rule_ids:
        # zone_id is "zone_A" or "zone_B" — map to strategy name
        strats.append((zone_id.replace("zone_", "zone_"), False))  # "zone_A" or "zone_B"

    # If only surface restitution rules, add wall-targeted observations
    if not zone_rule_ids:
        for wall_id in wall_rule_ids[:2]:
            strats.append((f"wall_{wall_id.split('_', 1)[1]}", False))  # "wall_left" etc.

    # Pad to at least 3 strategies
    fallbacks = ["zone_A", "zone_B", "random"]
    fi = 0
    while len(strats) < 3:
        strats.append((fallbacks[fi % len(fallbacks)], False))
        fi += 1

    observations = []
    for i, (strategy, avoid_all) in enumerate(strats[:3]):
        obs = _make_observation(world, hidden_rules,
                                seed=seed + i * 137,
                                strategy=strategy,
                                avoid_all_zones=avoid_all)
        if obs is None:
            # Fallback to random (without zone avoidance)
            obs = _make_observation(world, hidden_rules,
                                    seed=seed + i * 137 + 9999,
                                    strategy="random")
        if obs is not None:
            observations.append(obs)

    # Pad to 3 if any failed
    extra_seed = seed + 7777
    while len(observations) < 3:
        obs = _make_observation(world, hidden_rules, seed=extra_seed, strategy="random")
        extra_seed += 1
        if obs is not None:
            observations.append(obs)

    return observations[:3]


# ---------------------------------------------------------------------------
# Prediction scenario QA gate
# ---------------------------------------------------------------------------

def _passes_scenario_qa(
    world: dict,
    hidden_rules: list[dict],
    otype: str,
    x: float,
    y: float,
    vx: float,
    vy: float,
) -> tuple[bool, dict, object]:
    """
    Run one candidate scenario through all QA gates.
    Returns (ok, fields, result).  fields/result are None if failed.
    """
    from simulator import _dist_to_target

    W = world["world"]["width"]
    H = world["world"]["height"]
    zones = world.get("zones", [])
    bins  = world.get("bins", [])
    targets = world.get("targets", [])

    speed = (vx**2 + vy**2) ** 0.5
    if speed < 60:
        return False, {}, None

    # Start at least 5px from any zone boundary or world wall
    for zone in zones:
        if (abs(x - zone["x1"]) < 5 or abs(x - zone["x2"]) < 5 or
                abs(y - zone["y1"]) < 5 or abs(y - zone["y2"]) < 5):
            return False, {}, None
    if x < 5 or x > W - 5 or y < 5 or y > H - 5:
        return False, {}, None

    result = simulate(world, hidden_rules, otype, x, y, vx, vy)
    fields = sim_result_to_fields(result)
    fx = result.final_pos[0]

    # Final x not near bin boundary
    if any(abs(fx - b["x1"]) < 5 or abs(fx - b["x2"]) < 5 for b in bins):
        return False, {}, None

    # Target approach not near radius threshold
    for tgt in targets:
        d = _dist_to_target(result.final_pos[0], result.final_pos[1], tgt)
        if abs(d - tgt["radius"]) < 3:
            return False, {}, None

    # dt stability (scored fields only)
    world_fine = copy.deepcopy(world)
    world_fine["world"]["timestep"] = DT / 2
    world_fine["world"]["max_steps"] = MAX_STEPS * 2
    fields_fine = sim_result_to_fields(
        simulate(world_fine, hidden_rules, otype, x, y, vx, vy)
    )
    from scorer import SCORED_FIELDS as SF
    if {f: fields[f] for f in SF} != {f: fields_fine[f] for f in SF}:
        return False, {}, None

    return True, fields, result


# ---------------------------------------------------------------------------
# Scenario finders
# ---------------------------------------------------------------------------

def _find_zone_deep_scenario(
    world: dict,
    hidden_rules: list[dict],
    zone_id: str,
    seed: int,
    max_attempts: int = 500,
) -> Optional[tuple]:
    """
    Find a scenario that starts INSIDE zone_id AND differs from zero_rules.

    Uses lower velocities so the ball stays in the zone long enough for rules
    to accumulate (reversed gravity reverses direction, drag stops ball, wind
    deflects it significantly). Rejects scenarios where the rule changes nothing.
    """
    from simulator import simulate_fields as _sf
    from scorer import SCORED_FIELDS as SF

    zone = next((z for z in world["zones"] if z["id"] == zone_id), None)
    if zone is None:
        return None

    x1, y1, x2, y2 = zone["x1"], zone["y1"], zone["x2"], zone["y2"]
    # Larger margin keeps ball far from zone boundaries → better dt-stability
    # and ensures the rule has space to dominate before the ball exits.
    margin = 35

    if x1 + margin >= x2 - margin or y1 + margin >= y2 - margin:
        return None

    rng = random.Random(seed)
    for _ in range(max_attempts):
        otype = rng.choice(["light", "medium", "heavy"])
        x = rng.uniform(x1 + margin, x2 - margin)
        y = rng.uniform(y1 + margin, y2 - margin)
        # Mostly horizontal velocity: ball stays inside zone vertically much longer.
        # This also improves dt-stability for drag zones (stopping point stays interior).
        vx = rng.uniform(-120, 120)
        vy = rng.uniform(-50, 50)

        speed = (vx**2 + vy**2) ** 0.5
        if speed < 60:
            continue

        ok, fields, result = _passes_scenario_qa(world, hidden_rules, otype, x, y, vx, vy)
        if not ok:
            continue

        # Require the rule changes ≥2 scored fields vs zero_rules (strong causal signal)
        zr = _sf(world, [], otype, x, y, vx, vy)
        n_diffs = sum(1 for f in SF if fields.get(f) != zr.get(f))
        if n_diffs < 2:
            continue

        return (otype, round(x, 2), round(y, 2), round(vx, 2), round(vy, 2), fields)

    return None


def _find_composition_scenario(
    world: dict,
    hidden_rules: list[dict],
    seed: int,
    max_attempts: int = 800,
) -> Optional[tuple]:
    """
    For hard tasks: find a scenario starting in zone_A that also enters zone_B.
    Requires both zone_A and zone_B to have active rules.
    Returns (otype, x, y, vx, vy, fields) or None.
    """
    zone_rule_ids = {r["zone_id"] for r in hidden_rules if "zone_id" in r}
    if "zone_A" not in zone_rule_ids or "zone_B" not in zone_rule_ids:
        return None

    # zone_A: x1=50,y1=300,x2=250,y2=490; zone_B: x1=350,y1=200,x2=550,y2=420
    # Vertical overlap: y=300-420 → start in zone_A in this range, move rightward
    rng = random.Random(seed)
    margin = 20
    for _ in range(max_attempts):
        otype = rng.choice(["light", "medium", "heavy"])
        # Start in zone_A, y within vertical overlap with zone_B (300-420)
        x = rng.uniform(70, 230)
        y = rng.uniform(315, 415)
        vx = rng.uniform(100, 300)   # strongly rightward toward zone_B
        vy = rng.uniform(-80, 80)

        ok, fields, result = _passes_scenario_qa(world, hidden_rules, otype, x, y, vx, vy)
        if not ok:
            continue

        # Verify trajectory entered zone_B (after starting in zone_A)
        entered = {ev.get("zone") for ev in result.event_trace if ev["event"] == "zone_enter"}
        if "zone_B" not in entered:
            continue
        # Require the combined rules change ≥1 scored field
        from simulator import simulate_fields as _sf
        from scorer import SCORED_FIELDS as SF
        zr = _sf(world, [], otype, x, y, vx, vy)
        if all(fields.get(f) == zr.get(f) for f in SF):
            continue
        return (otype, round(x, 2), round(y, 2), round(vx, 2), round(vy, 2), fields)

    return None


def _find_target_hitting_scenario(
    world: dict,
    hidden_rules: list[dict],
    seed: int,
    max_attempts: int = 1200,
    zone_deep: bool = False,
) -> Optional[tuple]:
    """
    Find a scenario with target_hit=True.

    If zone_deep=True: starts inside an active rule zone (harder to find but
    contributes causal signal). Falls back to standard launch-from-above.
    """
    targets = world.get("targets", [])
    if not targets:
        return None

    tgt = targets[0]  # target_A at (300, 250, radius=25)
    tx, ty = tgt["x"], tgt["y"]
    zone_rule_ids = {r["zone_id"] for r in hidden_rules if "zone_id" in r}

    rng = random.Random(seed + 99991)
    for _ in range(max_attempts):
        otype = rng.choice(["light", "medium", "heavy"])

        if zone_deep and zone_rule_ids:
            zone_id = rng.choice(sorted(zone_rule_ids))
            zone = next(z for z in world["zones"] if z["id"] == zone_id)
            x1, y1, x2, y2 = zone["x1"], zone["y1"], zone["x2"], zone["y2"]
            margin = 20
            x = rng.uniform(x1 + margin, x2 - margin)
            y = rng.uniform(y1 + margin, y2 - margin)
            vx = rng.uniform(-200, 200)
            vy = rng.uniform(-120, 80)
        else:
            # Standard: launch from above and near target
            x = rng.uniform(tx - 60, tx + 60)
            y = rng.uniform(ty + 80, ty + 200)
            vx = rng.uniform(-80, 80)
            vy = rng.uniform(-180, -60)

        ok, fields, result = _passes_scenario_qa(world, hidden_rules, otype, x, y, vx, vy)
        if ok and fields.get("target_hit"):
            return (otype, round(x, 2), round(y, 2), round(vx, 2), round(vy, 2), fields)

    return None


# ---------------------------------------------------------------------------
# Prediction scenario generator
# ---------------------------------------------------------------------------

def generate_prediction_scenarios(
    world: dict,
    hidden_rules: list[dict],
    seed: int,
    n: int = 5,
    difficulty: str = "medium",
) -> tuple[list[dict], dict[str, dict]]:
    """
    Generate n prediction scenarios that are biased toward deep zone penetration.

    Slot allocation:
      - ≥ 3 slots: deep zone-penetration scenarios (start INSIDE active rule zone)
        For hard tasks with 2 zone rules: ≥ 1 slot is a composition scenario
        (passes through BOTH zones, requiring rule composition).
      - 1 slot: target_hit=True scenario (for field balance)
      - Remaining: random QA-passing scenarios

    All slots shuffle before returning so order is not predictable.
    """
    rng_global = random.Random(seed + 31337)
    zone_rule_ids = {r["zone_id"] for r in hidden_rules if "zone_id" in r}
    zone_list = sorted(zone_rule_ids)  # deterministic ordering

    candidate_scenarios: list[tuple] = []  # (otype, x, y, vx, vy, fields)

    # ------------------------------------------------------------------ #
    # Phase 1: zone-deep scenarios (TARGET_DEEP = n-1 = 4 slots)
    # Cycle through active zones for balanced coverage.
    # ------------------------------------------------------------------ #
    TARGET_DEEP = n - 1  # reserve 1 slot for target_hit balance

    # For hard tasks with 2 zone rules: include ≥1 composition scenario first
    if difficulty == "hard" and len(zone_list) >= 2:
        comp = _find_composition_scenario(world, hidden_rules, seed + 11111)
        if comp:
            candidate_scenarios.append(comp)

    # Fill remaining deep slots cycling through zones
    deep_attempt = 0
    while len(candidate_scenarios) < TARGET_DEEP and zone_list:
        zone_id = zone_list[deep_attempt % len(zone_list)]
        sub_seed = seed + deep_attempt * 2003
        s = _find_zone_deep_scenario(world, hidden_rules, zone_id, sub_seed)
        if s:
            candidate_scenarios.append(s)
        deep_attempt += 1
        if deep_attempt > TARGET_DEEP * 30:
            break

    # ------------------------------------------------------------------ #
    # Phase 2: target_hit=True slot (zone-deep preferred for extra signal)
    # ------------------------------------------------------------------ #
    # Limit zone-deep attempts to avoid spinning on impossible trajectories
    # (e.g. drag:high traps ball in zone, can't reach target outside zone).
    hit = _find_target_hitting_scenario(
        world, hidden_rules, seed, max_attempts=200, zone_deep=True
    )
    if hit is None:
        hit = _find_target_hitting_scenario(
            world, hidden_rules, seed, max_attempts=1200, zone_deep=False
        )
    if hit:
        candidate_scenarios.append(hit)

    # ------------------------------------------------------------------ #
    # Phase 3: fall back to random QA-passing scenarios if slots still empty
    # ------------------------------------------------------------------ #
    W = world["world"]["width"]
    H = world["world"]["height"]
    rand_attempts = 0
    while len(candidate_scenarios) < n and rand_attempts < 8000:
        rand_attempts += 1
        sub_seed = rng_global.randint(0, 2**31)
        r = random.Random(sub_seed)
        otype = r.choice(["light", "medium", "heavy"])
        x = r.uniform(50, W - 50)
        y = r.uniform(H * 0.35, H - 50)
        vx = r.uniform(-300, 300)
        vy = r.uniform(-200, 50)
        ok, fields, _ = _passes_scenario_qa(world, hidden_rules, otype, x, y, vx, vy)
        if ok:
            candidate_scenarios.append(
                (otype, round(x, 2), round(y, 2), round(vx, 2), round(vy, 2), fields)
            )

    # Take exactly n scenarios (earliest gathered, to respect phase priority)
    candidate_scenarios = candidate_scenarios[:n]

    # Shuffle so slot-0 isn't always the deep/composition scenario
    random.Random(seed + 77777).shuffle(candidate_scenarios)

    # Build output dicts
    agent_scenarios: list[dict] = []
    gold: dict[str, dict] = {}
    for i, (otype, x, y, vx, vy, fields) in enumerate(candidate_scenarios):
        sid = f"scenario_{i}"
        agent_scenarios.append({
            "scenario_id": sid,
            "object_type": otype,
            "start_x": x, "start_y": y,
            "velocity_x": vx, "velocity_y": vy,
            "fields_to_predict": SCORED_FIELDS,
        })
        gold[sid] = fields

    return agent_scenarios, gold


# ---------------------------------------------------------------------------
# Full task packager
# ---------------------------------------------------------------------------

def generate_task(seed: int, difficulty: str = "medium") -> dict:
    """
    Generate a complete GravityProbe task.

    Returns:
        {
          "task_id":        str,
          "difficulty":     str,
          "seed":           int,
          "world":          dict,
          "hidden_rules":   list,   # NOT shown to agent
          "observations":   list,   # 3 structured passive observations
          "scenarios":      list,   # 5 prediction scenarios without gold
          "gold":           dict,   # scenario_id → fields (scoring only)
        }
    """
    world = get_world()
    hidden_rules = sample_hidden_rules(seed=seed, difficulty=difficulty)

    observations = generate_passive_observations(world, hidden_rules, seed=seed)

    scenarios, gold = generate_prediction_scenarios(
        world, hidden_rules, seed=seed, difficulty=difficulty
    )

    # Gold self-check
    from scorer import score_prediction, TOTAL_FIELDS
    self_result = score_prediction(gold, gold)
    assert self_result["correct"] == TOTAL_FIELDS, \
        f"Gold self-check failed: {self_result['correct']}/{TOTAL_FIELDS}"

    return {
        "task_id":      f"task_{seed:04d}_{difficulty}",
        "difficulty":   difficulty,
        "seed":         seed,
        "world":        world,
        "hidden_rules": hidden_rules,
        "observations": observations,
        "scenarios":    scenarios,
        "gold":         gold,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json

    for diff in ["easy", "medium", "hard"]:
        task = generate_task(seed=42, difficulty=diff)
        zr_correct = sum(
            1 for sc in task["scenarios"]
            for f in SCORED_FIELDS
            if True  # placeholder
        )
        # Compute zero_rules
        from simulator import simulate_fields
        zr_correct = 0
        for sc in task["scenarios"]:
            zf = simulate_fields(
                task["world"], [],
                sc["object_type"], sc["start_x"], sc["start_y"],
                sc["velocity_x"], sc["velocity_y"],
            )
            gold = task["gold"][sc["scenario_id"]]
            for f in SCORED_FIELDS:
                if zf.get(f) == gold.get(f):
                    zr_correct += 1

        print(f"\n=== {diff.upper()} task (seed=42) ===")
        print(f"Hidden rules: {task['hidden_rules']}")
        print(f"Observations: {len(task['observations'])}")
        obs_strategies = []
        for obs in task["observations"]:
            x, y = obs["start"]
            label = "center" if 260 <= x <= 340 else ("zone_A" if x < 260 else "zone_B")
            obs_strategies.append(label)
        print(f"Obs positions: {obs_strategies}")
        print(f"Scenarios:    {len(task['scenarios'])}")
        print(f"Zero-rules correct: {zr_correct}/20 ({zr_correct/20*100:.1f}%)")

        # Count zone-passing scenarios
        zone_rule_ids = {r["zone_id"] for r in task["hidden_rules"] if "zone_id" in r}
        zone_pass = 0
        for sc in task["scenarios"]:
            from simulator import simulate as _sim
            res = _sim(task["world"], task["hidden_rules"],
                       sc["object_type"], sc["start_x"], sc["start_y"],
                       sc["velocity_x"], sc["velocity_y"])
            cov = _zone_coverage(res, task["world"], sc["start_x"], sc["start_y"], zone_rule_ids)
            if cov:
                zone_pass += 1
        print(f"Zone-passing scenarios: {zone_pass}/5")

    # Determinism check
    t1 = generate_task(seed=100, difficulty="medium")
    t2 = generate_task(seed=100, difficulty="medium")
    assert t1["gold"] == t2["gold"], "Non-deterministic task generation!"
    print("\nDeterminism check passed.")
