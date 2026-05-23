"""
QA filters and suite generator for GravityProbe.

Scoring: 5 scenarios × 4 fields = 20 total (escape removed).
Headline metric: event-field accuracy = correct / 20.

QA Filters (reject a task if ANY fires):

  1. zero_rules field accuracy > 45% (correct ≥ 10/20)
     Tasks where hidden rules barely matter are excluded.

  2. Sensitivity: fewer than 3/5 scenarios differ from zero_rules by ≥1 scored field,
     OR total field differences < 8 across the full test set.

  3. Zone coverage: fewer than 3/5 scenarios have trajectories that visit an
     active rule zone (start inside OR enter via zone_enter event).
     (Skipped for surface_restitution-only tasks which have no zone rules.)

  4. Boundary/timestep robustness:
     a. Start within 5px of any zone boundary or wall
     b. Final x within 5px of any bin boundary
     c. Closest approach to any target within ±3px of radius
     d. Any scored field changes between dt=0.01 and dt=0.005

  5. Passive observation exposure: any hidden-rule zone visited < 10 timesteps
     in any observation → effect not observable.

  6. Target-hit balance: gold must have target_hit=True in 1–4 of 5 scenarios
     (prevents all-False or all-True dominance of that field).
"""

from __future__ import annotations
import copy
from typing import Optional

from simulator import simulate, simulate_fields, sim_result_to_fields, DT, MAX_STEPS, _dist_to_target, _in_zone
from world_generator import get_world, sample_hidden_rules
from scorer import score_prediction, compare_field_sets, count_sensitive_scenarios, SCORED_FIELDS, TOTAL_FIELDS
from baselines import baseline_zero_rules
from task_generator import generate_task

# Tightened thresholds
ZERO_RULES_REJECT_THRESHOLD = 10   # reject if zero_rules correct ≥ 10/20 (> 45%)
MIN_SENSITIVE_SCENARIOS     = 3    # out of 5
MIN_TOTAL_FIELD_DIFFS       = 8    # out of 20
MIN_ZONE_PASSING_SCENARIOS  = 3    # out of 5 (for zone-rule tasks)


# ---------------------------------------------------------------------------
# Individual QA checks
# ---------------------------------------------------------------------------

def check_zero_rules_filter(task: dict) -> tuple[bool, str]:
    """Reject if zero_rules field accuracy > 45% (≥ 10/20 correct)."""
    score = baseline_zero_rules(task)
    correct = score["correct"]
    if correct >= ZERO_RULES_REJECT_THRESHOLD:
        acc = round(correct / TOTAL_FIELDS * 100)
        return False, f"zero_rules scores {correct}/{TOTAL_FIELDS} ({acc}%) — too easy"
    return True, f"ok (zero_rules={correct}/{TOTAL_FIELDS})"


def check_sensitivity_filter(task: dict) -> tuple[bool, str]:
    """Reject if hidden rules don't meaningfully change scored outcomes."""
    world = task["world"]
    gold  = task["gold"]

    gold_no_rules = {}
    for sc in task["scenarios"]:
        fields = simulate_fields(
            world, [],
            sc["object_type"], sc["start_x"], sc["start_y"],
            sc["velocity_x"], sc["velocity_y"],
        )
        gold_no_rules[sc["scenario_id"]] = fields

    sensitive_count = count_sensitive_scenarios(gold, gold_no_rules)
    total_diff      = compare_field_sets(gold, gold_no_rules)

    if sensitive_count < MIN_SENSITIVE_SCENARIOS:
        return False, (f"Only {sensitive_count}/5 scenarios sensitive to rules "
                       f"(need ≥ {MIN_SENSITIVE_SCENARIOS})")
    if total_diff < MIN_TOTAL_FIELD_DIFFS:
        return False, (f"Rules change only {total_diff} fields total "
                       f"(need ≥ {MIN_TOTAL_FIELD_DIFFS})")
    return True, f"ok (sensitive={sensitive_count}/5, diffs={total_diff})"


def check_zone_coverage_filter(task: dict) -> tuple[bool, str]:
    """
    Reject if fewer than MIN_ZONE_PASSING_SCENARIOS scenarios visit an active rule zone.
    Skipped for tasks with only surface_restitution rules (no zone rules).
    """
    world        = task["world"]
    hidden_rules = task["hidden_rules"]
    zone_rule_ids = {r["zone_id"] for r in hidden_rules if "zone_id" in r}

    if not zone_rule_ids:
        return True, "no zone rules (surface restitution only)"

    passing_count = 0
    for sc in task["scenarios"]:
        result = simulate(
            world, hidden_rules,
            sc["object_type"], sc["start_x"], sc["start_y"],
            sc["velocity_x"], sc["velocity_y"],
        )
        # Trajectory visited rule zone if it started inside or entered via event
        entered = {ev.get("zone") for ev in result.event_trace if ev["event"] == "zone_enter"}
        started_in = {
            z["id"] for z in world["zones"]
            if z["id"] in zone_rule_ids and _in_zone(sc["start_x"], sc["start_y"], z)
        }
        if (entered | started_in) & zone_rule_ids:
            passing_count += 1

    if passing_count < MIN_ZONE_PASSING_SCENARIOS:
        return False, (f"Only {passing_count}/5 scenarios visit active rule zones "
                       f"(need ≥ {MIN_ZONE_PASSING_SCENARIOS})")
    return True, f"ok ({passing_count}/5 scenarios visit rule zones)"


def check_boundary_robustness(task: dict) -> tuple[bool, str]:
    """Reject if any scenario is near boundaries or numerically unstable at dt=0.005."""
    world   = task["world"]
    zones   = world.get("zones", [])
    bins    = world.get("bins", [])
    targets = world.get("targets", [])
    W       = world["world"]["width"]
    H       = world["world"]["height"]

    world_fine = copy.deepcopy(world)
    world_fine["world"]["timestep"]  = DT / 2
    world_fine["world"]["max_steps"] = MAX_STEPS * 2

    for sc in task["scenarios"]:
        x, y = sc["start_x"], sc["start_y"]
        sid  = sc["scenario_id"]

        for zone in zones:
            if (abs(x - zone["x1"]) < 5 or abs(x - zone["x2"]) < 5 or
                    abs(y - zone["y1"]) < 5 or abs(y - zone["y2"]) < 5):
                return False, f"{sid}: start near zone boundary"
        if x < 5 or x > W - 5 or y < 5 or y > H - 5:
            return False, f"{sid}: start near world wall"

        result = simulate(
            world, task["hidden_rules"],
            sc["object_type"], x, y, sc["velocity_x"], sc["velocity_y"]
        )
        fx = result.final_pos[0]

        for b in bins:
            if abs(fx - b["x1"]) < 5 or abs(fx - b["x2"]) < 5:
                return False, f"{sid}: final x={fx:.1f} near bin boundary"

        for tgt in targets:
            d = _dist_to_target(result.final_pos[0], result.final_pos[1], tgt)
            if abs(d - tgt["radius"]) < 3:
                return False, f"{sid}: final pos near target radius threshold"

        fields_coarse = sim_result_to_fields(result)
        result_fine   = simulate(
            world_fine, task["hidden_rules"],
            sc["object_type"], x, y, sc["velocity_x"], sc["velocity_y"]
        )
        fields_fine = sim_result_to_fields(result_fine)
        coarse_scored = {f: fields_coarse[f] for f in SCORED_FIELDS}
        fine_scored   = {f: fields_fine[f]   for f in SCORED_FIELDS}
        if coarse_scored != fine_scored:
            return False, f"{sid}: scored fields differ between dt=0.01 and dt=0.005"

    return True, "ok"


def check_target_hit_balance(task: dict) -> tuple[bool, str]:
    """
    Reject if 0 or 5 scenarios have target_hit=True in gold.
    Require 1–4 of 5 scenarios to hit the target.
    """
    hits = sum(1 for fields in task["gold"].values() if fields.get("target_hit"))
    if hits == 0:
        return False, f"target_hit=True in 0/5 scenarios — field is all-False"
    if hits == 5:
        return False, f"target_hit=True in 5/5 scenarios — field is all-True"
    return True, f"ok (target_hit=True in {hits}/5 scenarios)"


def check_passive_obs_exposure(task: dict) -> tuple[bool, str]:
    """Reject if any observation has < 10 timesteps inside a hidden-rule zone."""
    world        = task["world"]
    hidden_rules = task["hidden_rules"]

    zone_rule_ids = {r["zone_id"] for r in hidden_rules if "zone_id" in r}
    if not zone_rule_ids:
        return True, "no zone rules"

    for i, obs in enumerate(task["observations"]):
        result = simulate(
            world, hidden_rules,
            obs["object_type"], obs["start"][0], obs["start"][1],
            obs["velocity"][0], obs["velocity"][1],
        )

        zone_enter_times: dict[str, float] = {}
        for ev in result.event_trace:
            if ev["event"] == "zone_enter" and ev.get("zone") in zone_rule_ids:
                zone_enter_times[ev["zone"]] = ev["t"]
            elif ev["event"] == "zone_exit" and ev.get("zone") in zone_rule_ids:
                if ev["zone"] in zone_enter_times:
                    entry = zone_enter_times.pop(ev["zone"])
                    steps = round((ev["t"] - entry) / world["world"]["timestep"])
                    if steps < 10:
                        return False, (f"obs {i}: only {steps} steps in {ev['zone']}")

        for zid, entry_t in zone_enter_times.items():
            steps = round(
                (result.steps_run * world["world"]["timestep"] - entry_t)
                / world["world"]["timestep"]
            )
            if steps < 10:
                return False, f"obs {i}: only {steps} steps in {zid}"

    return True, "ok"


# ---------------------------------------------------------------------------
# Full QA gate
# ---------------------------------------------------------------------------

def run_qa_filters(task: dict, verbose: bool = False) -> tuple[bool, list[str]]:
    checks = [
        ("zero_rules",    check_zero_rules_filter),
        ("sensitivity",   check_sensitivity_filter),
        ("zone_coverage", check_zone_coverage_filter),
        ("target_balance", check_target_hit_balance),
        ("boundary",      check_boundary_robustness),
        ("obs_exposure",  check_passive_obs_exposure),
    ]
    failures = []
    for name, fn in checks:
        ok, msg = fn(task)
        if verbose:
            print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {msg}")
        if not ok:
            failures.append(f"{name}: {msg}")
    return len(failures) == 0, failures


# ---------------------------------------------------------------------------
# Suite generator
# ---------------------------------------------------------------------------

def generate_suite(
    n_easy: int = 10,
    n_medium: int = 10,
    n_hard: int = 10,
    start_seed: int = 1000,
    max_candidates: int = 2000,
    verbose: bool = False,
) -> list[dict]:
    """Generate a QA-filtered benchmark suite."""
    targets  = {"easy": n_easy, "medium": n_medium, "hard": n_hard}
    accepted = {"easy": [], "medium": [], "hard": []}
    seed = start_seed
    tried = 0

    while (sum(len(v) for v in accepted.values()) < n_easy + n_medium + n_hard
           and tried < max_candidates):

        for diff in ["easy", "medium", "hard"]:
            if len(accepted[diff]) >= targets[diff]:
                continue

            task = generate_task(seed=seed, difficulty=diff)
            tried += 1
            ok, failures = run_qa_filters(task, verbose=verbose)

            if verbose:
                tag = "ACCEPT" if ok else f"REJECT ({failures[0][:55]})"
                print(f"seed={seed:5d} {diff:6s}: {tag}")

            if ok:
                accepted[diff].append(task)

        seed += 1

    suite = []
    for diff in ["easy", "medium", "hard"]:
        suite.extend(accepted[diff])
    return suite


# ---------------------------------------------------------------------------
# Audit helper
# ---------------------------------------------------------------------------

def audit_task(task: dict) -> None:
    """Print gold vs zero_rules predictions for every scenario in a task."""
    zr = baseline_zero_rules(task)
    rule_strs = [f"{r['type']}={r['value']}" for r in task["hidden_rules"]]
    print(f"\n{'='*70}")
    print(f"Task: {task['task_id']}  rules: {rule_strs}")
    print(f"zero_rules score: {zr['correct']}/{zr['total']}  ({zr['field_accuracy']*100:.1f}%)")
    for sc in task["scenarios"]:
        sid   = sc["scenario_id"]
        gold  = task["gold"][sid]
        detail = zr["per_scenario"][sid]["fields"]
        print(f"\n  {sid}  obj={sc['object_type']}  "
              f"start=({sc['start_x']:.0f},{sc['start_y']:.0f})  "
              f"vel=({sc['velocity_x']:.0f},{sc['velocity_y']:.0f})")
        for f in SCORED_FIELDS:
            g = gold[f]
            p = detail[f]["pred"]
            ok = detail[f]["match"]
            print(f"    {f:<20}: gold={str(g):<18} zero_rules={str(p):<18} {'OK' if ok else 'WRONG'}")


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== QA filter check (tightened thresholds: reject if zero_rules > 45%) ===\n")
    rejected_reasons: dict[str, int] = {}
    total = 0
    accepted_count = 0
    for seed in range(3000, 3030):
        for diff in ["easy", "medium", "hard"]:
            task = generate_task(seed=seed, difficulty=diff)
            total += 1
            ok, failures = run_qa_filters(task)
            if ok:
                accepted_count += 1
                zr = baseline_zero_rules(task)
                print(f"ACCEPT seed={seed} {diff:6s}  zero_rules={zr['correct']}/{zr['total']}")
            else:
                tag = failures[0].split(":")[0]
                rejected_reasons[tag] = rejected_reasons.get(tag, 0) + 1

    print(f"\nAccepted {accepted_count}/{total}  ({accepted_count/total*100:.1f}%)")
    print("Rejection reasons:", rejected_reasons)

    print("\n=== Suite generation (3+3+3) ===")
    suite = generate_suite(n_easy=3, n_medium=3, n_hard=3, start_seed=5000,
                           max_candidates=1000, verbose=False)
    print(f"Suite size: {len(suite)}")
    for t in suite:
        zr = baseline_zero_rules(t)
        print(f"  {t['task_id']:<30} zero_rules={zr['correct']}/{zr['total']} ({zr['field_accuracy']*100:.0f}%)")
