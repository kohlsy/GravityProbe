"""
Generate suite_v4.json: the v4 GravityProbe benchmark suite.

Uses tightened calibration (zero_rules ≤ 45%) and zone-biased scenario generation
to ensure hidden rules are visibly causal (≥8 field diffs per task).

Usage:
    python generate_suite_v4.py [--n-easy N] [--n-medium N] [--n-hard N]
"""

import argparse
import json
import time

from calibration import generate_suite, run_qa_filters
from baselines import baseline_zero_rules
from scorer import SCORED_FIELDS
from simulator import simulate_fields, _in_zone


def compute_suite_stats(suite):
    # type: (list) -> dict
    """Compute stats for a suite: zero_rules distribution, zone-pass rates, etc."""
    stats = {
        "n_tasks": len(suite),
        "by_difficulty": {},
        "overall_zero_rules_mean": 0.0,
        "overall_zero_rules_min": 1.0,
        "overall_zero_rules_max": 0.0,
    }

    zr_accs = []
    for task in suite:
        diff = task["difficulty"]
        if diff not in stats["by_difficulty"]:
            stats["by_difficulty"][diff] = {"n": 0, "zr_accs": [], "field_diffs": []}

        zr = baseline_zero_rules(task)
        zr_acc = zr["field_accuracy"]
        zr_accs.append(zr_acc)
        stats["by_difficulty"][diff]["n"] += 1
        stats["by_difficulty"][diff]["zr_accs"].append(zr_acc)

        # Count field diffs
        gold_no_rules = {}
        for sc in task["scenarios"]:
            gold_no_rules[sc["scenario_id"]] = simulate_fields(
                task["world"], [],
                sc["object_type"], sc["start_x"], sc["start_y"],
                sc["velocity_x"], sc["velocity_y"],
            )
        diffs = sum(
            1 for sid, gold in task["gold"].items()
            for f in SCORED_FIELDS
            if gold.get(f) != gold_no_rules[sid].get(f)
        )
        stats["by_difficulty"][diff]["field_diffs"].append(diffs)

        # Zone-passing count
        zone_rule_ids = {r["zone_id"] for r in task["hidden_rules"] if "zone_id" in r}
        zone_pass = 0
        for sc in task["scenarios"]:
            from simulator import simulate
            res = simulate(task["world"], task["hidden_rules"],
                           sc["object_type"], sc["start_x"], sc["start_y"],
                           sc["velocity_x"], sc["velocity_y"])
            entered = {ev.get("zone") for ev in res.event_trace if ev["event"] == "zone_enter"}
            started = {z["id"] for z in task["world"]["zones"]
                       if z["id"] in zone_rule_ids and _in_zone(sc["start_x"], sc["start_y"], z)}
            if (entered | started) & zone_rule_ids:
                zone_pass += 1

    stats["overall_zero_rules_mean"] = round(sum(zr_accs) / len(zr_accs), 3) if zr_accs else 0
    stats["overall_zero_rules_min"] = round(min(zr_accs), 3) if zr_accs else 0
    stats["overall_zero_rules_max"] = round(max(zr_accs), 3) if zr_accs else 0

    for diff, d in stats["by_difficulty"].items():
        accs = d["zr_accs"]
        diffs = d["field_diffs"]
        d["zr_mean"] = round(sum(accs) / len(accs), 3) if accs else 0
        d["zr_min"]  = round(min(accs), 3) if accs else 0
        d["zr_max"]  = round(max(accs), 3) if accs else 0
        d["avg_field_diffs"] = round(sum(diffs) / len(diffs), 1) if diffs else 0
        del d["zr_accs"], d["field_diffs"]

    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-easy",   type=int, default=5)
    parser.add_argument("--n-medium", type=int, default=5)
    parser.add_argument("--n-hard",   type=int, default=5)
    parser.add_argument("--start-seed", type=int, default=1000)
    parser.add_argument("--max-candidates", type=int, default=2000)
    parser.add_argument("--output", default="suite_v4.json")
    args = parser.parse_args()

    print(f"Generating v4 suite: {args.n_easy} easy + {args.n_medium} medium + {args.n_hard} hard")
    print(f"Start seed: {args.start_seed}, max_candidates: {args.max_candidates}")
    print(f"QA threshold: zero_rules ≤ 45% (≤9/20 correct)")
    print()

    t0 = time.time()
    suite = generate_suite(
        n_easy=args.n_easy,
        n_medium=args.n_medium,
        n_hard=args.n_hard,
        start_seed=args.start_seed,
        max_candidates=args.max_candidates,
        verbose=True,
    )
    elapsed = time.time() - t0

    print(f"\nSuite generated in {elapsed:.1f}s: {len(suite)} tasks")

    # Compute and print stats
    stats = compute_suite_stats(suite)
    print(f"\nZero-rules accuracy distribution:")
    print(f"  Overall: mean={stats['overall_zero_rules_mean']:.1%} "
          f"min={stats['overall_zero_rules_min']:.1%} "
          f"max={stats['overall_zero_rules_max']:.1%}")
    for diff in ["easy", "medium", "hard"]:
        if diff in stats["by_difficulty"]:
            d = stats["by_difficulty"][diff]
            print(f"  {diff:6s}: n={d['n']} mean={d['zr_mean']:.1%} "
                  f"[{d['zr_min']:.1%},{d['zr_max']:.1%}] "
                  f"avg_field_diffs={d['avg_field_diffs']}")

    print(f"\nPer-task summary:")
    for task in suite:
        zr = baseline_zero_rules(task)
        rules = [f"{r['type'][:4]}:{r.get('zone_id', r.get('wall_id', ''))[:6]}:{r['value'][:4]}"
                 for r in task["hidden_rules"]]
        hits = sum(1 for v in task["gold"].values() if v.get("target_hit"))
        print(f"  {task['task_id']:<30} zr={zr['correct']}/20 ({zr['field_accuracy']*100:.0f}%)"
              f"  target={hits}/5  rules={rules}")

    # Save
    with open(args.output, "w") as f:
        json.dump(suite, f, indent=2)
    print(f"\nSaved {len(suite)} tasks to {args.output}")

    if len(suite) < args.n_easy + args.n_medium + args.n_hard:
        print(f"\nWARNING: only {len(suite)} tasks generated "
              f"(target {args.n_easy + args.n_medium + args.n_hard}). "
              f"Try increasing --max-candidates or --start-seed.")


if __name__ == "__main__":
    main()
