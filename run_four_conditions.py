"""
Run all four GravityProbe conditions on a suite and produce a report.

Conditions:
  zero_rules           — deterministic baseline (no API calls)
  no_experiments       — model sees obs only, predicts without experiments
  random_experiments   — model sees random experiments, then predicts
  active_experiments   — model runs strategic experiments, then predicts

Usage:
    python run_four_conditions.py --suite suite_v4.json --provider openai --model gpt-4o
    python run_four_conditions.py --suite suite_v4.json --provider anthropic --model claude-sonnet-4-6

Results are saved to results_v4_<model>_<condition>.json
A comparison table is printed at the end.
"""

import argparse
import json
import os
import time
from pathlib import Path

from calibration import run_qa_filters
from baselines import baseline_zero_rules
from run_agent import run_task, make_openai_caller, make_anthropic_caller
from scorer import SCORED_FIELDS, TOTAL_FIELDS


def run_zero_rules_condition(suite):
    """Deterministic baseline — no API calls needed."""
    results = []
    for task in suite:
        score = baseline_zero_rules(task)
        results.append({
            "task_id":           task["task_id"],
            "difficulty":        task["difficulty"],
            "condition":         "zero_rules",
            "correct":           score["correct"],
            "total":             score["total"],
            "field_accuracy":    score["field_accuracy"],
            "per_field_correct": score.get("per_field_correct", {}),
            "per_scenario":      score.get("per_scenario", {}),
            "experiments_used":  0,
            "valid_submission":  True,
        })
    return results


def run_model_condition(suite, call_model, condition, checkpoint_path=None):
    """Run one LLM condition across the suite. Resumes from checkpoint if it exists."""
    # Load existing checkpoint
    done = {}
    if checkpoint_path and os.path.exists(checkpoint_path):
        with open(checkpoint_path) as f:
            for r in json.load(f):
                done[r["task_id"]] = r
        print(f"  Resuming: {len(done)} tasks already done")

    results = list(done.values())
    for i, task in enumerate(suite):
        if task["task_id"] in done:
            print(f"  [{i+1}/{len(suite)}] {task['task_id']} ... (cached)")
            continue
        print(f"  [{i+1}/{len(suite)}] {task['task_id']} ...", end=" ", flush=True)
        t0 = time.time()
        result = run_task(task, call_model, condition=condition)
        elapsed = round(time.time() - t0, 1)
        acc = result["field_accuracy"]
        delta = result["vs_zero_rules"]
        sign = "+" if delta >= 0 else ""
        print(f"{result['correct']}/20  acc={acc:.2f}  Δzr={sign}{delta:.2f}  "
              f"exp={result.get('experiments_used', 0)}  t={elapsed}s")
        results.append(result)
        # Save checkpoint after every task
        if checkpoint_path:
            with open(checkpoint_path, "w") as f:
                json.dump(results, f)
    return results


def summarize_results(results):
    """Aggregate results for one condition."""
    n = len(results)
    if n == 0:
        return {}
    avg_acc = sum(r["field_accuracy"] for r in results) / n
    valid = sum(1 for r in results if r.get("valid_submission", True) and r.get("correct", 0) > 0)
    per_diff = {}
    for diff in ["easy", "medium", "hard"]:
        sub = [r for r in results if r.get("difficulty") == diff]
        if sub:
            per_diff[diff] = round(sum(r["field_accuracy"] for r in sub) / len(sub), 4)
    per_field = {f: 0 for f in SCORED_FIELDS}
    for r in results:
        for f in SCORED_FIELDS:
            per_field[f] += r.get("per_field_correct", {}).get(f, 0)
    per_field_acc = {f: round(per_field[f] / (n * 5), 4) for f in SCORED_FIELDS}
    avg_exps = round(sum(r.get("experiments_used", 0) for r in results) / n, 2)
    return {
        "n": n,
        "avg_field_accuracy": round(avg_acc, 4),
        "per_difficulty": per_diff,
        "per_field": per_field_acc,
        "avg_experiments_used": avg_exps,
        "valid_submissions": valid,
    }


def print_report(condition_summaries, zr_summary):
    """Print a comparison table."""
    print("\n" + "=" * 70)
    print("GravityProbe v4 — Four-Condition Comparison")
    print("=" * 70)

    zr_acc = zr_summary.get("avg_field_accuracy", 0)
    print(f"\n{'Condition':<28} {'Acc':>6}  {'vs ZR':>7}  {'Exp':>5}  {'Valid':>5}")
    print("-" * 60)
    print(f"  {'zero_rules':<26} {zr_acc:.1%}  {'—':>7}  {'—':>5}  {zr_summary['n']:>5}")
    for cond in ["no_experiments", "random_experiments", "active_experiments"]:
        s = condition_summaries.get(cond)
        if s is None:
            continue
        acc = s["avg_field_accuracy"]
        delta = acc - zr_acc
        sign = "+" if delta >= 0 else ""
        print(f"  {cond:<26} {acc:.1%}  {sign}{delta*100:.1f} pp  {s['avg_experiments_used']:>5.1f}  {s['valid_submissions']:>5}")

    print("\nPer-difficulty breakdown (field accuracy):")
    print(f"  {'Difficulty':<12}", end="")
    for cond in ["zero_rules", "no_experiments", "random_experiments", "active_experiments"]:
        print(f"  {cond[:8]:>9}", end="")
    print()
    for diff in ["easy", "medium", "hard"]:
        print(f"  {diff:<12}", end="")
        zr_d = zr_summary["per_difficulty"].get(diff, 0)
        print(f"  {zr_d:.1%}   ", end="")
        for cond in ["no_experiments", "random_experiments", "active_experiments"]:
            s = condition_summaries.get(cond)
            if s:
                d = s["per_difficulty"].get(diff, 0)
                print(f"  {d:.1%}   ", end="")
        print()

    print("\nPer-field breakdown (field accuracy, active condition):")
    s_active = condition_summaries.get("active_experiments", {})
    for f in SCORED_FIELDS:
        zr_f = zr_summary["per_field"].get(f, 0)
        act_f = s_active.get("per_field", {}).get(f, 0)
        delta_f = act_f - zr_f
        sign = "+" if delta_f >= 0 else ""
        print(f"  {f:<22}: zero_rules={zr_f:.1%}  active={act_f:.1%}  Δ={sign}{delta_f*100:.1f}pp")

    print("\nKey deltas (active condition):")
    s_active = condition_summaries.get("active_experiments", {})
    s_no_exp = condition_summaries.get("no_experiments", {})
    s_rand   = condition_summaries.get("random_experiments", {})
    if s_active:
        active_acc = s_active["avg_field_accuracy"]
        delta_active_zr  = active_acc - zr_acc
        delta_active_no  = active_acc - s_no_exp.get("avg_field_accuracy", 0) if s_no_exp else None
        delta_active_rand = active_acc - s_rand.get("avg_field_accuracy", 0) if s_rand else None
        sign = lambda x: "+" if x >= 0 else ""
        print(f"  active − zero_rules  = {sign(delta_active_zr)}{delta_active_zr*100:.1f} pp")
        if delta_active_no is not None:
            print(f"  active − no_exp      = {sign(delta_active_no)}{delta_active_no*100:.1f} pp")
        if delta_active_rand is not None:
            print(f"  active − random_exp  = {sign(delta_active_rand)}{delta_active_rand*100:.1f} pp")

    print()


def main():
    parser = argparse.ArgumentParser(description="Run four GravityProbe conditions")
    parser.add_argument("--suite", default="suite_v4.json")
    parser.add_argument("--provider", choices=["anthropic", "openai"], default="openai")
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--conditions", nargs="+",
                        choices=["zero_rules", "no_experiments", "random_experiments", "active_experiments"],
                        default=["zero_rules", "no_experiments", "random_experiments", "active_experiments"])
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()

    # Load suite
    with open(args.suite) as f:
        suite = json.load(f)
    print(f"Loaded {len(suite)} tasks from {args.suite}")
    for diff in ["easy", "medium", "hard"]:
        n = sum(1 for t in suite if t["difficulty"] == diff)
        print(f"  {diff}: {n} tasks")

    # Build model caller
    if args.provider == "anthropic":
        call_model = make_anthropic_caller(args.model)
    else:
        call_model = make_openai_caller(args.model)

    condition_results: dict[str, list[dict]] = {}
    condition_summaries: dict[str, dict] = {}
    model_tag = args.model.replace("/", "-")

    # Run each condition
    for cond in args.conditions:
        print(f"\n{'='*50}")
        print(f"Running condition: {cond}")
        print(f"{'='*50}")

        if cond == "zero_rules":
            results = run_zero_rules_condition(suite)
        else:
            ckpt = Path(args.output_dir) / f"ckpt_v4_{model_tag}_{cond}.json"
            results = run_model_condition(suite, call_model, condition=cond,
                                          checkpoint_path=str(ckpt))

        condition_results[cond] = results
        summary = summarize_results(results)
        condition_summaries[cond] = summary

        # Save individual result file
        out_path = Path(args.output_dir) / f"results_v4_{model_tag}_{cond}.json"
        with open(out_path, "w") as f:
            json.dump({
                "model":        args.model,
                "condition":    cond,
                "suite":        args.suite,
                "summary":      summary,
                "results":      results,
            }, f, indent=2)
        print(f"Saved to {out_path}")

    # Final report
    zr_summary = condition_summaries.get("zero_rules", summarize_results(run_zero_rules_condition(suite)))
    print_report(condition_summaries, zr_summary)

    # Save combined report
    report_path = Path(args.output_dir) / f"report_v4_{model_tag}.json"
    with open(report_path, "w") as f:
        json.dump({
            "model":      args.model,
            "suite":      args.suite,
            "conditions": condition_summaries,
        }, f, indent=2)
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
