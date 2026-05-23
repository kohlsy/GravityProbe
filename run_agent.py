"""
Agent harness for GravityProbe.

Supports Claude (Anthropic) and OpenAI models.
Runs one or more tasks through the model_active_experiments baseline by default.

Usage:
    python run_agent.py --provider anthropic --model claude-sonnet-4-6 --n-tasks 5
    python run_agent.py --provider openai     --model o3              --n-tasks 5
    python run_agent.py --task-file suite.json --provider anthropic
"""

from __future__ import annotations
import argparse
import json
import os
import time
from pathlib import Path

from task_generator import generate_task
from agent_env import GravityProbeEnv, TOOL_SCHEMAS
from baselines import (
    baseline_zero_rules,
    baseline_model_active_experiments,
    _build_initial_messages,
    _run_model_to_submit,
    SYSTEM_PROMPT,
)
from calibration import generate_suite, run_qa_filters
from scorer import SCORED_FIELDS


# ---------------------------------------------------------------------------
# API clients
# ---------------------------------------------------------------------------

def make_anthropic_caller(model: str):
    import anthropic
    client = anthropic.Anthropic()

    def call_model(messages: list[dict], tools: list[dict]) -> dict:
        response = client.messages.create(
            model=model,
            max_tokens=8096,
            system=SYSTEM_PROMPT,
            messages=messages,
            tools=tools,
        )
        content = []
        for block in response.content:
            if block.type == "text":
                content.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                content.append({
                    "type": "tool_use",
                    "id":    block.id,
                    "name":  block.name,
                    "input": block.input,
                })
        return {"content": content, "stop_reason": response.stop_reason}

    return call_model


def make_openai_caller(model: str):
    from openai import OpenAI
    client = OpenAI()

    def _to_openai_tools(tools: list[dict]) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name":        t["name"],
                    "description": t["description"],
                    "parameters":  t["input_schema"],
                },
            }
            for t in tools
        ]

    def call_model(messages: list[dict], tools: list[dict]) -> dict:
        oai_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for m in messages:
            role = m["role"]
            content = m["content"]

            if isinstance(content, str):
                oai_messages.append({"role": role, "content": content})
                continue

            # List of blocks — determine type by scanning blocks
            text_parts = []
            tool_use_blocks = []
            tool_result_blocks = []

            for block in content:
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(block["text"])
                elif btype == "tool_use":
                    tool_use_blocks.append(block)
                elif btype == "tool_result":
                    tool_result_blocks.append(block)

            if tool_result_blocks:
                # OpenAI: one "tool" message per result (before any following user text)
                for tr in tool_result_blocks:
                    oai_messages.append({
                        "role":         "tool",
                        "tool_call_id": tr["tool_use_id"],
                        "content":      tr["content"],
                    })
                if text_parts:
                    oai_messages.append({"role": "user", "content": "\n".join(text_parts)})
            elif role == "assistant":
                # Assistant turn: may have text + tool_calls
                msg: dict = {"role": "assistant"}
                if text_parts:
                    msg["content"] = "\n".join(text_parts)
                else:
                    msg["content"] = None
                if tool_use_blocks:
                    msg["tool_calls"] = [
                        {
                            "id":   tb["id"],
                            "type": "function",
                            "function": {
                                "name":      tb["name"],
                                "arguments": json.dumps(tb["input"]),
                            },
                        }
                        for tb in tool_use_blocks
                    ]
                oai_messages.append(msg)
            else:
                oai_messages.append({"role": role,
                                     "content": "\n".join(text_parts) if text_parts else ""})

        import time as _time
        response = None
        for attempt in range(8):
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=oai_messages,
                    tools=_to_openai_tools(tools) if tools else None,
                )
                break
            except Exception as e:
                if "rate_limit" in str(e).lower() or "429" in str(e):
                    wait = 2 ** attempt * 5
                    print(f" [rate limit, retry in {wait}s]", end="", flush=True)
                    _time.sleep(wait)
                else:
                    raise
        if response is None:
            raise RuntimeError("Rate limit retries exhausted after 8 attempts")

        choice = response.choices[0]
        content = []
        if choice.message.content:
            content.append({"type": "text", "text": choice.message.content})
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                content.append({
                    "type":  "tool_use",
                    "id":    tc.id,
                    "name":  tc.function.name,
                    "input": json.loads(tc.function.arguments),
                })
        return {"content": content, "stop_reason": choice.finish_reason}

    return call_model


# ---------------------------------------------------------------------------
# Single-task runner
# ---------------------------------------------------------------------------

def run_task(task: dict, call_model, condition: str = "active") -> dict:
    """
    Run one task under the specified condition.
    condition: "active" | "active_experiments" | "no_experiments" | "random" | "random_experiments"
    """
    import random as _random
    env = GravityProbeEnv(task)
    allow_exp = condition in ("active", "active_experiments")
    is_random = condition in ("random", "random_experiments")

    pre_run = None
    if is_random:
        from agent_env import EXPERIMENT_BUDGET
        rng = _random.Random(task.get("seed", 0))
        W = task["world"]["world"]["width"]
        H = task["world"]["world"]["height"]
        pre_run = []
        for _ in range(EXPERIMENT_BUDGET):
            otype = rng.choice(["light", "medium", "heavy"])
            x = rng.uniform(50, W - 50)
            y = rng.uniform(50, H - 50)
            vx = rng.uniform(-200, 200)
            vy = rng.uniform(-200, 100)
            pre_run.append(env.run_experiment(otype, round(x, 1), round(y, 1), round(vx, 1), round(vy, 1)))

    messages = _build_initial_messages(task, env, allow_experiments=allow_exp,
                                       pre_run_experiments=pre_run)

    t0 = time.time()
    _run_model_to_submit(env, messages, call_model, allow_experiments=allow_exp)
    elapsed = round(time.time() - t0, 2)

    from scorer import TOTAL_FIELDS
    score = env.final_score or {
        "correct": 0, "total": TOTAL_FIELDS, "field_accuracy": 0.0,
        "failure_labels": ["no_submission"],
    }

    zero_score = baseline_zero_rules(task)

    return {
        "task_id":             task["task_id"],
        "difficulty":          task["difficulty"],
        "seed":                task["seed"],
        "hidden_rules":        task["hidden_rules"],
        "condition":           condition,
        "correct":             score["correct"],
        "total":               score["total"],
        "field_accuracy":      score.get("field_accuracy", 0.0),
        "failure_labels":      score.get("failure_labels", []),
        "zero_rules_correct":  zero_score["correct"],
        "zero_rules_accuracy": zero_score.get("field_accuracy", 0.0),
        "vs_zero_rules":       round(score.get("field_accuracy", 0.0) - zero_score.get("field_accuracy", 0.0), 4),
        "elapsed_s":           elapsed,
        "experiments_used":    env.experiments_used,
        "submitted_predictions": getattr(env, "_submitted_predictions", None),
        "per_field_correct":   score.get("per_field_correct", {}),
        "per_scenario":        score.get("per_scenario", {}),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="GravityProbe agent harness")
    parser.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    parser.add_argument("--model", default="claude-sonnet-4-6")
    parser.add_argument("--condition", choices=["active", "no_experiments", "random"],
                        default="active")
    parser.add_argument("--n-tasks", type=int, default=5,
                        help="Number of tasks from a generated suite")
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard", "all"],
                        default="all")
    parser.add_argument("--start-seed", type=int, default=2000)
    parser.add_argument("--task-file", type=str, default=None,
                        help="JSON file with pre-generated tasks; overrides n-tasks/seed")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSON results file (default: results_<model>.json)")
    args = parser.parse_args()

    # Build model caller
    if args.provider == "anthropic":
        call_model = make_anthropic_caller(args.model)
    else:
        call_model = make_openai_caller(args.model)

    # Load or generate tasks
    if args.task_file:
        with open(args.task_file) as f:
            tasks = json.load(f)
        print(f"Loaded {len(tasks)} tasks from {args.task_file}")
    else:
        n = args.n_tasks
        if args.difficulty == "all":
            easy = medium = hard = max(1, n // 3)
        else:
            easy   = n if args.difficulty == "easy"   else 0
            medium = n if args.difficulty == "medium" else 0
            hard   = n if args.difficulty == "hard"   else 0

        print(f"Generating suite: {easy} easy + {medium} medium + {hard} hard tasks …")
        tasks = generate_suite(
            n_easy=easy, n_medium=medium, n_hard=hard,
            start_seed=args.start_seed, max_candidates=1000, verbose=False,
        )
        print(f"Suite ready: {len(tasks)} tasks")

    # Run
    results = []
    for i, task in enumerate(tasks):
        print(f"\n[{i+1}/{len(tasks)}] {task['task_id']} …", end=" ", flush=True)
        result = run_task(task, call_model, condition=args.condition)
        results.append(result)
        acc = result['field_accuracy']
        zr  = result['zero_rules_accuracy']
        delta = result['vs_zero_rules']
        sign = "+" if delta >= 0 else ""
        print(f"{result['correct']}/{result['total']}  acc={acc:.2f}  zr={zr:.2f}  Δ={sign}{delta:.2f}  "
              f"exp={result['experiments_used']} t={result['elapsed_s']}s")

    # Summary — field accuracy is the headline metric
    avg_acc    = sum(r["field_accuracy"]      for r in results) / len(results) if results else 0
    avg_zr_acc = sum(r["zero_rules_accuracy"] for r in results) / len(results) if results else 0
    avg_delta  = avg_acc - avg_zr_acc
    sign = "+" if avg_delta >= 0 else ""
    print(f"\n{'='*60}")
    print(f"Model: {args.model}  Condition: {args.condition}")
    print(f"Tasks: {len(results)}")
    print(f"Field accuracy:        {avg_acc:.3f}  ({avg_acc*100:.1f}%)")
    print(f"Zero_rules baseline:   {avg_zr_acc:.3f}  ({avg_zr_acc*100:.1f}%)")
    print(f"Model vs zero_rules:   {sign}{avg_delta:.3f}  ({sign}{avg_delta*100:.1f} pp)")
    print(f"{'='*60}")

    # Save
    out_path = args.output or f"results_{args.model.replace('/', '-')}_{args.condition}.json"
    out = {
        "model":              args.model,
        "provider":           args.provider,
        "condition":          args.condition,
        "n_tasks":            len(results),
        "avg_field_accuracy": round(avg_acc, 4),
        "avg_zero_rules_acc": round(avg_zr_acc, 4),
        "avg_vs_zero_rules":  round(avg_delta, 4),
        "results":            results,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
