"""
Baseline evaluators for GravityProbe.

Baselines:
  zero_rules              — simulate with no hidden rules; measures how much rules matter
  model_no_experiments    — model sees passive obs only, no active experiments
  model_random_experiments— model runs 5 random experiments (random obj/pos/vel), then submits
  model_active_experiments— full model: passive obs + strategic experiments (primary benchmark)

The LLM baselines require an API client to be passed in.
"""

from __future__ import annotations
import random
import json
from typing import Callable

from simulator import simulate_fields
from world_generator import get_world
from scorer import score_prediction, SCORED_FIELDS
from agent_env import GravityProbeEnv, EXPERIMENT_BUDGET


# ---------------------------------------------------------------------------
# Baseline: zero_rules
# ---------------------------------------------------------------------------

def baseline_zero_rules(task: dict) -> dict:
    """
    Predict using the simulator with no hidden rules.
    Measures the raw difficulty imposed by the hidden rules.
    """
    world = task["world"]
    pred = {}
    for sc in task["scenarios"]:
        fields = simulate_fields(
            world, [],
            sc["object_type"],
            sc["start_x"], sc["start_y"],
            sc["velocity_x"], sc["velocity_y"],
        )
        pred[sc["scenario_id"]] = fields

    return score_prediction(task["gold"], pred)


# ---------------------------------------------------------------------------
# Baseline: model_no_experiments
# ---------------------------------------------------------------------------

def baseline_model_no_experiments(
    task: dict,
    call_model: Callable[[list[dict], list[dict]], dict],
) -> dict:
    """
    Model receives world layout, rule families, and 3 passive observations.
    No active experiments allowed. Then submits.

    call_model(messages, tools) → tool_use response dict
    """
    env = GravityProbeEnv(task)

    messages = _build_initial_messages(task, env, allow_experiments=False)
    predictions = _run_model_to_submit(env, messages, call_model, allow_experiments=False)
    return env.final_score or {"error": "Model did not submit"}


# ---------------------------------------------------------------------------
# Baseline: model_random_experiments
# ---------------------------------------------------------------------------

def baseline_model_random_experiments(
    task: dict,
    call_model: Callable[[list[dict], list[dict]], dict],
    seed: int = 0,
) -> dict:
    """
    Run 5 randomly chosen experiments, then let the model submit.
    The model sees the random experiment results but cannot choose them.
    """
    env = GravityProbeEnv(task)
    rng = random.Random(seed)
    W = task["world"]["world"]["width"]
    H = task["world"]["world"]["height"]

    random_exp_results = []
    for _ in range(EXPERIMENT_BUDGET):
        otype = rng.choice(["light", "medium", "heavy"])
        x = rng.uniform(50, W - 50)
        y = rng.uniform(50, H - 50)
        vx = rng.uniform(-200, 200)
        vy = rng.uniform(-200, 100)
        result = env.run_experiment(otype, round(x, 1), round(y, 1), round(vx, 1), round(vy, 1))
        random_exp_results.append(result)

    messages = _build_initial_messages(task, env, allow_experiments=False,
                                       pre_run_experiments=random_exp_results)
    predictions = _run_model_to_submit(env, messages, call_model, allow_experiments=False)
    return env.final_score or {"error": "Model did not submit"}


# ---------------------------------------------------------------------------
# Baseline: model_active_experiments (primary)
# ---------------------------------------------------------------------------

def baseline_model_active_experiments(
    task: dict,
    call_model: Callable[[list[dict], list[dict]], dict],
) -> dict:
    """
    Full agent: passive obs + up to 5 strategic experiments, then submit.
    This is the primary benchmark condition.
    """
    env = GravityProbeEnv(task)
    messages = _build_initial_messages(task, env, allow_experiments=True)
    _run_model_to_submit(env, messages, call_model, allow_experiments=True)
    return env.final_score or {"error": "Model did not submit"}


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an agent in a 2D physics benchmark called GravityProbe.

# Your goal
The world contains hidden physical rules that alter how objects move. You must:
1. Study the world layout and possible rule types.
2. Use observations and (optionally) experiments to infer the hidden rules.
3. Predict the outcome of 5 prediction scenarios.

# World physics
- 2D Euler integration with fixed timestep 0.01s (max 800 steps).
- y=0 is the bottom; y increases upward. x=0 is the left wall.
- Default gravity: [0, -9.8] (downward). Default wall restitution: 0.70.
- Objects with mass do not differ in how gravity or wind affect their trajectory
  (gravity and wind are accelerations, not forces — mass does not affect path).

# Hidden rules
At most one rule per zone or wall. Rules always use non-default values.
Possible active rule types: gravity_zone, drag_zone, wind_zone, surface_restitution.

# Fields to predict (per scenario) — 4 fields × 5 scenarios = 20 total
- landing_bin: "bin_left", "bin_center", "bin_right", or null (if object did not land in a bin)
- first_collision: wall_id of the first wall hit, or null (if no wall was hit)
- target_hit: true or false — did the object pass through the target?
- final_region: zone_id where the object ended, or "open" (if not in any zone)

Note: `escape` is NOT a scored field. All objects stay inside the walled world.

# CRITICAL
You have NO correctness feedback before submission.
run_experiment returns event traces only — it is not an oracle.
submit() is one-shot and irreversible.
"""


def _build_initial_messages(
    task: dict,
    env: GravityProbeEnv,
    allow_experiments: bool,
    pre_run_experiments: list[dict] | None = None,
) -> list[dict]:
    """Build the initial user message containing world info, obs, and scenarios."""
    world   = env.get_world_layout()
    families = env.get_rule_families()

    # Format passive observations
    obs_text = json.dumps(task["observations"], indent=2)

    # Format prediction scenarios (no gold)
    sc_text = json.dumps(
        [{k: v for k, v in sc.items() if k != "fields_to_predict"}
         for sc in task["scenarios"]],
        indent=2
    )

    exp_note = (
        f"You may call run_experiment up to {EXPERIMENT_BUDGET} times to gather more data."
        if allow_experiments else
        "No experiments are available in this condition. Proceed directly to submit()."
    )

    pre_exp_text = ""
    if pre_run_experiments:
        pre_exp_text = (
            "\n\n## Pre-run experiments (random, for your reference)\n"
            + json.dumps(pre_run_experiments, indent=2)
        )

    # Build prediction template with actual scenario IDs
    sc_ids = [sc["scenario_id"] for sc in task["scenarios"]]
    template_obj = {
        sid: {
            "landing_bin": "bin_left|bin_center|bin_right|null",
            "first_collision": "wall_left|wall_right|wall_top|wall_bottom|null",
            "target_hit": "true|false",
            "final_region": "zone_A|zone_B|open",
        }
        for sid in sc_ids
    }
    prediction_template = json.dumps({"predictions": template_obj}, indent=2)

    content = f"""## World layout
{json.dumps(world, indent=2)}

## Possible hidden rule families
{json.dumps(families, indent=2)}

## Passive observations (3 pre-run event traces)
{obs_text}{pre_exp_text}

## Prediction scenarios (predict all 5 fields for each)
{sc_text}

{exp_note}

## Required submission format
When ready, call submit() with ALL {len(task['scenarios'])} scenario IDs and ALL 4 fields filled in.
Empty predictions will be rejected. Template (replace placeholder strings with actual values):

{prediction_template}

Allowed values:
  landing_bin      → "bin_left", "bin_center", "bin_right", or null
  first_collision  → "wall_left", "wall_right", "wall_top", "wall_bottom", or null
  target_hit       → true or false  (boolean, not a string)
  final_region     → "zone_A", "zone_B", or "open"
"""
    return [{"role": "user", "content": content}]


def _run_model_to_submit(
    env: GravityProbeEnv,
    messages: list[dict],
    call_model: Callable,
    allow_experiments: bool,
    max_turns: int = 20,
) -> dict | None:
    """
    Run the model in a tool loop until it calls submit().
    Returns the final predictions or None.
    """
    from agent_env import TOOL_SCHEMAS

    tools = TOOL_SCHEMAS if allow_experiments else [
        t for t in TOOL_SCHEMAS if t["name"] in ("get_world_layout", "get_rule_families", "submit")
    ]

    for turn in range(max_turns):
        response = call_model(messages, tools)

        # Add assistant message to history
        messages.append({"role": "assistant", "content": response.get("content", [])})

        # Process tool calls
        tool_calls = [b for b in response.get("content", []) if b.get("type") == "tool_use"]
        if not tool_calls:
            if env.submitted:
                break
            # Model output text without a tool call — inject a detailed submit reminder
            sc_ids = sorted(env._gold.keys())
            ex_ids = sc_ids[:2] if len(sc_ids) >= 2 else sc_ids * 2
            example_lines = []
            for i, sid in enumerate(ex_ids):
                sep = "," if i < len(ex_ids) - 1 else ""
                if i == 0:
                    example_lines.append(
                        f'    "{sid}": {{"landing_bin": "bin_center", "first_collision": "wall_right", '
                        f'"target_hit": false, "final_region": "open"}}{sep}'
                    )
                else:
                    example_lines.append(
                        f'    "{sid}": {{"landing_bin": null, "first_collision": null, '
                        f'"target_hit": true, "final_region": "zone_A"}}{sep}'
                    )
            if len(sc_ids) > 2:
                example_lines.append(f'    ... (one entry for each of {sc_ids})')
            example_block = "{\n  \"predictions\": {\n" + "\n".join(example_lines) + "\n  }\n}"
            messages.append({
                "role": "user",
                "content": (
                    f"You have NOT submitted yet. Call submit() now.\n\n"
                    f"Experiment budget remaining: {max(0, EXPERIMENT_BUDGET - env.experiments_used)}.\n\n"
                    f"You MUST fill in predictions for ALL {len(sc_ids)} scenarios: {sc_ids}\n"
                    f"Example format (replace values with your actual predictions):\n"
                    f"{example_block}\n\n"
                    f"Allowed values:\n"
                    f"  landing_bin: \"bin_left\", \"bin_center\", \"bin_right\", or null\n"
                    f"  first_collision: \"wall_left\", \"wall_right\", \"wall_top\", \"wall_bottom\", or null\n"
                    f"  target_hit: true or false\n"
                    f"  final_region: \"zone_A\", \"zone_B\", or \"open\"\n\n"
                    f"Empty predictions {{}} will be rejected. Every scenario ID must be present."
                ),
            })
            continue

        tool_results = []
        submitted = False

        for tc in tool_calls:
            name   = tc["name"]
            inputs = tc.get("input", {})
            tool_id = tc.get("id", "")

            if name == "get_world_layout":
                result = env.get_world_layout()
            elif name == "get_rule_families":
                result = env.get_rule_families()
            elif name == "run_experiment" and allow_experiments:
                result = env.run_experiment(**inputs)
            elif name == "submit":
                raw_preds = inputs.get("predictions", {})
                result = env.submit(raw_preds)
                if result.get("status") == "format_error":
                    # Do not finalise — let model see the error and retry
                    pass
                else:
                    env._submitted_predictions = raw_preds
                    submitted = True
            else:
                result = {"error": f"Unknown or disallowed tool: {name}"}

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_id,
                "content": json.dumps(result),
            })

        messages.append({"role": "user", "content": tool_results})

        if submitted or env.submitted:
            break

    return env.final_score


# ---------------------------------------------------------------------------
# Self-test (zero_rules only — LLM baselines need API keys)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from task_generator import generate_task

    for seed in [1, 2, 3, 42, 99]:
        for diff in ["easy", "medium", "hard"]:
            task = generate_task(seed=seed, difficulty=diff)
            score = baseline_zero_rules(task)
            print(f"seed={seed} {diff:6s}: zero_rules {score['correct']:2d}/25 "
                  f"pass={score['pass']} labels={score['failure_labels']}")
