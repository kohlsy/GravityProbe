"""
Tool API for GravityProbe agent.

Tools exposed to the model:
  get_world_layout()
  get_rule_families()
  run_experiment(object_type, start_x, start_y, velocity_x, velocity_y)
  submit(predictions)

run_experiment has a hard cap of 5 calls per task.
submit is one-shot and irreversible.
"""

from __future__ import annotations
import json
from simulator import (
    simulate,
    GRAVITY_ZONE_VALUES, DRAG_ZONE_VALUES, WIND_ZONE_VALUES, SURFACE_RESTITUTION_VALUES,
)
from world_generator import ZONE_IDS, WALL_IDS

EXPERIMENT_BUDGET = 5

# Allowed prediction values (used both for validation and schema)
VALID_LANDING_BINS    = ["bin_left", "bin_center", "bin_right"]  # or null
VALID_COLLISIONS      = ["wall_left", "wall_right", "wall_top", "wall_bottom"]  # or null
VALID_FINAL_REGIONS   = ["zone_A", "zone_B", "open"]
REQUIRED_PRED_FIELDS  = ["landing_bin", "first_collision", "target_hit", "final_region"]

RULE_FAMILIES_DOC = {
    "gravity_zone": {
        "description": (
            "Overrides gravitational acceleration for objects inside the zone. "
            "Applies instead of the world default_gravity. "
            "Gravity is a per-step acceleration (mass does not affect trajectory)."
        ),
        "applies_to": "zone_id",
        "possible_values": list(GRAVITY_ZONE_VALUES.keys()),
        "value_meanings": {
            "reversed": "gravity points upward [0, +9.8]",
            "left":     "gravity points left [-9.8, 0]",
            "right":    "gravity points right [+9.8, 0]",
            "zero_g":   "no gravity [0, 0]",
        },
    },
    "drag_zone": {
        "description": (
            "Multiplies object velocity each timestep while inside the zone. "
            "Values < 1.0 slow the object down."
        ),
        "applies_to": "zone_id",
        "possible_values": list(DRAG_ZONE_VALUES.keys()),
        "value_meanings": {
            "medium": "velocity multiplied by 0.95 per step",
            "high":   "velocity multiplied by 0.88 per step",
        },
    },
    "wind_zone": {
        "description": (
            "Adds a constant acceleration to objects inside the zone (mass-independent). "
            "Stacks with gravity."
        ),
        "applies_to": "zone_id",
        "possible_values": list(WIND_ZONE_VALUES.keys()),
        "value_meanings": {
            "left":  "acceleration [-8, 0] per step",
            "right": "acceleration [+8, 0] per step",
            "up":    "acceleration [0, +8] per step",
        },
    },
    "surface_restitution": {
        "description": (
            "Modifies the velocity restitution coefficient when an object bounces off a wall. "
            "Replaces the world default_restitution for that wall."
        ),
        "applies_to": "wall_id",
        "possible_values": list(SURFACE_RESTITUTION_VALUES.keys()),
        "value_meanings": {
            "sticky":  "restitution = 0.05 (object nearly stops on contact)",
            "elastic": "restitution = 1.00 (perfectly elastic bounce)",
        },
    },
}

OBJECT_TYPES = ["light", "medium", "heavy"]


class GravityProbeEnv:
    """
    Stateful environment for one GravityProbe task.
    Manages experiment budget and submission.
    """

    def __init__(self, task: dict):
        self._world        = task["world"]
        self._hidden_rules = task["hidden_rules"]
        self._gold         = task["gold"]
        self._experiments_used = 0
        self._submitted    = False
        self._final_score  = None

    # ------------------------------------------------------------------
    # Tool: get_world_layout
    # ------------------------------------------------------------------

    def get_world_layout(self) -> dict:
        """Return the full world config (free call, no budget cost)."""
        return self._world

    # ------------------------------------------------------------------
    # Tool: get_rule_families
    # ------------------------------------------------------------------

    def get_rule_families(self) -> dict:
        """
        Return the possible hidden rule types and their discrete non-default values.
        Does NOT reveal which rules are active in this task.
        """
        return {
            "note": (
                "These are the possible hidden rule types. "
                "Zero or more of these may be active in this task. "
                "Active rules always use one of the listed non-default values."
            ),
            "possible_zone_ids": ZONE_IDS,
            "possible_wall_ids": WALL_IDS,
            "rule_families": RULE_FAMILIES_DOC,
        }

    # ------------------------------------------------------------------
    # Tool: run_experiment
    # ------------------------------------------------------------------

    def run_experiment(
        self,
        object_type: str,
        start_x: float,
        start_y: float,
        velocity_x: float,
        velocity_y: float,
    ) -> dict:
        """
        Run one experiment in the world with hidden rules active.
        Returns the event trace only — no rule hints.

        Budget: {used}/{total} calls remaining.
        """
        if self._submitted:
            return {"error": "Task is already submitted. No further experiments allowed."}

        if self._experiments_used >= EXPERIMENT_BUDGET:
            return {
                "error": f"Experiment budget exhausted ({EXPERIMENT_BUDGET}/{EXPERIMENT_BUDGET} used). "
                         "You must call submit() now."
            }

        if object_type not in OBJECT_TYPES:
            return {"error": f"Invalid object_type '{object_type}'. Choose from {OBJECT_TYPES}."}

        W = self._world["world"]["width"]
        H = self._world["world"]["height"]
        if not (0 <= start_x <= W and 0 <= start_y <= H):
            return {
                "error": f"Start position ({start_x}, {start_y}) outside world bounds "
                         f"[0,{W}] × [0,{H}]."
            }

        self._experiments_used += 1

        result = simulate(
            self._world,
            self._hidden_rules,
            object_type,
            float(start_x),
            float(start_y),
            float(velocity_x),
            float(velocity_y),
        )

        remaining = EXPERIMENT_BUDGET - self._experiments_used

        # Coarse velocity summary (helps infer rules without revealing them directly)
        fvx, fvy = result.final_vel
        final_speed = (fvx ** 2 + fvy ** 2) ** 0.5
        if final_speed < 1.0:
            speed_bucket = "stopped"
        elif final_speed < 30.0:
            speed_bucket = "slow"
        elif final_speed < 150.0:
            speed_bucket = "medium"
        else:
            speed_bucket = "fast"

        if final_speed < 1.0:
            vel_dir = "stopped"
        elif abs(fvx) >= abs(fvy):
            vel_dir = "right" if fvx > 0 else "left"
        else:
            vel_dir = "up" if fvy > 0 else "down"

        return {
            "object_type":        object_type,
            "start":              [start_x, start_y],
            "velocity":           [velocity_x, velocity_y],
            "event_trace":        result.event_trace,
            "final_region":       result.final_region,
            "escape":             result.escape,
            "final_speed_bucket": speed_bucket,
            "final_velocity_dir": vel_dir,
            "budget_remaining":   remaining,
        }

    # ------------------------------------------------------------------
    # Tool: submit
    # ------------------------------------------------------------------

    def submit(self, predictions: dict[str, dict]) -> dict:
        """
        Submit final predictions for all prediction scenarios.
        One-shot (only finalised when format is valid). Returns the final score.

        predictions: {scenario_id: {field: value, ...}, ...}
        """
        if self._submitted:
            return {"error": "Already submitted. Score is final."}

        # --- Format validation (not oracle feedback — reveals only structural errors) ---
        expected_ids = sorted(self._gold.keys())

        if not predictions:
            return {
                "status": "format_error",
                "message": (
                    f"predictions is empty. You must provide predictions for all "
                    f"{len(expected_ids)} scenarios: {expected_ids}. "
                    f"Each needs: {REQUIRED_PRED_FIELDS}."
                ),
            }

        missing_ids = [sid for sid in expected_ids if sid not in predictions]
        if missing_ids:
            return {
                "status": "format_error",
                "message": (
                    f"Missing scenario IDs: {missing_ids}. "
                    f"Required: {expected_ids}."
                ),
            }

        for sid in expected_ids:
            sc = predictions[sid]
            missing_fields = [f for f in REQUIRED_PRED_FIELDS if f not in sc]
            if missing_fields:
                return {
                    "status": "format_error",
                    "message": (
                        f"Scenario '{sid}' is missing fields: {missing_fields}. "
                        f"All 4 are required."
                    ),
                }

            lb = sc.get("landing_bin")
            if lb is not None and lb not in VALID_LANDING_BINS:
                return {
                    "status": "format_error",
                    "message": (
                        f"Scenario '{sid}': landing_bin={lb!r} is invalid. "
                        f"Must be one of {VALID_LANDING_BINS} or null."
                    ),
                }

            fc = sc.get("first_collision")
            if fc is not None and fc not in VALID_COLLISIONS:
                return {
                    "status": "format_error",
                    "message": (
                        f"Scenario '{sid}': first_collision={fc!r} is invalid. "
                        f"Must be one of {VALID_COLLISIONS} or null."
                    ),
                }

            fr = sc.get("final_region")
            if fr not in VALID_FINAL_REGIONS:
                return {
                    "status": "format_error",
                    "message": (
                        f"Scenario '{sid}': final_region={fr!r} is invalid. "
                        f"Must be one of {VALID_FINAL_REGIONS}."
                    ),
                }

            th = sc.get("target_hit")
            if not isinstance(th, bool):
                return {
                    "status": "format_error",
                    "message": (
                        f"Scenario '{sid}': target_hit={th!r} must be a boolean "
                        f"(true or false), not {type(th).__name__}."
                    ),
                }

        # --- Valid submission — finalise ---
        self._submitted = True
        from scorer import score_prediction
        result = score_prediction(self._gold, predictions)
        self._final_score = result
        return result

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def experiments_used(self) -> int:
        return self._experiments_used

    @property
    def submitted(self) -> bool:
        return self._submitted

    @property
    def final_score(self):
        return self._final_score


# ---------------------------------------------------------------------------
# Tool schema (for agent harness tool_use API)
# ---------------------------------------------------------------------------

TOOL_SCHEMAS = [
    {
        "name": "get_world_layout",
        "description": (
            "Returns the world configuration: dimensions, walls, zones, bins, targets, "
            "and object type properties. Call this first to understand the physical setup."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "get_rule_families",
        "description": (
            "Returns the catalogue of possible hidden rule types and their discrete values. "
            "Does NOT reveal which rules are active in this task. "
            "Use this to understand what you are trying to infer."
        ),
        "input_schema": {"type": "object", "properties": {}, "required": []},
    },
    {
        "name": "run_experiment",
        "description": (
            f"Run one experiment in the world. Budget: {EXPERIMENT_BUDGET} calls total. "
            "Returns the event trace (zone_enter, zone_exit, wall_hit, target_hit, bin_land, "
            "stop, escape events) plus coarse final velocity direction and speed bucket. "
            "The hidden rules ARE active — use experiments to infer them. "
            "No correctness feedback is provided before submission."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "object_type": {
                    "type": "string",
                    "enum": OBJECT_TYPES,
                    "description": "Type of object to launch.",
                },
                "start_x": {
                    "type": "number",
                    "description": "Starting x position (0 = left wall, 600 = right wall).",
                },
                "start_y": {
                    "type": "number",
                    "description": "Starting y position (0 = bottom, 500 = top).",
                },
                "velocity_x": {
                    "type": "number",
                    "description": "Initial x velocity (pixels/s). Positive = rightward.",
                },
                "velocity_y": {
                    "type": "number",
                    "description": "Initial y velocity (pixels/s). Positive = upward.",
                },
            },
            "required": ["object_type", "start_x", "start_y", "velocity_x", "velocity_y"],
        },
    },
    {
        "name": "submit",
        "description": (
            "Submit your final predictions for all prediction scenarios. "
            "One-shot and irreversible — you cannot revise after calling this. "
            "Returns your final score."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "predictions": {
                    "type": "object",
                    "description": (
                        "Mapping of scenario_id → predicted field values. "
                        "Must include ALL scenario IDs (scenario_0 … scenario_4). "
                        "Each scenario requires exactly 4 fields with specific allowed values. "
                        "Empty predictions {} will be rejected."
                    ),
                    "additionalProperties": {
                        "type": "object",
                        "properties": {
                            "landing_bin": {
                                "type": ["string", "null"],
                                "enum": ["bin_left", "bin_center", "bin_right", None],
                                "description": "Where the object landed, or null if it did not land in any bin.",
                            },
                            "first_collision": {
                                "type": ["string", "null"],
                                "enum": ["wall_left", "wall_right", "wall_top", "wall_bottom", None],
                                "description": "First wall hit, or null if no wall was hit.",
                            },
                            "target_hit": {
                                "type": "boolean",
                                "description": "true if the object passed through target_A, false otherwise.",
                            },
                            "final_region": {
                                "type": "string",
                                "enum": ["zone_A", "zone_B", "open"],
                                "description": "Zone where the object ended: zone_A, zone_B, or open (not in any zone).",
                            },
                        },
                        "required": ["landing_bin", "first_collision", "target_hit", "final_region"],
                    },
                }
            },
            "required": ["predictions"],
        },
    },
]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import json
    from task_generator import generate_task

    task = generate_task(seed=42, difficulty="medium")
    env = GravityProbeEnv(task)

    layout = env.get_world_layout()
    print(f"World: {layout['world']['width']}×{layout['world']['height']}")

    families = env.get_rule_families()
    print(f"Rule families: {list(families['rule_families'].keys())}")

    # Run 5 experiments (budget)
    for i in range(5):
        res = env.run_experiment("medium", 150 + i*20, 400, 100, -50)
        print(f"Exp {i+1}: budget_remaining={res.get('budget_remaining')} "
              f"events={len(res.get('event_trace', []))}")

    # Budget exhausted
    over = env.run_experiment("light", 300, 400, 0, 0)
    print(f"Over budget: {over.get('error', '')[:60]}")

    # Submit with zero_rules predictions (will likely fail, but tests the path)
    from simulator import simulate_fields
    from world_generator import get_world
    no_rule_world = get_world()
    pred = {}
    for sc in task["scenarios"]:
        fields = simulate_fields(
            no_rule_world, [],
            sc["object_type"], sc["start_x"], sc["start_y"],
            sc["velocity_x"], sc["velocity_y"],
        )
        pred[sc["scenario_id"]] = fields

    score = env.submit(pred)
    print(f"\nZero-rules submission: {score['correct']}/25, pass={score['pass']}")
    print(f"Failure labels: {score['failure_labels']}")

    # Second submit should fail
    second = env.submit(pred)
    print(f"Second submit error: {second.get('error', '')[:60]}")
