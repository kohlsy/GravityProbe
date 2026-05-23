"""
Scoring for GravityProbe.

Per-field exact match across 5 prediction scenarios × 4 fields = 20 total fields.
`escape` removed: zero_rules achieves 100% on it (all scenarios end inside the walled world).
Headline metric: event-field accuracy = correct / 20 (continuous, not pass/fail).
"""

from __future__ import annotations

SCORED_FIELDS = ["landing_bin", "first_collision", "target_hit", "final_region"]
N_SCENARIOS   = 5
TOTAL_FIELDS  = N_SCENARIOS * len(SCORED_FIELDS)  # 20


def score_prediction(
    gold: dict[str, dict],   # scenario_id → {field → value}
    pred: dict[str, dict],   # scenario_id → {field → value}
) -> dict:
    """
    Compare agent predictions against gold fields.

    Returns:
        {
          "correct":       int,    # total correct fields (max 20)
          "total":         int,    # always 20
          "field_accuracy": float, # correct / 20  — headline metric
          "per_scenario": {
              scenario_id: {
                  "correct": int,
                  "fields": {field: {"gold": v, "pred": v, "match": bool}}
              }
          },
          "per_field_correct": {field: int},   # across all scenarios
          "failure_labels": [str],
        }
    """
    scenario_ids = sorted(gold.keys())
    correct_total = 0
    per_scenario = {}
    wrong_field_types: set[str] = set()
    per_field_correct: dict[str, int] = {f: 0 for f in SCORED_FIELDS}

    for sid in scenario_ids:
        gold_fields = gold[sid]
        pred_fields = pred.get(sid, {})
        scenario_correct = 0
        field_detail = {}

        for f in SCORED_FIELDS:
            g_val = gold_fields.get(f)
            p_val = pred_fields.get(f)
            match = _field_match(f, g_val, p_val)
            field_detail[f] = {"gold": g_val, "pred": p_val, "match": match}
            if match:
                scenario_correct += 1
                per_field_correct[f] += 1
            else:
                wrong_field_types.add(_failure_label(f))

        correct_total += scenario_correct
        per_scenario[sid] = {"correct": scenario_correct, "fields": field_detail}

    total = len(scenario_ids) * len(SCORED_FIELDS)
    failure_labels = sorted(wrong_field_types)

    return {
        "correct":          correct_total,
        "total":            total,
        "field_accuracy":   round(correct_total / total, 4),
        "per_scenario":     per_scenario,
        "per_field_correct": per_field_correct,
        "failure_labels":   failure_labels,
    }


def _field_match(field: str, gold_val, pred_val) -> bool:
    if field in ("landing_bin", "first_collision", "final_region"):
        return gold_val == pred_val
    elif field == "target_hit":
        if pred_val is None:
            return False  # missing/null is never a valid boolean prediction
        if isinstance(pred_val, str):
            pred_val = pred_val.lower() == "true"
        return bool(gold_val) == bool(pred_val)
    return gold_val == pred_val


def _failure_label(field: str) -> str:
    return {
        "landing_bin":     "wrong_bin",
        "first_collision": "wrong_collision",
        "target_hit":      "missed_target",
        "final_region":    "wrong_region",
    }[field]


def compare_field_sets(
    gold: dict[str, dict],
    other: dict[str, dict],
) -> int:
    """Count how many of the 20 fields differ between two field sets."""
    diffs = 0
    for sid in gold:
        for f in SCORED_FIELDS:
            if not _field_match(f, gold[sid].get(f), other.get(sid, {}).get(f)):
                diffs += 1
    return diffs


def count_sensitive_scenarios(
    gold_with_rules: dict[str, dict],
    gold_no_rules: dict[str, dict],
) -> int:
    """Count how many scenarios differ by at least 1 scored field when rules are removed."""
    count = 0
    for sid in gold_with_rules:
        for f in SCORED_FIELDS:
            if not _field_match(
                f,
                gold_with_rules[sid].get(f),
                gold_no_rules.get(sid, {}).get(f),
            ):
                count += 1
                break
    return count


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    gold = {
        "s0": {"landing_bin": "bin_center", "first_collision": "wall_right",
               "target_hit": True,  "final_region": "open"},
        "s1": {"landing_bin": None,         "first_collision": None,
               "target_hit": False, "final_region": "zone_A"},
        "s2": {"landing_bin": "bin_left",   "first_collision": "wall_left",
               "target_hit": False, "final_region": "open"},
        "s3": {"landing_bin": None,         "first_collision": None,
               "target_hit": False, "final_region": "open"},
        "s4": {"landing_bin": "bin_right",  "first_collision": "wall_right",
               "target_hit": True,  "final_region": "open"},
    }

    r = score_prediction(gold, gold)
    print(f"Perfect: correct={r['correct']}/{r['total']}  acc={r['field_accuracy']}")
    assert r["correct"] == 20

    bad = {sid: dict(v) for sid, v in gold.items()}
    bad["s0"]["landing_bin"] = "bin_left"
    bad["s1"]["target_hit"]  = True
    bad["s2"]["final_region"] = "zone_B"
    bad["s3"]["first_collision"] = "wall_right"
    r2 = score_prediction(gold, bad)
    print(f"4 wrongs: correct={r2['correct']}/{r2['total']}  acc={r2['field_accuracy']}")
    assert r2["correct"] == 16

    print("Scorer tests passed.")
