# GravityProbe

**GravityProbe tests whether frontier models can infer hidden physical laws from experiments and use them to predict unseen trajectories.**

A no-oracle benchmark for scientific reasoning. The model is placed inside a 2D physics world with hidden rules governing object motion. It must design experiments, observe outcomes, hypothesize what rules are active, and predict the trajectories of five new scenarios — all without any correctness feedback before final submission.

**Results on suite_v4 (15 tasks):**

| Model | Condition | Field Accuracy | vs Zero-Rules |
|-------|-----------|---------------|---------------|
| gpt-4o | active_experiments | 42.0% | +1.7 pp |
| claude-sonnet-4-6 | active_experiments | **74.0%** | **+33.7 pp** |

Zero-rules baseline: **40.3%** (target range: 30–45% ✓)

---

## What It Tests

Physics simulators obey rules. Hidden rules change outcomes. A model that can only pattern-match will predict trajectories as if no rules exist — scoring around 40%. A model that can actually do science — form hypotheses, design informative experiments, update beliefs, and commit to predictions — will score substantially higher.

GravityProbe isolates this by measuring four conditions:

- **Zero-rules**: simulate with no hidden rules. The lower bound.
- **No experiments**: model sees observations only, no active information gathering.
- **Random experiments**: model sees 5 pre-run experiments it didn't choose.
- **Active experiments**: model designs and runs up to 5 experiments, then predicts.

The gap between `active` and `zero_rules` is the benchmark's core signal. A model that gets no benefit from experiments (+1.7pp, gpt-4o) is not doing science. A model that gains +33.7pp (claude-sonnet-4-6) is.

---

## Quick Start

```bash
pip install openai anthropic

# Generate a 15-task suite (5 easy + 5 medium + 5 hard)
python generate_suite_v4.py --n-easy 5 --n-medium 5 --n-hard 5 --output suite_v4.json

# Run all four conditions on OpenAI
export OPENAI_API_KEY=sk-proj-...
python run_four_conditions.py --suite suite_v4.json --provider openai --model gpt-4o

# Run all four conditions on Anthropic
export ANTHROPIC_API_KEY=sk-ant-...
python run_four_conditions.py --suite suite_v4.json --provider anthropic --model claude-sonnet-4-6

# Run a specific condition only
python run_four_conditions.py --suite suite_v4.json --provider anthropic --model claude-sonnet-4-6 \
  --conditions active_experiments
```

Results are saved to `results_v4_<model>_<condition>.json` and a combined `report_v4_<model>.json`. A comparison table is printed at the end.

---

## Files

| File | Role |
|------|------|
| `simulator.py` | 2D physics engine with hidden rule support |
| `world_generator.py` | World layout (zones, walls, bins, target) |
| `task_generator.py` | Task generation: observations, prediction scenarios, zone-deep seeding |
| `calibration.py` | Suite generator with 6 QA filters |
| `agent_env.py` | Tool environment (get_world_layout, get_rule_families, run_experiment, submit) |
| `baselines.py` | All four condition baselines + system prompt |
| `run_agent.py` | Agent harness for Claude (Anthropic) and GPT (OpenAI) |
| `run_four_conditions.py` | Runs all four conditions, saves results, prints comparison table |
| `generate_suite_v4.py` | CLI to generate and validate a task suite |
| `scorer.py` | Per-field, per-scenario scoring |
| `suite_v4.json` | Pre-generated 15-task benchmark suite |
| `presentation.html` | Full results presentation |

---

## The World

Every task takes place in the same 600×500 pixel world:

```
┌─────────────────────── wall_top ───────────────────────┐
│                                                         │
│  ┌──── zone_A ────┐           ┌──── zone_B ────┐       │
│  │  x: 50–250     │           │  x: 350–550    │       │
│  │  y: 300–490    │           │  y: 200–420    │       │
│  └────────────────┘           └────────────────┘       │
│                    ⊙ target_A (300, 250, r=25)         │
│  wall_left                              wall_right      │
│  [bin_left]      [bin_center]      [bin_right]         │
└──────────────── wall_bottom (y=0) ─────────────────────┘
```

- **Timestep**: dt = 0.01s, max 500 steps
- **Object types**: light, medium, heavy (mass affects drag zone response)
- **Default gravity**: [0, −9.8] per step

### Hidden Rule Types

Zero to three hidden rules are active per task. The model is told what rule families exist, but not which are active.

| Type | Applies to | Possible values |
|------|-----------|-----------------|
| `gravity_zone` | zone_A or zone_B | `reversed` (↑9.8), `left` (←9.8), `right` (→9.8), `zero_g` |
| `drag_zone` | zone_A or zone_B | `medium` (×0.95/step), `high` (×0.88/step) |
| `wind_zone` | zone_A or zone_B | `left` (−8 accel), `right` (+8 accel), `up` (+8 accel) |
| `surface_restitution` | any wall | `sticky` (restitution 0.05), `elastic` (restitution 1.00) |

**Difficulty** is determined by how many rules are active: easy (1), medium (2), hard (3).

---

## The Task

For each task the agent receives:

1. **World layout** — full world config including zone positions, bin locations, and target
2. **Rule families** — catalogue of possible hidden rule types (not which are active)
3. **Passive observations** — pre-run trajectories: 1 control (outside all zones) + 1 per active rule zone
4. **Prediction scenarios** — 5 (object_type, start_x, start_y, velocity_x, velocity_y) tuples

The agent must predict four fields for each of the 5 scenarios:

| Field | Values | Notes |
|-------|--------|-------|
| `landing_bin` | `bin_left`, `bin_center`, `bin_right`, `null` | null if ball escapes, stops in zone, or hits a wall first |
| `first_collision` | `wall_left`, `wall_right`, `wall_top`, `wall_bottom`, `null` | First wall contact only |
| `target_hit` | `true`, `false` | Did ball pass through target_A (r=25 circle at 300,250)? |
| `final_region` | `zone_A`, `zone_B`, `open` | Where ball ends its trajectory |

**Total score: 4 fields × 5 scenarios = 20 points per task.**

---

## Tools

In the `active_experiments` condition the agent has four tools:

| Tool | Budget | Returns | What it reveals |
|------|--------|---------|-----------------|
| `get_world_layout()` | Free | Full world config | Zones, walls, bins, target, object properties |
| `get_rule_families()` | Free | Rule catalogue | Possible types and values — not which are active |
| `run_experiment(obj, x, y, vx, vy)` | **5 calls** | Event trace + speed/direction | Hidden rules ARE active — infer from behavior |
| `submit(predictions)` | Once | Final score | Revealed only after submission |

`run_experiment` returns an event trace (zone_enter, zone_exit, wall_hit, target_hit, bin_land, stop, escape) plus a coarse `final_speed_bucket` (stopped/slow/medium/fast) and `final_velocity_dir` (left/right/up/down). It does not reveal which rule caused what.

Critically absent: no correctness feedback, no rule hints, no "you're on the right track" signal of any kind before `submit()`.

---

## Scoring

```python
field_accuracy = correct_fields / 20   # 20 = 4 fields × 5 scenarios
zero_rules_accuracy = simulate_with_no_rules / 20
vs_zero_rules = field_accuracy - zero_rules_accuracy
```

The benchmark reports per-field, per-difficulty, and per-condition breakdowns. The primary signal is `active_experiments field_accuracy` and `active − zero_rules`.

---

## Task Generation

Each task is generated and validated through a 6-filter QA pipeline:

### Generation

1. **World** is fixed (same layout for all tasks; only hidden rules vary)
2. **Hidden rules** are sampled: 1–3 rules from the rule family catalogue, one per zone/wall
3. **Passive observations** are seeded: 1 control trajectory (outside all zones) + 1 per active rule zone (starting inside the zone with low velocity)
4. **Prediction scenarios** use *zone-deep seeding*: scenarios start inside active rule zones with low velocity, ensuring the rule has maximum time to affect the trajectory

Zone-deep seeding (the key v4 innovation):
```
start: inside active zone with 35px margin
velocity: vx ∈ (−120, 120), vy ∈ (−50, 50), speed ≥ 60 px/s
require: ≥ 2 scored fields differ from zero-rules simulation
```

This ensures hidden rules visibly change outcomes — earlier versions had trajectories clipping zones briefly, making the rule nearly undetectable.

### QA Filters (all must pass)

| Filter | Threshold | Purpose |
|--------|-----------|---------|
| `zero_rules` | ≤ 9/20 correct (≤45%) | Rules must materially change outcomes |
| `sensitivity` | ≥ 8 total field diffs | Rules must be strongly causal across the scenario set |
| `zone_coverage` | ≥ 3/5 scenarios visit rule zones | Predictions must be relevantly affected |
| `target_balance` | Not all same target_hit value | Prevents trivial correct guessing |
| `boundary` (DT stability) | Identical at dt=0.01 and dt=0.005 | No physics instability |
| `obs_exposure` | ≥ 5 steps inside rule zone per observation | Observations must be informative |

**Acceptance rate**: ~18% of seeds pass all filters. With `--max-candidates 2000`, generating a 15-task suite takes ~4 minutes.

---

## Results

### suite_v4 — gpt-4o

| Condition | Accuracy | vs Zero-Rules | Avg Experiments |
|-----------|----------|---------------|-----------------|
| zero_rules | 40.3% | — | — |
| no_experiments | 35.7% | −4.7 pp | 0 |
| random_experiments | ~37.5% | ~−2.8 pp | 5.0 |
| **active_experiments** | **42.0%** | **+1.7 pp** | 4.9 |

Per-field (active): `landing_bin` 30.7% · `first_collision` 29.3% · `target_hit` 61.3% · `final_region` 46.7%

### suite_v4 — claude-sonnet-4-6

| Condition | Accuracy | vs Zero-Rules | Avg Experiments |
|-----------|----------|---------------|-----------------|
| zero_rules | 40.3% | — | — |
| no_experiments | 39.0% | −1.3 pp | 0 |
| random_experiments | 62.7% | +22.3 pp | 5.0 |
| **active_experiments** | **74.0%** | **+33.7 pp** | 5.0 |

Per-field (active): `landing_bin` 65.3% · `first_collision` 80.0% · `target_hit` 81.3% · `final_region` 69.3%

### Key findings

- **`final_region` is the benchmark's core signal**: zero_rules scores 17.3% (barely above random on a 3-class problem). claude-sonnet reaches 69.3% (+52pp). This field is nearly impossible to get right without discovering the hidden drag/gravity rules — and experiments directly inform it.
- **gpt-4o gets almost no benefit from active experiments** (+1.7pp vs zero_rules). Both models use all 5 experiments. The gap is not effort — it's whether the model can reason from experimental evidence.
- **The benchmark discriminates**: sonnet's hard-task score (69%) exceeds gpt-4o's easy-task score (40%).
- **Hardest rule to detect**: `drag_zone:medium` (0.95× velocity per step). The ball slows gradually rather than stopping abruptly, making it nearly indistinguishable from default physics in short trajectories.

---

## Honest Caveats

- 15 tasks is a small sample. Wide confidence intervals on all numbers.
- claude-sonnet scores 74% — potentially hitting ceiling on easy tasks (3 × 20/20). Harder tasks or tighter experiment budgets needed for frontier ceiling.
- gpt-4o's near-zero benefit from experiments is puzzling and warrants further investigation (prompt sensitivity? tool use quality?).
- `random_experiments` run for gpt-4o missing 1 task (rate limit on `task_1019_hard`; 14/15 complete).

---

## Checklist

- [x] Deterministic judge — no LLM evaluator, pure simulation comparison
- [x] No oracle feedback before submission
- [x] Zero-rules baseline calibrated to 30–45% (achieved: 40.3%)
- [x] Rules change ≥ 8/20 fields per task (QA enforced)
- [x] Four-condition design isolates experiment design from experiment use
- [x] Checkpointed runs — resume from partial results on rate limit failures
- [x] Results saved as JSON with per-field and per-scenario breakdowns
- [x] Infinite task generation (seed space × rule combinations × difficulty levels)
