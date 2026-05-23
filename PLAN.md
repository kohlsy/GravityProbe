# PhysicsBench — Implementation Plan

**Core idea:** A frontier agent is placed in a deterministic 2D physics world with hidden physical rules. It receives passive observations, can run active experiments, and must predict event outcomes for hidden test scenarios. Reward is deterministic event-prediction accuracy against the simulator.

---

## 1. Environment Family

A 2D continuous-coordinate world containing:
- **Objects**: balls of 3 types (light, medium, heavy) with fixed known radii
- **Zones**: labeled rectangular regions where hidden rules may apply
- **Walls**: bounding box + optional internal walls with surface modifiers
- **Targets**: labeled circular regions (hit = boolean event)
- **Bins**: labeled collection zones (usually at bottom or sides)

The agent always knows the world geometry (zone locations, bin locations, wall positions). It does NOT know which physical rules are active inside zones or on surfaces.

World size: 600 × 500 units. Objects are point-masses with radius for collision only.

---

## 2. Hidden Rule Schema

Six rule families. Each task activates a subset:

```
1. gravity_zone      — inside zone, gravity vector is (gx, gy) instead of default (0, -9.8)
                       e.g. reversed: (0, +9.8), sideways: (+5, 0), zero-g: (0, 0)

2. drag_zone         — inside zone, velocity multiplied by coefficient c ∈ [0.85, 0.98] per step
                       causes visible deceleration without directional change

3. wind_zone         — inside zone, constant force (fx, fy) added each step
                       e.g. rightward push: (+8, 0)

4. mass_multiplier   — object-type specific: light/medium/heavy mass scaled by factor
                       e.g. light balls behave as if 5× heavier (fall faster, bounce less)

5. surface_restitution — wall-specific: collision restitution coefficient
                         elastic = 1.0 (perfect bounce), sticky = 0.1 (near-dead stop)
                         default known restitution is 0.7

6. zone_restitution  — zone boundary or floor within zone acts as surface with custom restitution
```

Hidden rule config (never shown to agent):
```json
{
  "hidden_rules": [
    {"type": "gravity_zone",       "zone_id": "zone_A", "gravity": [0, 9.8]},
    {"type": "drag_zone",          "zone_id": "zone_B", "coefficient": 0.93},
    {"type": "mass_multiplier",    "object_type": "light", "multiplier": 4.0},
    {"type": "surface_restitution","wall_id": "wall_right", "restitution": 1.0}
  ]
}
```

Easy tasks: 1 active rule
Medium tasks: 2 active rules (different types)
Hard tasks: 3–4 active rules (interacting, including object-specific + zone + surface)

---

## 3. World Config Schema

Shown to agent in full at task start:

```json
{
  "world": {
    "width": 600, "height": 500,
    "default_gravity": [0, -9.8],
    "default_restitution": 0.7,
    "timestep": 0.01,
    "max_steps": 800
  },
  "object_types": {
    "light":  {"mass": 1.0,  "radius": 8},
    "medium": {"mass": 3.0,  "radius": 10},
    "heavy":  {"mass": 8.0,  "radius": 13}
  },
  "walls": [
    {"id": "wall_left",   "x": 0,   "y1": 0, "y2": 500},
    {"id": "wall_right",  "x": 600, "y1": 0, "y2": 500},
    {"id": "wall_top",    "y": 500, "x1": 0, "x2": 600},
    {"id": "wall_bottom", "y": 0,   "x1": 0, "x2": 600}
  ],
  "zones": [
    {"id": "zone_A", "x1": 100, "y1": 300, "x2": 300, "y2": 500, "label": "upper-left region"},
    {"id": "zone_B", "x1": 350, "y1": 200, "x2": 550, "y2": 400, "label": "right-center region"}
  ],
  "bins": [
    {"id": "bin_left",   "x1": 0,   "x2": 200, "y1": 0, "y2": 20, "label": "left bin"},
    {"id": "bin_center", "x1": 200, "x2": 400, "y1": 0, "y2": 20, "label": "center bin"},
    {"id": "bin_right",  "x1": 400, "x2": 600, "y1": 0, "y2": 20, "label": "right bin"}
  ],
  "targets": [
    {"id": "target_A", "x": 300, "y": 250, "radius": 25, "label": "target A"}
  ]
}
```

The agent receives this config via `get_world_layout()`. Zones are labeled but their hidden effects are not disclosed.

---

## 4. Custom Deterministic Simulator

Single-file Python simulator. No Pymunk, no Box2D. Euler integration with fixed timestep.

### State per object
```
position: (x, y)
velocity: (vx, vy)
object_type: light | medium | heavy
```

### Step function (per timestep dt)
```
1. Determine active zones: which zones contain current position
2. Compute net gravity: default_gravity + sum of gravity_zone overrides for active zones
3. Compute net drag: product of drag coefficients for active zones (multiplicative)
4. Compute wind: sum of wind forces for active zones
5. net_force = gravity * mass + wind_force * mass_multiplier
6. velocity += (net_force / effective_mass) * dt
7. velocity *= drag_coefficient  (if in drag zone)
8. position += velocity * dt
9. Check wall collisions:
   - detect crossing, resolve position to boundary
   - apply restitution: vn_new = -vn * restitution (normal component)
   - tangential component unchanged
10. Extract events: zone enter/exit, wall hit, target hit, bin entry
11. Stop condition: |velocity| < 0.5 AND object resting on surface
```

### Determinism guarantees
- Fixed timestep (no adaptive integration)
- No floating-point randomness (all seeds via task config only)
- Zone boundary: object is "in zone" if center is strictly inside rectangle
- Simultaneous zone membership: all active zone effects applied additively
- Collision resolution: position snapped to wall surface before velocity update

### Multi-zone conflict resolution
- Gravity zones: override stacks additively (rare by design — zones non-overlapping for easy/medium)
- Hard tasks may have overlapping zones; both gravity effects sum

---

## 5. Passive Observation Generator

Generate 3–5 observations per task. Each is a pre-run simulation with a chosen initial condition designed to be informative but not conclusive.

**Observation selection strategy:**
- At least one observation uses each active zone
- At least one observation uses each object type present in test scenarios
- Observations chosen to reveal some structure but not fully disambiguate all rules

**Format shown to agent:**
```
Observation 2:
  Object: medium ball
  Launch: position (80, 480), velocity (200, -50)
  Event trace:
    t=0.21s  — entered zone_A
    t=0.44s  — hit wall_right (bounce #1)
    t=0.71s  — exited zone_A
    t=1.02s  — landed in bin_center
  Final position: (312, 8)
```

Event traces omit zone effects explicitly. The agent sees WHAT happened, not WHY.

**Observation diversity guarantee:** seed-controlled selection ensures observations don't all trivially reveal the rule. At least one observation should be ambiguous (consistent with 2+ rule hypotheses).

---

## 6. Active Experiment Tool API

Five tools available to the agent:

```
get_world_layout()
  → Returns full world config (zones, bins, walls, targets, object types)
  → Available at any time, always returns same result

get_rule_families()
  → Returns list of possible hidden rule types with parameter ranges
  → Does NOT say which are active
  → Example: ["gravity_zone (gravity vector)", "drag_zone (coefficient 0.85–0.98)", ...]

run_experiment(object_type, start_x, start_y, velocity_x, velocity_y)
  → Runs one simulation with given initial conditions
  → Returns: event trace (same format as passive observations)
  → Does NOT return: trajectory coordinates, hidden rules, or any hint about why
  → Budget: 5–8 calls per task (hard-capped, returns error if exceeded)

submit(predictions)
  → One-shot submission of predicted event fields for all test scenarios
  → Returns final score only after call
  → Irreversible

```

Experiment return format:
```json
{
  "object_type": "light",
  "start": [80, 450],
  "velocity": [300, 0],
  "event_trace": [
    {"t": 0.18, "event": "zone_enter", "zone": "zone_A"},
    {"t": 0.31, "event": "wall_hit",   "wall": "wall_right", "bounce_n": 1},
    {"t": 0.55, "event": "zone_exit",  "zone": "zone_A"},
    {"t": 0.89, "event": "bin_land",   "bin": "bin_center"}
  ],
  "stopped": true,
  "final_position": [318, 9]
}
```

Deliberately absent:
- No `reveal_rules()` tool
- No `check_hypothesis(rule)` tool
- No trajectory coordinates (only events)
- No score preview before submit

---

## 7. Hidden Test Scenario Generator

Each task has 3–6 test scenarios. Generated at task-creation time, gold answers computed by simulator.

```json
{
  "test_scenarios": [
    {
      "id": "ts_001",
      "object_type": "heavy",
      "start_x": 50, "start_y": 460,
      "velocity_x": 250, "velocity_y": -30,
      "query_fields": ["landing_bin", "number_of_bounces", "target_hit"]
    },
    {
      "id": "ts_002",
      "object_type": "light",
      "start_x": 400, "start_y": 420,
      "velocity_x": -100, "velocity_y": -80,
      "query_fields": ["landing_bin", "first_collision", "escape"]
    }
  ]
}
```

**Gold answers** (computed by simulator, never shown to agent):
```json
{
  "ts_001": {
    "landing_bin": "center bin",
    "number_of_bounces": 2,
    "target_hit": false
  },
  "ts_002": {
    "landing_bin": null,
    "first_collision": "wall_right",
    "escape": true
  }
}
```

**Scenario selection guarantees:**
- At least one scenario exercises each active hidden rule
- Scenarios are diverse in object type (where possible)
- At least one scenario is ambiguous without correctly inferring all hidden rules

---

## 8. Event-Trace Extractor

Runs after simulation completes. Derives high-level event fields from raw simulation log:

```
landing_bin       → which bin_id the object entered (or null if none)
first_collision   → first wall_id hit (or null if no wall hit)
target_hit        → boolean, whether object passed through any target circle
final_region      → which zone_id the object is in when stopped (or "open" if none)
number_of_bounces → count of wall_hit events
escape            → boolean, whether object left world bounds without hitting bin
```

Each field independently verifiable. No ambiguity in extractor logic — all rules are deterministic.

---

## 9. Scoring Function

```
per_field_score: exact match (categorical fields), ±0 tolerance (booleans/categoricals)
  number_of_bounces: ±1 tolerance allowed (edge cases at zone boundaries)

task_score = sum(correct_fields) / total_fields across all test scenarios

pass_threshold = 0.85 (easy/medium), 0.90 (hard)
```

Failure labels (mechanically derived, not rubric):
```
wrong_bin          — predicted wrong landing bin
wrong_bounce_count — off by >1 on bounce count
missed_target      — wrong target_hit prediction
wrong_region       — wrong final_region
wrong_escape       — wrong escape/no-escape
rule_blindness     — meta-label: model's submitted predictions consistent with
                     zero hidden rules (ignored all zone effects)
interaction_failure — predictions consistent with individual rules but not their
                     combined effect (inferred rules correctly in isolation, 
                     failed at composition)
```

The last two failure labels require comparing the agent's predictions against what a "no-hidden-rules" simulator would produce and a "single-rule" simulator would produce.

---

## 10. Agent Harness

```
Step 1: System prompt (once)
  — Explains world format, rule families, task structure
  — Explains tool API, experiment budget, submission format
  — Emphasizes: no feedback before submission, experiments only return event traces

Step 2: User message (once)
  — World config (zones, bins, walls, targets, object types)
  — 3–5 passive observations (pre-run event traces)
  — List of test scenarios with query fields (no gold answers)

Step 3: Tool loop
  — Agent calls get_world_layout(), get_rule_families() freely
  — Agent calls run_experiment() up to budget cap
  — Agent reasons about which rules are active
  — Agent calls submit(predictions) when confident

Step 4: Scoring
  — Simulator runs gold answers for test scenarios
  — Event extractor derives fields
  — Score computed field by field
  — Failure labels applied
```

Trajectory saved: all tool calls, all experiment results, final predictions, score, failure labels.

---

## 11. Difficulty Knobs

| Knob | Easy | Medium | Hard |
|------|------|--------|------|
| Active hidden rules | 1 | 2 (different types) | 3–4 (interacting) |
| Rule types | zone-only | zone + surface | zone + surface + object-specific |
| Zones | 1–2, non-overlapping | 2–3, non-overlapping | 3–4, may overlap |
| Passive observations | 5 | 4 | 3 |
| Experiment budget | 8 | 6 | 5 |
| Test scenarios | 3 (2 fields each) | 4 (3–4 fields each) | 5–6 (5–6 fields each) |
| Object type diversity | same type only | 2 types | all 3 types |
| Internal walls | none | 0–1 | 1–2 |

Compositional hardness mechanism: object-specific mass multiplier + zone gravity + sticky wall all interact. A heavy ball in a drag zone with reversed gravity near a sticky wall behaves completely differently from a light ball in the same setup. Agent must design experiments varying both object type AND zone coverage to disentangle effects.

---

## 12. Failure Labels

```
wrong_bin             — landing bin prediction incorrect
wrong_bounce_count    — bounce count off by >1
missed_target         — target hit/miss wrong
wrong_region          — final region wrong
wrong_escape          — escape prediction wrong
rule_blindness        — predictions match zero-hidden-rules baseline exactly
                        (model didn't infer any rules)
partial_rule_inference — predictions match single-rule inference but miss interaction
interaction_failure   — correctly inferred each rule individually but failed to 
                        compose their effects
poor_experiment_design — model used all budget on same zone/object type, 
                         failed to isolate effects (detectable from trajectory)
```

The last three are what make this interesting for training signal — they tell you WHERE in the scientific reasoning chain the model broke down.

---

## 13. Three Concrete Example Tasks

### Example 1 — Easy (single hidden rule)

**Hidden rule:** `gravity_zone` on zone_A — gravity reversed to (0, +9.8)

**World:** zone_A covers x∈[100,300], y∈[300,500] (upper-left). Three bins at bottom.

**Passive observations (5):**
- Medium ball, launched from (50, 200) with rightward velocity → normal arc, lands in left bin (doesn't enter zone_A)
- Medium ball, launched from (150, 250) upward into zone_A → enters zone_A, deflects UP, hits ceiling, bounces down, lands in center bin (unexpected)
- Light ball, launched from (200, 150) into zone_A → deflects upward dramatically, escapes through top if fast enough

**What happened:** any object entering zone_A gets pushed UP instead of falling. Agent needs 2-3 experiments to confirm direction and magnitude.

**Test scenarios (3):**
- Heavy ball, (80, 400), rightward — query: landing_bin, number_of_bounces
- Light ball, (200, 380), downward into zone_A — query: escape, first_collision
- Medium ball, (400, 300), no zone — query: landing_bin, target_hit

**Pass/fail:** easy to get 2/3 right with minimal experimentation. Needs correct zone reasoning for all 3.

---

### Example 2 — Medium (two interacting rules)

**Hidden rules:**
1. `drag_zone` on zone_B (center-right) — coefficient 0.91 per step
2. `wind_zone` on zone_C (bottom strip) — force (+12, 0) rightward

**World:** zone_B covers x∈[300,500], y∈[200,400]. zone_C covers x∈[0,600], y∈[0,100].

**Passive observations (4):**
- Medium ball through zone_B → noticeably slower exit than expected, shorter horizontal range
- Light ball through zone_C near bottom → curves rightward before landing
- Heavy ball through both zones → slowed by drag, then pushed right near floor
- Medium ball avoiding both zones → normal trajectory (control observation)

**Inferential challenge:** drag and wind are easily confused — both change expected landing position. Agent needs experiments varying zone coverage to disentangle.

**Test scenarios (4):**
- Light ball starting in zone_B, low velocity — query: landing_bin, number_of_bounces, final_region
- Heavy ball launched high, crosses zone_B then zone_C — query: landing_bin, target_hit, escape
- Medium ball, no zone coverage — query: landing_bin, first_collision
- Light ball, zone_C only — query: landing_bin, number_of_bounces

---

### Example 3 — Hard (three interacting rules, object-specific)

**Hidden rules:**
1. `gravity_zone` on zone_A — gravity sideways (+6, -4) instead of (0, -9.8)
2. `mass_multiplier` — light balls have ×5 mass (fall like heavy balls)
3. `surface_restitution` on wall_right — restitution 0.05 (nearly sticky)

**Passive observations (3):**
- Light ball, rightward velocity → falls much faster than expected (mass multiplier)
- Medium ball into zone_A → deflected sideways (gravity change)
- Heavy ball hits wall_right → nearly stops on contact (sticky)

**Inferential challenge:** all three effects are independently observable, but interacting. A light ball hitting wall_right after passing through zone_A needs all three to predict correctly. Fewer passive observations means more experiments needed to isolate each.

**Test scenarios (6, all fields):**
- Light ball through zone_A toward wall_right — all 6 fields queried
- Heavy ball near wall_right only — 4 fields
- Medium ball, zone_A + wall_right — 5 fields
- Light ball, no zones, wall_right — 4 fields
- Heavy ball through zone_A — 4 fields
- Medium ball, no hidden rules engaged — 3 fields (control)

---

## 14. Potential Objections Leonard Might Raise

**"Isn't this just intuitive physics / intuitive reasoning, already covered by many benchmarks?"**
Close, but the key difference is active experiment design under budget constraints. Most intuitive physics benchmarks are purely passive — model predicts from one observation. Here the model must choose what to test, not just what to predict. The experiment design IS the capability being tested.

**"The event-field prediction feels coarse — why not predict full trajectories?"**
Continuous trajectory comparison requires tolerance choices that are arbitrary and hard to defend. Event fields are exact and deterministic. Also: in real systems (policy execution, access control evaluation) you care about outcomes, not paths.

**"5–8 experiments is too many — a smart agent could brute-force the rule space"**
The rule space is not enumerable with 5-8 experiments. Hidden rules have continuous parameters (drag coefficient from 0.85 to 0.98, gravity vectors in 2D, mass multipliers). The agent must reason about which experiments give the most information, not exhaustively test.

**"The simulator might have floating-point edge cases that break determinism"**
Legitimate. Fixed timestep Euler is simple enough to validate. Zone boundaries need careful handling (object on boundary = inside). Need to document and test these explicitly.

**"Is this measuring physics knowledge or experiment design?"**
Both, intentionally. A model with correct physics intuition but poor experiment strategy fails (doesn't isolate effects). A model that designs good experiments but reasons incorrectly about results also fails. The failure labels distinguish these.

**"How does this compare to something like ARC or physical reasoning tasks?"**
ARC tests spatial pattern recognition, not causal inference. Physical reasoning tasks (e.g., PhysicalIQA) test commonsense, not quantitative rule inference. This requires quantitative causal inference + active experimentation — a different capability.

**"The hidden rule families are small — model might just try all of them"**
Model can hypothesize all families, but can't confirm without experiments, and experiments only give event traces. With 6 families × 2-3 zones × continuous parameters, naive enumeration doesn't work.

---

## 15. Honest Comparison to StateBench

### Where PhysicsBench is stronger
- **More intuitive to explain**: "figure out the hidden physics from experiments" is instantly graspable
- **More visually compelling**: can generate visualizations of trajectories
- **Genuinely agentive**: model must decide WHAT to test, not just WHAT to change
- **Richer failure taxonomy**: distinguishes rule blindness vs partial inference vs interaction failure vs poor experiment design
- **More extensible**: new rule families, new world geometries, new object properties
- **Novelty**: active hidden-rule inference in a physics setting is less covered than state-tracking

### Where StateBench is stronger
- **Crisper failure mode**: "priority arithmetic collapse after non-commutative mutations" is precise and mechanically verifiable. "Couldn't infer hidden physics" is vaguer
- **Easier to implement cleanly**: no floating-point edge cases, no collision geometry, no zone-boundary ambiguity
- **Cleaner disentanglement**: in StateBench, we know EXACTLY which update caused failure. In PhysicsBench, failure attribution requires counterfactual simulation
- **More directly applicable**: policy/rule maintenance is a real engineering task. Hidden physics inference is more abstract
- **Verifier is trivial**: StateBench scoring is pure string/number comparison. PhysicsBench event extraction has more moving parts

### Can PhysicsBench be built cleanly?
**Yes, but harder.** The simulator is the risk. Specific concerns:
1. Object exactly on zone boundary — needs defined behavior
2. Very high velocity objects may skip over zones in one timestep — needs sub-step collision detection or velocity cap
3. Overlapping zones with conflicting gravity — needs clear composition rule
4. Numerical drift over long simulations — fixed timestep helps but doesn't eliminate

All solvable, but each requires deliberate design decisions that don't arise in StateBench.

### Honest verdict
PhysicsBench is a stronger *concept* for research taste — more novel, more visually intuitive, more agentive. StateBench is a stronger *implementation* — cleaner verifier, crisper failure mode, less simulator risk.

If implementing both: PhysicsBench is the better story to tell Leonard. StateBench is the safer bet to actually get right. The failure mode story for PhysicsBench needs sharper framing — "models can't design informative experiments to infer hidden causal structure" is the claim to nail.

---

## Next Steps (when ready to code)

```
1. simulator.py       — deterministic 2D Euler simulator, event extractor
2. world_generator.py — world config generator, hidden rule sampler
3. obs_generator.py   — passive observation selector
4. agent_env.py       — tool API (get_world_layout, get_rule_families, run_experiment, submit)
5. scorer.py          — field comparison, failure label assignment
6. task_generator.py  — full task packaging (world + hidden rules + obs + test scenarios + gold)
7. run_agent.py       — agent harness (Claude/OpenAI)
8. calibration.py     — difficulty calibration, behavioral gap filter
```

Build order: simulator first (everything depends on it), then world_generator, then scorer, then agent_env, then harness.
