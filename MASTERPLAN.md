# Master Plan — General-Purpose Tetrahelix Manipulation

Goal: a tetrahelix robot that **perceives an arbitrary room through its front camera and performs open
tasks** — move objects around, clear a desk, tidy clutter — without bumping things, like a self-driving
car for manipulation. This document is the architecture + staged build plan. It is deliberately honest
about what the current micro-hardware and compute can and cannot do.

---

## 0. Where we are (done)
- **Body & physics:** tetrahelix truss (3n−6 lead-screw actuators), calibrated to real N20 hardware,
  MJX/Brax PPO training on GPU, self-collision penalty, smooth-gait shaping.
- **Skill proven:** proprioceptive policy that drives the centroid to a 3-D set-point in any direction,
  with curriculum + a CPU high-fidelity evaluator. (`snake_rl.py`, `train_curriculum.py`, dashboard.)
- **Design studies:** `morphology_search.py` → **8-node / 18-actuator / uniform 55 mm** is the cost-
  effective body; `reach_height.py` → stacking micro-actuators does **not** buy vertical reach (efficiency
  0.11–0.16) — height needs a **bigger base actuator class or bracing**, not more nodes.
- **World foundation (new):** `roomworld.py` → procedural randomized rooms + furniture + objects + a
  robot front camera, with **free segmentation/depth/pose labels** from the simulator.

## Gap to close
Set-point reaching on a flat empty floor → perceiving a cluttered room and manipulating unknown objects.
Four new capabilities are required: **(A) perception**, **(B) world/state estimation**, **(C) a skill
library**, **(D) a task planner** — all trained in a **randomized room simulator** and distilled to run
from camera + proprioception only.

---

## 1. System architecture (run-time stack)

```
            ┌─────────────────────────────────────────────┐
  camera →  │ A. PERCEPTION  (CNN/ViT)                     │  seg + depth + object poses/classes
            └─────────────────────────────────────────────┘
                              │
  proprio (actuator lengths, │ B. WORLD MODEL / STATE ESTIMATOR (recurrent + spatial memory map)
  IMU) ───────────────────── ┤   robot pose, object poses, obstacle/occupancy map, held-object
                              │
            ┌─────────────────▼───────────────────────────┐
  task  →   │ D. TASK PLANNER  (skill graph / LLM)         │  "clear desk" → [navigate, grasp, carry, place]
            └─────────────────┬───────────────────────────┘
                              │ subgoal (object, target pose)
            ┌─────────────────▼───────────────────────────┐
            │ C. SKILL POLICIES  (PPO, length-independent) │  reach · grasp/hook · push · carry · place ·
            │                                              │  navigate · brace/rear-up
            └─────────────────┬───────────────────────────┘
                              │ actuator velocity commands (50 Hz)
                         the robot
```

Key principle (**privileged teacher → student distillation**, the standard robotics recipe): first train
each skill with a **teacher** that sees the full simulator state (exact object poses, contacts). Then
**distill** it into a **student** that only sees camera + proprioception (via the perception stack). This
sidesteps the sample-inefficiency of RL-from-pixels while giving a deployable vision policy.

---

## 2. The simulations to build

All in MuJoCo; GPU-vectorized (MJX) for state-based skill RL, full-MuJoCo for the vision/perception
rollouts and the teacher's high-fidelity contacts.

1. **`roomworld.py` (started).** Procedural room: randomized size, walls, furniture (desk/shelf/table),
   N scattered objects (class/shape/size/mass/friction/color randomized), robot dropped in. Emits
   ground-truth labels. **Domain randomization** (textures, lighting, physics, layout, camera noise) is
   the engine of "any environment" + sim-to-real. → *extend:* shelves, drawers, soft/again clutter,
   moving distractors.
2. **Manipulation scene integration.** Splice the full actuator truss (`tetrasnake.build_xml`) into the
   room so the robot can actually contact/push/hook/carry objects (today's RL model has visual-only
   actuators; manipulation needs the struts to collide → heavier solver, fewer envs).
3. **Perception dataset generator.** Run `roomworld` over millions of randomized frames, dump
   `(rgb, segmentation, depth, object_poses)` → the free training set for the recognition net.
4. **Task/skill benchmark suite (`tasks.py`).** Formal task defs + success metrics: *reach, push-to-pose,
   grasp/hook, carry-without-dropping, place-on-target, navigate-to, clear-the-desk, don't-collide.*
   Each returns reward + done + success for both teacher RL and student eval.

## 3. Perception (A) — image recognition

- **Inputs:** front-camera RGB (optionally RGB-D). **Outputs:** per-object class + 2.5-D pose, instance
  segmentation, and a compact **scene latent** fed to the controller.
- **Training:** supervised on the simulator's free labels (seg/depth/pose) — no hand-labeling. Start with
  a small segmentation+pose CNN (e.g. a lightweight U-Net / FPN); upgrade to a ViT encoder if compute
  allows. Heavy domain randomization so it transfers to the real camera.
- **Why this works:** the sim gives *perfect* labels for free; the only sim-to-real gap is appearance,
  which DR closes. This is the cheapest, highest-leverage part.

## 4. World model / state estimation (B)

- Fuse perception + proprioception (actuator lengths = known, IMU) over time. Front camera ⇒ partial
  observability ⇒ **recurrent core (GRU/LSTM) + an egocentric spatial memory map** (occupancy + object
  slots) so the robot remembers what left the frame. This is "manipulation SLAM-lite."
- Output is the clean state the skills and planner consume.

## 5. Skills (C) — the motor library

Each is a length-independent PPO policy (reuse current net + reward machinery), trained teacher-first:
- **reach** (have it), **push-to-pose**, **grasp/hook** (extend the existing mug-hook IK behavior),
  **carry** (hold while locomoting, stability-aware), **place**, **navigate-to** (locomotion we have,
  with obstacle avoidance added to the reward/obs), **brace/rear-up** (for height, per `reach_height.py`).
- Reward terms already designed (speed-to-goal, effort, jerk, bob, collision) generalize; add
  task-specific terms (object-to-target distance, contact-maintained, upright).

## 6. Task planner (D)

- A **skill graph**: tasks decompose into ordered skill calls with pre/post-conditions checked against
  the world model (e.g. `clear_desk = while objects_on_desk: [navigate→grasp→carry→place]`).
- Start **scripted/finite-state** (robust, debuggable). Later optionally an **LLM planner** that reads the
  object list + task string and emits the skill sequence (natural-language tasking = "do any task").

## 7. Training methodology

1. **Teacher RL** per skill in MJX with privileged state (fast, many envs). Curriculum: 1 object / empty
   floor → clutter → full randomized room.
2. **Perception** trained in parallel on the free-label dataset.
3. **Student distillation:** DAgger/behavior-cloning the teacher into a camera+proprio policy through the
   perception stack. Fine-tune with PPO in the loop.
4. **Domain randomization everywhere** for generalization + sim-to-real.
5. **Eval** on held-out randomized rooms (never-seen layouts/objects) = the "any environment" test.

## 8. Sim-to-real

Hardware is calibrated already. Path: DR-trained student → real front camera (fine-tune encoder on a
little real data) → encoder/IMU/actuator-length state → run skills → teleop-bootstrap + on-robot fine-
tune. Respect the physical limits found in the studies (reach, payload, no free-standing tall reach).

## 9. Compute reality (important)

This is **not feasible on the 2× GTX 1050 Ti.** Vision + contact-rich manipulation + distillation need
modern GPUs (24 GB+). Plan: develop/scaffold locally, **train on vast.ai** (bundle already in `vast/`).
Rough tiers: perception net (hours on one 4090), each skill teacher (hours–1 day), distillation (1 day).
Budget a few hundred GPU-hours total, staged — not one giant run.

## 10. Milestones (each shippable, verifiable)

| # | Deliverable | Verify |
|---|---|---|
| M1 | `roomworld.py` randomized rooms + camera + free labels | render RGB/seg/depth ✅ (done) |
| M2 | Perception dataset gen + segmentation/pose net | mIoU / pose error on held-out rooms |
| M3 | Truss spliced into room; **push-to-pose** teacher skill | object reaches target pose, no tip-over |
| M4 | **grasp/hook + carry + place** teacher skills | place-on-target success rate |
| M5 | **navigate-to w/ obstacle avoidance** | reaches waypoint, zero collisions |
| M6 | World model (recurrent + memory map) + student distillation | camera-only skill matches teacher |
| M7 | Task planner (scripted) → **clear-the-desk** end-to-end | % objects relocated, no disturbances |
| M8 | Domain-randomized generalization eval + (opt.) LLM tasking | success on unseen rooms/objects |
| M9 | Sim-to-real on the physical robot | real desk-clear demo |

## 11. Honest risks / limits
- **Micro-actuator payload & reach** are small (studies above). "Any object / any height" is bounded by
  physics — expect light objects, low surfaces, or a **bigger base actuator class / wheeled column** for
  reach (recommended upgrade).
- RL-from-pixels is hard → the **teacher/student** split is non-negotiable.
- Contact-rich MJX on Pascal is fragile → manipulation training happens on rented modern GPUs.
- Full autonomy "any task" is a research program; the milestones make it incremental and each one is
  independently useful.

## Files
- `roomworld.py` — procedural world + camera + free perception labels (M1, done).
- `morphology_search.py`, `reach_height.py` — body/actuator design studies (done).
- `snake_rl.py`, `train_curriculum.py`, `traincfg.py`, `hifi_eval.py`, dashboard — current skill stack.
- *To add:* `perception.py` (M2), `manip_env.py` (M3), `tasks.py` (M3–7), `world_model.py` (M6),
  `planner.py` (M7).
