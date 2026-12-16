"""PPO + task hyperparameters in one plain module (no jax/mujoco import) so both the trainer and the
dashboard can read them. Single source of truth for snake_rl.train()."""
import os


def _envi(name, default):
    """Optional env-var override (used on bigger GPUs, e.g. vast.ai, to scale up without editing code)."""
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


PPO = {
    "algo": "Brax PPO",
    # Scale knobs: 256 fits a 4 GB Pascal card. On a big GPU set TETRA_ENVS / TETRA_BATCH higher
    # (e.g. TETRA_ENVS=2048 TETRA_BATCH=2048) for far better PPO — vast/run.sh does this.
    "num_envs": _envi("TETRA_ENVS", 256),     # parallel robots (per run / per GPU)
    "batch_size": _envi("TETRA_BATCH", 256),
    "num_minibatches": _envi("TETRA_MINIBATCHES", 32),
    "num_updates_per_batch": 4,
    "unroll_length": 20,
    "discounting": 0.997,       # far-sighted: 0.98 gave a ~1 s horizon (myopic wiggling); 0.997 ~= 7 s so the
                                # policy values actually reaching a distant objective, not just instant speed
    "learning_rate": 3e-4,
    "entropy_cost": 2e-2,          # raised for more exploration (less fixating on one tactic)
    "reward_scaling": 0.1,
    "episode_length": 2000,     # 40 s at 50 Hz (see snake_rl.EPISODE_LEN; more time to reach far goals)
    "num_evals": 100,           # how often progress is logged (every ~1% of steps) -> live dashboard
    "num_eval_envs": 16,        # small/cheap eval rollouts so frequent evals add little overhead
}

# Curriculum: start with close targets (dense reward, learns to move at all), then the CPU eval
# controller ramps the frontier out so the policy must keep finding new locomotion (anti-fixation).
# Distances are OFFSETS added to the robot's body half-extent (body_ext), in metres.
CURRICULUM = {
    "stage_steps": 3_000_000,   # env steps per warm-started stage before re-reading the frontier
    "reach_start": [0.03, 0.09],  # first stage: targets just past the body (reachable with small motion)
    "reach_cap": 1.20,          # don't push the far edge past body_ext + this (raised: forces sustained
                                # locomotion / "walking" to much farther goals, ~6-8 body lengths out)
    "reach_step": 0.08,         # how much the CPU controller extends the far edge on a passed stage
    "min_closed": 0.15,         # a target counts as passed only if it closed >= 15 cm of the gap, so the
                                # frontier only advances when the robot genuinely covers ground (not a 2 cm nudge)
    "success_frac": 0.5,        # advance the frontier once >=50% of eval targets are passed
    "eval_targets": 4,          # directions the CPU evaluates per checkpoint (kept small; CPU is slow)
    "eval_seconds": 40.0,       # high-fidelity rollout length (matches a training episode)
    "hifi_iterations": 20,      # Newton solver iterations for eval (vs 4 in training) = higher fidelity
}

