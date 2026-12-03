"""PPO + task hyperparameters in one plain module (no jax/mujoco import) so both the trainer and the
dashboard can read them. Single source of truth for snake_rl.train()."""

PPO = {
    "algo": "Brax PPO",
    "num_envs": 256,            # parallel robots (per run / per GPU)
    "batch_size": 256,
    "num_minibatches": 32,
    "num_updates_per_batch": 4,
    "unroll_length": 20,
    "discounting": 0.98,
    "learning_rate": 3e-4,
    "entropy_cost": 1e-2,
    "reward_scaling": 0.1,
    "episode_length": 1000,     # 20 s at 50 Hz
    "num_evals": 100,           # how often progress is logged (every ~1% of steps) -> live dashboard
    "num_eval_envs": 16,        # small/cheap eval rollouts so frequent evals add little overhead
}
