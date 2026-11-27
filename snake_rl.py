"""Reinforcement learning for the tetrahelix snake: MJX (GPU physics) + Brax PPO.

Modular by design: the policy is one small network shared by every node, sliding along the body
(1D convolution over the node chain + a whole-body average). Its weights do not depend on how many
nodes / actuators the robot has, so a policy trained on 9 nodes (21 actuators) runs on 12 nodes
(30 actuators) and only needs a short fine-tune (--init), not training from scratch.
The unit you add or remove is a section = 1 node + its 3 actuators (keeps every actuator = one DOF).

Task 1: crawl in a commanded direction. Each episode draws a random goal direction, so one policy
learns to move any way. Friction and actuator stiffness are randomized per robot (domain randomization).

Run on a GPU (Kaggle notebook: kaggle_rl.ipynb):
    python snake_rl.py --smoke                                   # ~2 min sanity check
    python snake_rl.py --nodes 9 --steps 20000000 --out run9     # train
    python snake_rl.py --nodes 12 --init run9/policy_final.params --steps 5000000 --out run12  # grow robot
    python snake_rl.py --nodes 12 --render run9/policy_final.params --out run12   # zero-shot video
"""
import argparse
import csv
import inspect
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")

import flax.linen as nn
import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.envs.base import Env, State
from brax.io import model as brax_model
from brax.training import distribution, networks
from brax.training.acme import specs
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco import mjx

import tetrasnake as T


def _jax_compat():
    """brax 0.14 still calls pmap-era helpers that recent JAX removed. Restore them with the drop-in
    replacements from https://docs.jax.dev/en/latest/migrate_pmap.html (no-op on older JAX)."""
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    def _sharding(devices):
        return NamedSharding(Mesh(np.array(devices), ("d",)), PartitionSpec("d"))

    def replicated(x, devices):
        return jax.tree.map(lambda a: jax.device_put(jp.stack([jp.asarray(a)] * len(devices)), _sharding(devices)), x)

    def sharded(xs, devices):
        return jax.tree.map(lambda *a: jax.device_put(jp.stack(a), _sharding(devices)), *xs)

    for name, fn in (("device_put_replicated", replicated), ("device_put_sharded", sharded)):
        try:
            getattr(jax, name)
        except AttributeError:
            setattr(jax, name, fn)


_jax_compat()

CTRL_DT = 0.02            # policy runs at 50 Hz
EPISODE_LEN = 1000        # 20 s episodes
SPEED_W = 100.0           # reward per (m/s) of centroid speed along the goal direction
ACTION_W = 0.01           # small penalty on actuator effort
FRICTION_RANGE = (0.6, 1.4)
KP_RANGE = (0.8, 1.2)
F = 18                    # features per node, see SnakeCrawl._obs


def slot_index(n):
    """Node i owns its forward actuators (i,i+1),(i,i+2),(i,i+3) = slots 3i..3i+2.
    Returns, for each actuator in chain_edges(n) order, its slot."""
    return np.array([3 * i + (j - i - 1) for i, j in T.chain_edges(n)])


class SnakeCrawl(Env):
    """Action: per-actuator speed command in [-1, 1] x MAX_SPEED (lead screws are speed-limited).
    Observation: n_nodes x F per-node features, flattened (layout fixed per node, so any length works)."""

    def __init__(self, n_nodes=T.N):
        self.n = n_nodes
        self.edges = T.chain_edges(n_nodes)
        self.mj = mujoco.MjModel.from_xml_string(T.build_xml(T.beam_pose(n_nodes), rl=True))
        self.sys = mjx.put_model(self.mj)
        self._d0 = mjx.put_data(self.mj, mujoco.MjData(self.mj))
        self._n_frames = int(round(CTRL_DT / self.mj.opt.timestep))
        nodes = [self.mj.body(f"n{i}").id for i in range(n_nodes)]
        self._nodes = jp.array(nodes)
        self._node_v = jp.array([self.mj.jnt_dofadr[self.mj.body_jntadr[b]] for b in nodes])
        self._slide_q = jp.array([self.mj.jnt_qposadr[self.mj.joint(f"s{k}").id] for k in range(len(self.edges))])
        self._slot = jp.array(slot_index(n_nodes))
        self._qpos0 = jp.array(self.mj.qpos0)
        self._ctrl0 = self._qpos0[self._slide_q]

    @property
    def observation_size(self):
        return self.n * F

    @property
    def action_size(self):
        return len(self.edges)

    @property
    def backend(self):
        return "mjx"

    def _per_node(self, values):
        """Actuator values -> (n, 3) forward-slot table, zeros where a node has no such actuator."""
        return jp.zeros(3 * self.n).at[self._slot].set(values).reshape(self.n, 3)

    def _obs(self, d, ctrl, goal):
        P = d.xpos[self._nodes]
        c = P.mean(0)
        vel = d.qvel[self._node_v[:, None] + jp.arange(3)]
        s = d.qpos[self._slide_q]
        obs = jp.concatenate([
            10 * (P - c),                                   # 3: shape of the body
            10 * vel,                                       # 3
            10 * P[:, 2:3],                                 # 1: height
            jp.broadcast_to(goal, (self.n, 2)),             # 2: commanded direction
            self._per_node(s / T.STROKE * 2 - 1),           # 3: forward actuator positions
            self._per_node(ctrl / T.STROKE * 2 - 1),        # 3: forward actuator targets
            self._per_node(jp.ones_like(s)),                # 3: which forward actuators exist
        ], axis=1)
        return jp.nan_to_num(obs.ravel())

    def reset_to(self, rng, angle):
        goal = jp.array([jp.cos(angle), jp.sin(angle)])
        d = self._d0.replace(qpos=self._qpos0, qvel=jp.zeros_like(self._d0.qvel), ctrl=self._ctrl0)
        d = mjx.forward(self.sys, d)
        zero = jp.zeros(())
        return State(pipeline_state=d, obs=self._obs(d, self._ctrl0, goal), reward=zero, done=zero,
                     metrics={"speed": zero, "progress": zero},
                     info={"goal": goal, "ctrl": self._ctrl0, "rng": rng})

    def reset(self, rng):
        rng, key = jax.random.split(rng)
        return self.reset_to(rng, jax.random.uniform(key, (), maxval=2 * jp.pi))

    def step(self, state, action):
        goal, d0 = state.info["goal"], state.pipeline_state
        ctrl = jp.clip(state.info["ctrl"] + action * T.MAX_SPEED * CTRL_DT, 0.0, T.STROKE)
        d = jax.lax.fori_loop(0, self._n_frames, lambda _, x: mjx.step(self.sys, x), d0.replace(ctrl=ctrl))
        c0, c1 = d0.xpos[self._nodes].mean(0), d.xpos[self._nodes].mean(0)
        speed = (c1 - c0)[:2] @ goal / CTRL_DT
        bad = jp.isnan(d.qpos).any() | (c1[2] > 0.5)          # blown-up physics -> end episode
        reward = jp.where(bad, 0.0, SPEED_W * speed - ACTION_W * jp.mean(action**2) * 21)
        progress = jp.where(bad, 0.0, speed * CTRL_DT)          # per step; brax sums it per episode
        return state.replace(pipeline_state=d, obs=self._obs(d, ctrl, goal), reward=reward,
                             done=bad.astype(jp.float32),
                             metrics={**state.metrics, "speed": jp.where(bad, 0.0, speed), "progress": progress},
                             info={**state.info, "ctrl": ctrl})


def domain_randomize(sys, rng):
    """Per-robot friction and actuator stiffness. rng: batch of keys, one per parallel env."""
    @jax.vmap
    def rand(key):
        k1, k2 = jax.random.split(key)
        fr = jax.random.uniform(k1, (), minval=FRICTION_RANGE[0], maxval=FRICTION_RANGE[1])
        ks = jax.random.uniform(k2, (), minval=KP_RANGE[0], maxval=KP_RANGE[1])
        return (sys.geom_friction.at[:, 0].multiply(fr),
                sys.actuator_gainprm.at[:, 0].multiply(ks),
                sys.actuator_biasprm.at[:, 1].multiply(ks))

    friction, gain, bias = rand(rng)
    in_axes = jax.tree_util.tree_map(lambda x: None, sys)
    in_axes = in_axes.replace(geom_friction=0, actuator_gainprm=0, actuator_biasprm=0)
    return sys.replace(geom_friction=friction, actuator_gainprm=gain, actuator_biasprm=bias), in_axes


class ChainNet(nn.Module):
    """Same weights at every node: per-node encoder -> residual blocks of (1D conv along the body +
    whole-body average) -> per-node head. Length-independent, so it transfers across robot sizes."""
    value: bool = False
    width: int = 64
    blocks: int = 4

    @nn.compact
    def __call__(self, obs):
        batch = obs.shape[:-1]
        n = obs.shape[-1] // F
        h = nn.swish(nn.Dense(self.width)(obs.reshape(-1, n, F)))
        for _ in range(self.blocks):
            conv = nn.Conv(self.width, kernel_size=(5,), padding="SAME")(h)   # neighbours +-2 nodes
            glob = nn.Dense(self.width)(jp.mean(h, axis=1, keepdims=True))      # whole body
            h = nn.LayerNorm()(h + nn.swish(conv + glob))
        if self.value:
            return nn.Dense(1)(jp.mean(h, axis=1))[:, 0].reshape(batch)
        out = nn.Dense(6)(h)                              # per node: 3 action means, 3 scales
        idx = slot_index(n)
        loc = out[..., :3].reshape(-1, 3 * n)[:, idx]
        scale = out[..., 3:].reshape(-1, 3 * n)[:, idx]
        return jp.concatenate([loc, scale], -1).reshape(*batch, 2 * len(idx))


def make_networks(obs_size, action_size, preprocess_observations_fn=lambda x, y: x):
    if isinstance(obs_size, (tuple, list)):    # newer brax passes the observation shape
        obs_size = obs_size[-1]
    policy, value = ChainNet(value=False), ChainNet(value=True)
    dummy = jp.zeros((1, obs_size))
    return ppo_networks.PPONetworks(
        policy_network=networks.FeedForwardNetwork(
            init=lambda key: policy.init(key, dummy),
            apply=lambda proc, params, obs: policy.apply(params, preprocess_observations_fn(obs, proc))),
        value_network=networks.FeedForwardNetwork(
            init=lambda key: value.init(key, dummy),
            apply=lambda proc, params, obs: value.apply(params, preprocess_observations_fn(obs, proc))),
        parametric_action_distribution=distribution.NormalTanhDistribution(event_size=action_size))


def adapt_params(params, obs_size):
    """Reuse a policy trained on another robot length: network weights carry over unchanged; only the
    (unused) observation-statistics slot is re-made for the new observation size."""
    fresh = running_statistics.init_state(specs.Array((obs_size,), jp.dtype("float32")))
    return (fresh, *params[1:])


def train(n_nodes, steps, num_envs, out, init=None, num_evals=20, episode_length=EPISODE_LEN):
    os.makedirs(out, exist_ok=True)
    env, t0 = SnakeCrawl(n_nodes), time.time()
    print(f"robot: {n_nodes} nodes, {env.action_size} actuators, {n_nodes - 3} tetrahedral sections")
    log = open(os.path.join(out, "progress.csv"), "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["env_steps", "minutes", "episode_reward", "progress_m"])

    def progress(num_steps, metrics):
        r = float(metrics["eval/episode_reward"])
        p = float(metrics.get("eval/episode_progress", np.nan))
        mins = (time.time() - t0) / 60
        writer.writerow([num_steps, f"{mins:.1f}", f"{r:.2f}", f"{p:.3f}"])
        log.flush()
        print(f"{num_steps:>11,d} steps  {mins:6.1f} min  reward {r:8.2f}  moved {p:6.3f} m toward goal", flush=True)

    def save(step, make_policy, params):        # checkpoint at every eval (Kaggle sessions end at 12 h)
        brax_model.save_params(os.path.join(out, "policy_latest.params"), params)

    extra = {}
    if init:
        if "restore_params" not in inspect.signature(ppo.train).parameters:
            raise RuntimeError("this brax version has no restore_params; upgrade brax to warm-start")
        extra["restore_params"] = adapt_params(brax_model.load_params(init), env.observation_size)
        print(f"warm start from {init}")
    _, params, _ = ppo.train(
        environment=env, num_timesteps=steps, num_evals=num_evals, episode_length=episode_length,
        normalize_observations=False, reward_scaling=0.1, action_repeat=1, unroll_length=20,
        num_minibatches=32, num_updates_per_batch=4, discounting=0.98, learning_rate=3e-4,
        entropy_cost=1e-2, num_envs=num_envs, batch_size=256, seed=0,
        network_factory=make_networks, randomization_fn=domain_randomize,
        progress_fn=progress, policy_params_fn=save, **extra)
    path = os.path.join(out, "policy_final.params")
    brax_model.save_params(path, params)
    log.close()
    print(f"saved {path}")
    return path


def render(params_path, video, n_nodes=T.N, angle_deg=0.0, seconds=20.0):
    """Roll out the deterministic policy toward one goal direction and save an mp4.
    The params may come from a robot of a different length (zero-shot transfer)."""
    import imageio
    env = SnakeCrawl(n_nodes)
    params = adapt_params(brax_model.load_params(params_path), env.observation_size)
    nets = make_networks(env.observation_size, env.action_size)
    policy = jax.jit(ppo_networks.make_inference_fn(nets)(params, deterministic=True))
    step = jax.jit(env.step)
    state = jax.jit(env.reset_to)(jax.random.PRNGKey(0), np.radians(angle_deg))
    r = mujoco.Renderer(env.mj, 544, 960)
    data, key = mujoco.MjData(env.mj), jax.random.PRNGKey(1)
    start = np.asarray(state.pipeline_state.xpos[env._nodes]).mean(0)
    goal = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
    frames = []
    for i in range(int(seconds / CTRL_DT)):
        key, k = jax.random.split(key)
        state = step(state, policy(state.obs, k)[0])
        if i % 2 == 0:                               # 25 fps
            mjx.get_data_into(data, env.mj, state.pipeline_state)
            r.update_scene(data, "track")
            g = r.scene.geoms[r.scene.ngeom]         # green marker 0.3 m along the goal direction
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.015, 0, 0]),
                                np.array([*(start[:2] + 0.3 * goal), 0.015]), np.eye(3).ravel(),
                                np.array([0.1, 0.8, 0.2, 1.0], dtype=np.float32))
            r.scene.ngeom += 1
            frames.append(r.render())
    imageio.mimsave(video, frames, fps=25)
    moved = (np.asarray(state.pipeline_state.xpos[env._nodes]).mean(0) - start)[:2] @ goal
    print(f"{n_nodes} nodes, goal {angle_deg:.0f} deg: moved {moved:.3f} m toward goal in {seconds:.0f} s -> {video}")
    return moved


def smoke():
    """Quick check: env runs in MJX for 2 robot sizes, one network serves both, training starts."""
    nets = None
    for n in (9, 12):
        env = SnakeCrawl(n)
        state = jax.jit(env.reset)(jax.random.PRNGKey(0))
        step = jax.jit(env.step)
        for _ in range(50):
            state = step(state, jp.full(env.action_size, 0.5))
        assert state.obs.shape == (env.observation_size,) and not bool(jp.isnan(state.obs).any()), "bad obs"
        assert float(state.done) == 0.0, f"{n} nodes: physics blew up within 1 s"
        nets = make_networks(env.observation_size, env.action_size)
        if n == 9:
            pparams = nets.policy_network.init(jax.random.PRNGKey(0))
        out = nets.policy_network.apply(None, pparams, state.obs[None])   # 9-node weights on this robot
        assert out.shape == (1, 2 * env.action_size)
        print(f"{n} nodes / {env.action_size} actuators: env ok, shared weights ok")
    train(9, steps=50_000, num_envs=128, out="smoke_out", num_evals=2, episode_length=200)  # light: CPU-ok
    print("SMOKE OK")


def diagnose(seconds=20.0):
    """Physics sanity check: 20 s of random actuator speed commands with several solver settings,
    MJX vs plain MuJoCo. A real crawl gains at most centimetres; joint error should stay sub-mm."""
    rng = np.random.default_rng(0)
    steps = int(seconds / CTRL_DT)
    actions = rng.uniform(-1, 1, (steps, 21))
    for label, iters, dt in (("training (Newton x4, 2 ms)", 4, 0.002), ("Newton x20, 2 ms", 20, 0.002),
                             ("Newton x20, 1 ms", 20, 0.001)):
        env = SnakeCrawl(T.N)
        env.mj.opt.iterations, env.mj.opt.timestep = iters, dt
        env.sys, env._n_frames = mjx.put_model(env.mj), int(round(CTRL_DT / dt))
        for backend in ("mjx", "mujoco"):
            d = mujoco.MjData(env.mj)
            ctrl = env._ctrl0.copy() if backend == "mjx" else np.array(env._ctrl0)
            if backend == "mjx":
                st = jax.jit(env.reset_to)(jax.random.PRNGKey(0), 0.0)
                step = jax.jit(env.step)
            worst, t0 = 0.0, time.time()
            nodes, edges = np.asarray(env._nodes), env.edges
            for k in range(steps):
                if backend == "mjx":
                    st = step(st, jp.asarray(actions[k]))
                    xp, sl = np.asarray(st.pipeline_state.xpos), np.asarray(st.pipeline_state.qpos[env._slide_q])
                else:
                    ctrl = np.clip(ctrl + actions[k] * T.MAX_SPEED * CTRL_DT, 0, T.STROKE)
                    d.ctrl[:] = ctrl
                    for _ in range(env._n_frames):
                        mujoco.mj_step(env.mj, d)
                    xp, sl = d.xpos, d.qpos[np.asarray(env._slide_q)]
                P = xp[nodes]
                if k == 0:
                    start = P.mean(0)
                err = np.abs([np.linalg.norm(P[j] - P[i]) - (T.L_MIN + sl[e]) for e, (i, j) in enumerate(edges)]).max()
                worst = max(worst, err)
            drift = np.linalg.norm((P.mean(0) - start)[:2])
            print(f"{label:28s} {backend:6s}: centroid moved {drift * 100:7.2f} cm, worst joint error "
                  f"{worst * 1000:7.2f} mm, height {P[:, 2].min() * 1000:6.1f}-{P[:, 2].max() * 1000:6.1f} mm, "
                  f"{time.time() - t0:5.1f} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--diagnose", action="store_true", help="physics sanity check (CPU ok)")
    ap.add_argument("--nodes", type=int, default=T.N, help="robot length: actuators = 3*nodes - 6")
    ap.add_argument("--steps", type=int, default=20_000_000)
    ap.add_argument("--envs", type=int, default=2048, help="parallel robots (power of 2); lower if out of GPU memory")
    ap.add_argument("--out", default=".")
    ap.add_argument("--init", help="params file to warm-start from (any robot length)")
    ap.add_argument("--render", help="params file: only render videos of this policy")
    a = ap.parse_args()
    if a.diagnose:
        diagnose()
    elif a.smoke:
        smoke()
    else:
        os.makedirs(a.out, exist_ok=True)
        p = a.render or train(a.nodes, a.steps, a.envs, a.out, a.init)
        for ang in (0, 120, 240):
            render(p, os.path.join(a.out, f"crawl_{a.nodes}n_{ang}.mp4"), a.nodes, ang)
