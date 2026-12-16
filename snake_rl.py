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
import glob
import inspect
import os
import shutil
import time

import traincfg

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")  # 4 GB headroom; env.sh overrides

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
from orbax import checkpoint as ocp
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
EPISODE_LEN = 2000        # 40 s episodes -> time to actually travel to a far objective
SPEED_W = 100.0           # reward per (m/s) of centroid speed toward the target -> the MAIN signal
# NOTE: per-step penalties accumulate over the 1000-step episode while the progress reward telescopes,
# so these are deliberately TINY — otherwise the policy just freezes to avoid them (observed at 25M steps).
ACTION_W = 0.02           # effort penalty (per-step mean(action^2), NOT scaled by actuator count)
REACH_TOL = 0.03          # within 3 cm of the target counts as "reached"
REACH_BONUS = 2.0         # per-step bonus while within REACH_TOL
COLLISION_W = 1.5         # self-intersection penalty; kept small enough not to out-weigh moving
# Gait smoothness: these shape HOW it moves (clean rhythmic stepping, like a caterpillar/slinky) rather
# than the jittery thrash you get from only rewarding speed. JERK penalizes jerky control (big changes
# between consecutive actions -> smooth motor commands); BOB penalizes vertical bouncing of the body
# (-> a low, ground-hugging travelling wave instead of flailing). Kept modest so it never out-weighs moving.
JERK_W = 0.15             # penalty on mean((action - prev_action)^2) -> smooth, continuous actuation
BOB_W = 4.0               # penalty on |vertical centroid speed| -> stops bouncing, encourages a gliding gait
R_STRUT = 0.006           # strut capsule radius (~half MOTOR width) used as a self-collision hitbox
# target distance from the start centroid is sized per robot in SnakeCrawl.__init__ (body_ext + 0.04..0.24),
# so the goal always sits OUTSIDE the body for any node count (9, 12, ...)
FRICTION_RANGE = (0.6, 1.4)
KP_RANGE = (0.8, 1.2)
F = 19                    # features per node, see SnakeCrawl._obs


def slot_index(n):
    """Node i owns its forward actuators (i,i+1),(i,i+2),(i,i+3) = slots 3i..3i+2.
    Returns, for each actuator in chain_edges(n) order, its slot."""
    return np.array([3 * i + (j - i - 1) for i, j in T.chain_edges(n)])


def _seg_seg_dist(p1, q1, p2, q2, eps=1e-9):
    """Vectorized min distance between segments p1->q1 and p2->q2 (clamped closest points,
    Ericson 'Real-Time Collision Detection'). Lowers to matmul/relu only, so it runs on Pascal."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1); e = (d2 * d2).sum(-1); f = (d2 * r).sum(-1)
    b = (d1 * d2).sum(-1); c = (d1 * r).sum(-1)
    denom = a * e - b * b
    s = jp.where(denom > eps, jp.clip((b * f - c * e) / jp.where(denom > eps, denom, 1.0), 0.0, 1.0), 0.0)
    t = jp.clip((b * s + f) / jp.where(e > eps, e, 1.0), 0.0, 1.0)
    s = jp.clip((b * t - c) / jp.where(a > eps, a, 1.0), 0.0, 1.0)
    w = (p1 + s[..., None] * d1) - (p2 + t[..., None] * d2)
    return jp.sqrt(jp.maximum((w * w).sum(-1), 0.0))


def _pt_seg_dist(p, a, b, eps=1e-9):
    """Vectorized min distance from point p to segment a->b."""
    ab = b - a
    t = jp.clip(((p - a) * ab).sum(-1) / jp.maximum((ab * ab).sum(-1), eps), 0.0, 1.0)
    w = p - (a + t[..., None] * ab)
    return jp.sqrt(jp.maximum((w * w).sum(-1), 0.0))


class SnakeCrawl(Env):
    """Action: per-actuator speed command in [-1, 1] x MAX_SPEED (lead screws are speed-limited).
    Observation: n_nodes x F per-node features, flattened (layout fixed per node, so any length works)."""

    def __init__(self, n_nodes=T.N, reach=None):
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
        # --- self-collision hitboxes: struts = capsules P[i]->P[j], nodes = spheres ---
        self._edge_i = jp.array([i for i, j in self.edges])
        self._edge_j = jp.array([j for i, j in self.edges])
        E = len(self.edges)
        ss = [(a, b) for a in range(E) for b in range(a + 1, E)   # non-adjacent strut pairs
              if not (set(self.edges[a]) & set(self.edges[b]))]
        self._ssA = jp.array([a for a, b in ss]); self._ssB = jp.array([b for a, b in ss])
        ns = [(k, e) for k in range(n_nodes) for e in range(E)    # node vs non-incident strut
              if k not in self.edges[e]]
        self._nsN = jp.array([k for k, e in ns]); self._nsE = jp.array([e for k, e in ns])
        _P0 = T.beam_pose(n_nodes)
        self._start_c = jp.asarray(_P0.mean(0))                   # rest centroid, for sampling targets
        self._body_ext = float(np.linalg.norm(_P0 - _P0.mean(0), axis=1).max())   # body half-extent
        if reach is not None:                   # curriculum override: (min, max) target distance in metres
            self._tmin, self._tmax = float(reach[0]), float(reach[1])
        else:                                   # default: just OUTSIDE the body (any node count), to ~body+24 cm
            self._tmin, self._tmax = self._body_ext + 0.04, self._body_ext + 0.24

    def _collision(self, P):
        """Total self-penetration (metres) treating struts as capsules (R_STRUT) and nodes as
        spheres (NODE_R). Only non-adjacent struts and non-incident node/strut pairs count."""
        Ai, Aj = P[self._edge_i], P[self._edge_j]
        d_ss = _seg_seg_dist(Ai[self._ssA], Aj[self._ssA], Ai[self._ssB], Aj[self._ssB])
        pen_ss = jp.maximum(0.0, 2 * R_STRUT - d_ss)
        d_ns = _pt_seg_dist(P[self._nsN], Ai[self._nsE], Aj[self._nsE])
        pen_ns = jp.maximum(0.0, (T.NODE_R + R_STRUT) - d_ns)
        return pen_ss.sum() + pen_ns.sum()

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

    def _obs(self, d, ctrl, target):
        P = d.xpos[self._nodes]
        c = P.mean(0)
        vel = d.qvel[self._node_v[:, None] + jp.arange(3)]
        s = d.qpos[self._slide_q]
        obs = jp.concatenate([
            10 * (P - c),                                   # 3: shape of the body
            10 * vel,                                       # 3
            10 * P[:, 2:3],                                 # 1: height
            10 * (target - P),                              # 3: each node -> target point (3-D)
            self._per_node(s / T.STROKE * 2 - 1),           # 3: forward actuator positions
            self._per_node(ctrl / T.STROKE * 2 - 1),        # 3: forward actuator targets
            self._per_node(jp.ones_like(s)),                # 3: which forward actuators exist
        ], axis=1)
        return jp.nan_to_num(obs.ravel())

    def reset_to(self, rng, target):
        target = jp.asarray(target, dtype=jp.float32).reshape(3)
        d = self._d0.replace(qpos=self._qpos0, qvel=jp.zeros_like(self._d0.qvel), ctrl=self._ctrl0)
        d = mjx.forward(self.sys, d)
        zero = jp.zeros(())
        return State(pipeline_state=d, obs=self._obs(d, self._ctrl0, target), reward=zero, done=zero,
                     metrics={"speed": zero, "progress": zero, "collision": zero},
                     info={"target": target, "ctrl": self._ctrl0, "rng": rng,
                           "prev_action": jp.zeros(self.action_size)})  # for the jerk (smoothness) penalty

    def reset(self, rng):
        rng, key = jax.random.split(rng)
        k1, k2, k3 = jax.random.split(key, 3)                  # random reachable target each episode
        ang = jax.random.uniform(k1, (), maxval=2 * jp.pi)
        rad = jax.random.uniform(k2, (), minval=self._tmin, maxval=self._tmax)
        dz = jax.random.uniform(k3, (), minval=-0.02, maxval=0.22)  # bigger elevation spread -> targets
        target = self._start_c + jp.array([rad * jp.cos(ang), rad * jp.sin(ang), dz])  # at varied angles/heights
        return self.reset_to(rng, target)

    def step(self, state, action):
        target, d0 = state.info["target"], state.pipeline_state
        ctrl = jp.clip(state.info["ctrl"] + action * T.MAX_SPEED * CTRL_DT, 0.0, T.STROKE)
        d = jax.lax.fori_loop(0, self._n_frames, lambda _, x: mjx.step(self.sys, x), d0.replace(ctrl=ctrl))
        c0, c1 = d0.xpos[self._nodes].mean(0), d.xpos[self._nodes].mean(0)
        dist0, dist1 = jp.linalg.norm(c0 - target), jp.linalg.norm(c1 - target)
        v_toward = (dist0 - dist1) / CTRL_DT                   # centroid speed toward the target
        collision = self._collision(d.xpos[self._nodes])
        reached = (dist1 < REACH_TOL).astype(jp.float32)
        jerk = jp.mean((action - state.info["prev_action"]) ** 2)   # smoothness: punish jittery commands
        bob = jp.abs(c1[2] - c0[2]) / CTRL_DT                       # vertical bounce of the body centroid
        bad = jp.isnan(d.qpos).any() | (c1[2] > 0.5)          # blown-up physics -> end episode
        reward = jp.where(bad, 0.0,
                          SPEED_W * v_toward - ACTION_W * jp.mean(action**2)
                          - JERK_W * jerk - BOB_W * bob
                          - COLLISION_W * collision + REACH_BONUS * reached)
        progress = jp.where(bad, 0.0, dist0 - dist1)           # metres closed this step; brax sums per episode
        done = bad.astype(jp.float32)                          # only physics blow-up ends the episode;
        return state.replace(pipeline_state=d, obs=self._obs(d, ctrl, target), reward=reward,  # self-collision is
                             done=done,                        # penalised, not terminated, so it can still learn to crawl
                             metrics={**state.metrics, "speed": jp.where(bad, 0.0, v_toward),
                                      "progress": progress, "collision": collision},
                             info={**state.info, "ctrl": ctrl, "prev_action": action})


def domain_randomize(sys, rng):
    """Per-robot friction and actuator stiffness. rng: batch of keys, one per parallel env.
    Sample the scalars under vmap, then scale the (broadcast) model fields OUTSIDE vmap.
    Closing a vmap over `sys` and scatter-updating it inside triggers an UnexpectedTracerError
    on jax 0.4.38, so we keep the vmap pure (scalars only)."""
    @jax.vmap
    def sample(key):
        k1, k2 = jax.random.split(key)
        fr = jax.random.uniform(k1, (), minval=FRICTION_RANGE[0], maxval=FRICTION_RANGE[1])
        ks = jax.random.uniform(k2, (), minval=KP_RANGE[0], maxval=KP_RANGE[1])
        return fr, ks

    fr, ks = sample(rng)                                   # (N,), (N,)
    n = rng.shape[0]
    friction = jp.broadcast_to(sys.geom_friction, (n, *sys.geom_friction.shape)) \
        .at[:, :, 0].multiply(fr[:, None])
    gain = jp.broadcast_to(sys.actuator_gainprm, (n, *sys.actuator_gainprm.shape)) \
        .at[:, :, 0].multiply(ks[:, None])
    bias = jp.broadcast_to(sys.actuator_biasprm, (n, *sys.actuator_biasprm.shape)) \
        .at[:, :, 1].multiply(ks[:, None])
    in_axes = jax.tree_util.tree_map(lambda x: None, sys)
    in_axes = in_axes.replace(geom_friction=0, actuator_gainprm=0, actuator_biasprm=0)
    return sys.replace(geom_friction=friction, actuator_gainprm=gain, actuator_biasprm=bias), in_axes


class Conv1D5(nn.Module):
    """1-D conv (kernel 5, SAME padding) as a matmul instead of a cuDNN convolution.
    Drop-in for nn.Conv(features, kernel_size=(5,), padding="SAME"): same weight layout
    (kernel (5, in, out), bias (out,)) and same cross-correlation math. cuDNN 9 cannot
    execute convolutions on Pascal GPUs (GTX 10xx), so routing this through einsum/cuBLAS
    keeps the whole net on the GPU. Input/output: (batch, length, channels)."""
    features: int

    @nn.compact
    def __call__(self, x):
        length, cin = x.shape[-2], x.shape[-1]
        kernel = self.param("kernel", nn.initializers.lecun_normal(), (5, cin, self.features))
        bias = self.param("bias", nn.initializers.zeros, (self.features,))
        pad = jp.pad(x, ((0, 0), (2, 2), (0, 0)))                      # SAME padding for kernel 5
        taps = jp.stack([pad[:, k:k + length, :] for k in range(5)], 0)  # (5, B, L, in)
        return jp.einsum("kbli,kio->blo", taps, kernel) + bias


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
            conv = Conv1D5(self.width)(h)   # neighbours +-2 nodes (matmul, cuDNN-free for Pascal)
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
    (unused) observation-statistics slot is re-made for the new observation size. Accepts both the
    end-of-train layout (normalizer, policy, value) and the per-eval checkpoint layout
    (normalizer, PPONetworkParams(policy, value)) that policy_params_fn saves."""
    if len(params) == 2 and hasattr(params[1], "policy"):        # per-eval checkpoint -> flatten
        params = (params[0], params[1].policy, params[1].value)
    fresh = running_statistics.init_state(specs.Array((obs_size,), jp.dtype("float32")))
    return (fresh, *params[1:])


def train(n_nodes, steps, num_envs, out, init=None, num_evals=traincfg.PPO["num_evals"],
          episode_length=EPISODE_LEN, reach=None, step_offset=0, csv_mode="w"):
    os.makedirs(out, exist_ok=True)
    env, t0 = SnakeCrawl(n_nodes, reach=reach), time.time()
    rtxt = f"  reach {reach[0]:.2f}-{reach[1]:.2f} m" if reach else ""
    print(f"robot: {n_nodes} nodes, {env.action_size} actuators, {n_nodes - 3} tetrahedral sections{rtxt}")
    log = open(os.path.join(out, "progress.csv"), csv_mode, newline="")
    writer = csv.writer(log)
    if csv_mode == "w":
        writer.writerow(["env_steps", "minutes", "episode_reward", "progress_m", "collision", "speed"])

    def progress(num_steps, metrics):
        r = float(metrics["eval/episode_reward"])
        p = float(metrics.get("eval/episode_progress", np.nan))
        col = float(metrics.get("eval/episode_collision", np.nan))
        spd = float(metrics.get("eval/episode_speed", np.nan))
        mins = (time.time() - t0) / 60
        writer.writerow([step_offset + num_steps, f"{mins:.1f}", f"{r:.2f}", f"{p:.3f}", f"{col:.4f}", f"{spd:.4f}"])
        log.flush()
        print(f"{step_offset + num_steps:>11,d} steps  {mins:6.1f} min  reward {r:8.2f}  closed {p:6.3f} m  collide {col:7.4f}", flush=True)

    run = os.path.basename(os.path.normpath(out)) or "run"
    backup_dir = os.path.expanduser(os.path.join("~/tetra-checkpoints", run))  # survives even rm -rf runs/
    os.makedirs(backup_dir, exist_ok=True)
    orbax_latest = os.path.abspath(os.path.join(out, "orbax_latest"))           # warm-start checkpoint (brax format)
    _ckptr = ocp.PyTreeCheckpointer()

    def save(step, make_policy, params):        # params == (normalizer_params, PPONetworkParams)
        brax_model.save_params(os.path.join(out, "policy_latest.params"), params)   # pickle: for render/eval
        try:
            _ckptr.save(orbax_latest, params, force=True)                           # orbax: for warm-start
            bkp = os.path.join(backup_dir, f"orbax_{step_offset + step:010d}")      # rolling backups OUTSIDE runs/
            shutil.rmtree(bkp, ignore_errors=True)
            shutil.copytree(orbax_latest, bkp)
            for old in sorted(glob.glob(os.path.join(backup_dir, "orbax_*")))[:-5]:
                shutil.rmtree(old, ignore_errors=True)
        except Exception as e:
            print("checkpoint backup failed:", e, flush=True)

    extra = {}
    if init and os.path.isdir(init):            # brax 0.12 warm-start = restore from an orbax checkpoint dir
        extra["restore_checkpoint_path"] = os.path.abspath(init)
        print(f"warm start from {init}")
    elif init:
        print(f"warn: ignoring init={init} (not an orbax checkpoint dir)")
    _, params, _ = ppo.train(
        environment=env, eval_env=SnakeCrawl(n_nodes, reach=reach),  # separate instance: brax's domain-randomization
                                                        # wrapper mutates env.sys with a tracer, which leaks
                                                        # into eval if eval_env defaults to the training env
        num_timesteps=steps, num_evals=num_evals, num_eval_envs=traincfg.PPO["num_eval_envs"],
        episode_length=episode_length,
        normalize_observations=False, reward_scaling=traincfg.PPO["reward_scaling"], action_repeat=1,
        unroll_length=traincfg.PPO["unroll_length"], num_minibatches=traincfg.PPO["num_minibatches"],
        num_updates_per_batch=traincfg.PPO["num_updates_per_batch"], discounting=traincfg.PPO["discounting"],
        learning_rate=traincfg.PPO["learning_rate"], entropy_cost=traincfg.PPO["entropy_cost"],
        num_envs=num_envs, batch_size=traincfg.PPO["batch_size"], seed=0,
        network_factory=make_networks, randomization_fn=domain_randomize,
        progress_fn=progress, policy_params_fn=save, **extra)
    path = os.path.join(out, "policy_final.params")
    brax_model.save_params(path, params)
    log.close()
    print(f"saved {path}")
    return path


def render(params_path, video, n_nodes=T.N, target=None, seconds=20.0, height=544, width=960):
    """Roll out the deterministic policy toward a 3-D target point and save an mp4, marking the
    target with a green sphere. Params may come from a robot of a different length (zero-shot)."""
    import imageio
    env = SnakeCrawl(n_nodes)
    # `target` is an OFFSET from the start centroid (so it's node-count independent and clearly
    # outside the body); default = 30 cm ahead.
    offset = np.array([env._body_ext + 0.13, 0.0, 0.02]) if target is None else np.asarray(target, dtype=float).reshape(3)
    target = np.asarray(env._start_c, dtype=float) + offset
    params = adapt_params(brax_model.load_params(params_path), env.observation_size)
    nets = make_networks(env.observation_size, env.action_size)
    policy = jax.jit(ppo_networks.make_inference_fn(nets)(params, deterministic=True))
    step = jax.jit(env.step)
    state = jax.jit(env.reset_to)(jax.random.PRNGKey(0), jp.asarray(target))
    import time as _time
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=15)
    except TypeError:
        font = ImageFont.load_default()
    fh = getattr(font, "size", 11)
    stamp = _time.strftime("%Y-%m-%d %H:%M")         # when this video was taken
    r = mujoco.Renderer(env.mj, height, width)
    data, key = mujoco.MjData(env.mj), jax.random.PRNGKey(1)
    start = np.asarray(state.pipeline_state.xpos[env._nodes]).mean(0)
    prev_dist = float(np.linalg.norm(start - target))
    frames = []
    for i in range(int(seconds / CTRL_DT)):
        key, k = jax.random.split(key)
        act = policy(state.obs, k)[0]                # the policy's commanded motion = "what it's thinking"
        state = step(state, act)
        if i % 2 == 0:                               # 25 fps
            mjx.get_data_into(data, env.mj, state.pipeline_state)
            cen = np.asarray(data.xpos[env._nodes]).mean(0)
            dist = float(np.linalg.norm(cen - target))
            to = target - cen
            bearing = float(np.degrees(np.arctan2(to[1], to[0]))) % 360
            effort = float(np.mean(np.abs(np.asarray(act)))) * 100
            delta, prev_dist = prev_dist - dist, dist   # delta > 0 => getting closer this frame
            views = []
            for cam in ("track", "track2"):          # two opposite angles, shown side by side
                r.update_scene(data, cam)
                g = r.scene.geoms[r.scene.ngeom]     # green marker at the target point
                mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.02, 0, 0]),
                                    target.astype(np.float64), np.eye(3).ravel(),
                                    np.array([0.46, 0.82, 0.55, 1.0], dtype=np.float32))
                r.scene.ngeom += 1
                g2 = r.scene.geoms[r.scene.ngeom]    # yellow beam robot -> goal = where it's headed
                mujoco.mjv_initGeom(g2, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                    np.eye(3).ravel(), np.array([0.92, 0.80, 0.40, 0.85], dtype=np.float32))
                mujoco.mjv_connector(g2, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.004,
                                     cen.astype(np.float64), target.astype(np.float64))
                r.scene.ngeom += 1
                views.append(r.render())
            im = Image.fromarray(np.hstack(views))
            dr = ImageDraw.Draw(im)
            trend = "closing" if delta >= 0 else "backing off"
            lines = [stamp,
                     f"t {i * CTRL_DT:4.1f}s   goal {dist * 100:5.1f} cm  ({trend})",
                     f"heading {bearing:3.0f}°   thinking: effort {effort:3.0f}%"]
            y = 5
            for t in lines:
                dr.text((8, y), t, fill=(229, 233, 240), font=font,
                        stroke_width=2, stroke_fill=(20, 22, 30))
                y += fh + 4
            frames.append(np.asarray(im))
    # browser/phone-safe encoding: yuv420p (else <video> shows glitchy/torn frames) + faststart for range play
    imageio.mimsave(video, frames, fps=25, codec="libx264", macro_block_size=16,
                    output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-g", "25"])
    final = np.asarray(state.pipeline_state.xpos[env._nodes]).mean(0)
    dist = float(np.linalg.norm(final - target))
    print(f"{n_nodes} nodes -> target {np.round(target,3)}: ended {dist*100:.1f} cm away in {seconds:.0f} s -> {video}")
    return dist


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
    ap.add_argument("--envs", type=int, default=256, help="parallel robots (power of 2). "
                    "Default 256 fits a 4 GB GTX 1050 Ti; must divide batch_size*num_minibatches (=8192). "
                    "Push up (512/1024/2048) on bigger VRAM for faster/better learning.")
    ap.add_argument("--out", default=".")
    ap.add_argument("--init", help="params file to warm-start from (any robot length)")
    ap.add_argument("--render", help="params file: only render videos of this policy")
    ap.add_argument("--target", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="demo target point for --render / post-train videos (default: a few around the start)")
    a = ap.parse_args()
    if a.diagnose:
        diagnose()
    elif a.smoke:
        smoke()
    else:
        os.makedirs(a.out, exist_ok=True)
        p = a.render or train(a.nodes, a.steps, a.envs, a.out, a.init)
        offsets = [a.target] if a.target else [[0.30, 0, 0.02], [0, 0.30, 0.02], [-0.22, -0.22, 0.02]]
        for off in offsets:                       # offsets from the start centroid (render adds it)
            tag = "_".join(f"{v:.2f}" for v in np.asarray(off))
            render(p, os.path.join(a.out, f"reach_{a.nodes}n_{tag}.mp4"), a.nodes, target=off)
