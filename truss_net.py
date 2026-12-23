"""One small graph network for every truss: same weights at every node and strut, messages travel along struts.
Works for branches, longer arms and teams, so a policy can be warm-started on a robot with more parts."""
import flax.linen as nn
import jax.numpy as jp
import numpy as np
from brax.training import distribution, networks
from brax.training.agents.ppo import networks as ppo_networks

from truss_sim import FE, FN


class GraphNet(nn.Module):
    n: int
    ei: tuple
    ej: tuple
    tips: tuple
    team: tuple
    value: bool = False
    width: int = 96
    rounds: int = 4

    @nn.compact
    def __call__(self, obs):
        batch, n, E = obs.shape[:-1], self.n, len(self.ei)
        ei, ej, tips = np.array(self.ei), np.array(self.ej), np.array(self.tips)
        x = obs.reshape(-1, obs.shape[-1])
        v = x[:, :n * FN].reshape(-1, n, FN)
        e = x[:, n * FN:].reshape(-1, E, FE)
        In, Out = np.eye(n, dtype=np.float32)[ej], np.eye(n, dtype=np.float32)[ei]     # (E, n)
        deg = np.maximum((In + Out).sum(0), 1)[:, None]
        team = np.array(self.team)
        M = (team[None] == np.arange(team.max() + 1)[:, None]).astype(np.float32)
        M /= M.sum(1, keepdims=True)
        h, g = nn.swish(nn.Dense(self.width)(v)), nn.swish(nn.Dense(self.width)(e))
        for _ in range(self.rounds):
            a, b = h[:, ei], h[:, ej]
            g = g + nn.swish(nn.Dense(self.width)(jp.concatenate([a, b, g], -1)))
            fwd, back = nn.Dense(self.width)(jp.concatenate([a, g], -1)), nn.Dense(self.width)(jp.concatenate([b, g], -1))
            msg = (jp.einsum("bew,en->bnw", nn.swish(fwd), In) + jp.einsum("bew,en->bnw", nn.swish(back), Out)) / deg
            robot = jp.einsum("kn,bnw->bkw", M, h)
            glob = nn.Dense(self.width)(robot)[:, team] + nn.Dense(self.width)(robot.mean(1, keepdims=True))
            h = nn.LayerNorm()(h + nn.swish(nn.Dense(self.width)(jp.concatenate([h, msg], -1)) + glob))
        if self.value:
            return nn.Dense(1)(nn.swish(nn.Dense(self.width)(h.mean(1))))[:, 0].reshape(batch)
        small = nn.initializers.variance_scaling(0.01, "fan_in", "truncated_normal")
        s = nn.Dense(2, kernel_init=small)(jp.concatenate([h[:, ei], h[:, ej], g], -1))    # strut speed mean, scale
        t = nn.Dense(2, kernel_init=small)(h[:, tips])                                    # dock command mean, scale
        out = jp.concatenate([s, t], 1)
        return jp.concatenate([out[..., 0], out[..., 1]], -1).reshape(*batch, 2 * (E + len(tips)))


def factory(robot, width=96, rounds=4, warm=None):
    """warm = saved (normalizer, PPONetworkParams): start from these weights instead of random ones."""
    kw = dict(n=robot.n, ei=tuple(map(int, robot.edges[:, 0])), ej=tuple(map(int, robot.edges[:, 1])),
              tips=tuple(map(int, robot.tips)), team=tuple(map(int, robot.team)), width=width, rounds=rounds)

    def make(obs_size, action_size, preprocess_observations_fn=lambda x, y: x):
        size = obs_size[-1] if isinstance(obs_size, (tuple, list)) else obs_size
        nets = []
        for value in (False, True):
            old = None if warm is None else (warm[1].value if value else warm[1].policy)
            mod = GraphNet(value=value, **kw)
            nets.append(networks.FeedForwardNetwork(
                init=lambda key, m=mod, old=old: m.init(key, jp.zeros((1, size))) if old is None else old,
                apply=lambda proc, params, obs, m=mod: m.apply(params, preprocess_observations_fn(obs, proc))))
        return ppo_networks.PPONetworks(policy_network=nets[0], value_network=nets[1],
                                        parametric_action_distribution=distribution.NormalTanhDistribution(event_size=action_size))
    return make
