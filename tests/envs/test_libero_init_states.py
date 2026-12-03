"""LiberoEnv must give an episode its layout from the episode count, not from how many resets happened.

LiberoEnv.step resets the env itself when an episode terminates, and a vector env's same-step autoreset resets it
again. Both used to advance the layout counter, so after a success every later episode of the batch ran on a different
layout than it would have after a failure, and two checkpoints evaluated with the same seeds did not see the same
layouts. Only a seeded reset (the start of an episode in lerobot-eval) now advances the counter; an env that is never
seeded keeps the old one-layout-per-reset behaviour.
"""

import numpy as np
import pytest

libero = pytest.importorskip("lerobot.envs.libero")


class _FakeSim:
    def __init__(self, n_layouts):
        self.layouts = [np.full(3, i, dtype=float) for i in range(n_layouts)]
        self.loaded = []
        self.robots = []
        self.success = False

    def seed(self, seed):
        pass

    def reset(self):
        return {}

    def set_init_state(self, state):
        self.loaded.append(int(state[0]))
        return {}

    def step(self, action):
        return {}, 0.0, False, {}

    def check_success(self):
        return self.success


def _env(stride=2, first=0, n_layouts=50):
    env = libero.LiberoEnv.__new__(libero.LiberoEnv)
    sim = _FakeSim(n_layouts)
    env._env, env.init_states, env._init_states = sim, True, sim.layouts
    env.init_state_id, env._reset_stride, env._seeded = first, stride, False
    env.num_steps_wait, env.control_mode = 0, "relative"
    env.task, env.task_id = "t", 0
    env._format_raw_obs = lambda raw: raw
    return env, sim


def _episode(env, sim, seed, succeed, hidden_successes=0):
    """One rollout batch as lerobot-eval runs it: seeded reset, steps, and on success the env's own reset plus the
    vector env's autoreset; the finished env keeps being stepped, and may succeed again, until the batch ends."""
    start = len(sim.loaded)
    env.reset(seed=seed)
    sim.success = succeed
    _, _, terminated, _, _ = env.step(np.zeros(7))
    if terminated:
        env.reset()  # SyncVectorEnv, AutoresetMode.SAME_STEP
        for _ in range(hidden_successes):
            env.step(np.zeros(7))
            env.reset()
    sim.success = False
    return sim.loaded[start]


@pytest.mark.parametrize("pattern", [(False, False, False), (True, False, True), (True, True, True)])
def test_seeded_layouts_do_not_depend_on_success(pattern):
    env, sim = _env(stride=2, first=1)
    used = [
        _episode(env, sim, seed=1000 + 2 * k, succeed=s, hidden_successes=2) for k, s in enumerate(pattern)
    ]
    assert used == [1, 3, 5]


def test_unseeded_env_keeps_one_layout_per_reset():
    env, sim = _env(stride=1)
    for _ in range(3):
        env.reset()
    assert sim.loaded == [0, 1, 2]
