"""Behavioral tests: the properties the environment is supposed to have.

These pin the *contracts* — the things that should stay true even if the
generative model is later changed on purpose.
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest

from coggrid import (
    BeliefTrace,
    CogGridConfig,
    CogGridEnv,
    World,
    disentanglement,
    factorization_regret,
    run_observers,
    score_belief,
)
from coggrid.sampling import sample_contexts

SMALL = CogGridConfig(
    n_vars=80, n_held_out_vars=8, n_contexts=2, n_realizations=6,
    n_observations=4, n_steps=15, embedding_dim=10, seed=0,
)


@pytest.fixture(scope="module")
def world() -> World:
    return World(SMALL)


@pytest.fixture(scope="module")
def batch(world: World):
    return world.sample_episodes(200)


# ------------------------------------------------------------------- config
class TestConfig:
    def test_defaults_are_valid(self):
        assert CogGridConfig().n_held_out_vars == 50

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"n_contexts": 0},
            {"n_vars": -1},
            {"embedding_dim": 2, "n_observations": 5},
            {"n_vars": 5},                       # held-out split rounds to 0
            {"likelihood_temp": 0.0},
            {"n_vars": 20, "n_held_out_vars": 20},
            {"n_vars": 20, "n_contexts": 30, "allow_repeated_vars": False},
        ],
    )
    def test_rejects_bad_configs(self, kwargs):
        with pytest.raises(ValueError):
            CogGridConfig(**kwargs)

    @pytest.mark.parametrize("name", ["likelihood_temp", "likelihood_freq"])
    def test_float_parameters_must_be_finite_numbers(self, name):
        """NaN or inf would give NaN likelihoods and beliefs; a string would fail only once sampling."""
        for value in (float("nan"), float("inf"), -float("inf"), np.float64("nan"), 10**400, "1"):  # 10**400: past the largest float
            with pytest.raises(ValueError, match=f"{name} must be a finite number"):
                CogGridConfig(**{name: value})
        assert getattr(CogGridConfig(**{name: 3}), name) == 3  # an int will do

    def test_is_immutable(self):
        cfg = CogGridConfig()
        with pytest.raises(dataclasses.FrozenInstanceError):
            cfg.n_vars = 10  # type: ignore[misc]

    def test_replace_revalidates(self):
        with pytest.raises(ValueError):
            CogGridConfig().replace(n_contexts=0)

    def test_held_out_default_resolves_to_an_int(self):
        """``None`` is resolved during validation, so readers never see it."""
        assert CogGridConfig(n_vars=200).n_held_out_vars == 20
        assert CogGridConfig(n_vars=200).n_train_vars == 180

    def test_memory_report_mentions_the_blowup(self):
        report = CogGridConfig(n_contexts=4, n_realizations=20).memory_report(1000)
        assert "20^4" in report

    def test_fixed_z_scale_is_optional_and_validated(self):
        """Off unless asked for: ``None`` leaves the phases alone; otherwise a positive int."""
        assert CogGridConfig().fixed_z_scale is None and CogGridConfig().z_factor == 1.0
        assert CogGridConfig(embedding_dim=90, fixed_z_scale=30 ** -0.5).z_factor == pytest.approx(3 ** 0.5)
        assert type(CogGridConfig(fixed_z_scale=np.float64(0.2)).fixed_z_scale) is float
        for value in (0, -0.2, float("nan"), "0.2", True):
            with pytest.raises(ValueError, match="fixed_z_scale must be None or a positive number"):
                CogGridConfig(fixed_z_scale=value)


# ------------------------------------------------------- fixed Var(z)
class TestFixedInteractionVariance:
    """``fixed_z_scale`` holds the standard deviation of the interaction phases at that number whatever ``embedding_dim`` is."""

    def test_a_scale_of_one_changes_nothing(self):
        """``fixed_z_scale == 1 / sqrt(embedding_dim)`` scales by exactly 1 here, so every array equals the default's."""
        a = World(SMALL).sample_episodes(50, rng=1)
        b = World(SMALL.replace(fixed_z_scale=SMALL.embedding_dim ** -0.5)).sample_episodes(50, rng=1)
        for name in ("interactions", "p_obs__vals", "observations", "joint_likelihood", "marginal_likelihood"):
            assert np.array_equal(getattr(a, name), getattr(b, name)), name

    def test_every_phase_is_scaled_and_nothing_else_is_drawn_differently(self):
        a = World(SMALL).sample_episodes(50, rng=1)
        b = World(SMALL.replace(fixed_z_scale=0.5)).sample_episodes(50, rng=1)
        assert np.array_equal(a.ctx_inds, b.ctx_inds) and np.array_equal(a.ctx_vals, b.ctx_vals)
        assert np.array_equal(b.interactions, a.interactions * (0.5 * SMALL.embedding_dim ** 0.5))
        assert not np.allclose(a.p_obs__vals, b.p_obs__vals)

    @pytest.mark.parametrize("embedding_dim", [10, 30, 90])
    def test_the_variance_is_fixed_only_when_asked(self, embedding_dim):
        cfg = CogGridConfig(n_vars=200, embedding_dim=embedding_dim, seed=0)
        default = World(cfg).sample_episodes(2000, expose_likelihood=False).interactions.std()
        fixed = World(cfg.replace(fixed_z_scale=0.2)).sample_episodes(2000, expose_likelihood=False).interactions.std()
        assert default == pytest.approx(embedding_dim ** -0.5, rel=0.05)
        assert fixed == pytest.approx(0.2, rel=0.05)

    def test_the_tables_and_observers_follow_the_scaled_phases(self, tmp_path):
        from coggrid.world import EpisodeBatch

        batch = World(SMALL.replace(fixed_z_scale=0.5)).sample_episodes(30, rng=2)
        for b in range(10):
            assert np.allclose(batch.joint_likelihood[(b, slice(None), *batch.ctx_vals[b])], batch.p_obs__vals[b])
        lean = World(SMALL.replace(fixed_z_scale=0.5)).sample_episodes(30, rng=2, expose_likelihood=False)
        assert np.allclose(run_observers(lean)["joint"].belief, run_observers(batch)["joint"].belief)
        restored = EpisodeBatch.load(batch.save(tmp_path / "batch"))
        assert restored.cfg.fixed_z_scale == 0.5 and np.array_equal(restored.interactions, batch.interactions)


# ------------------------------------------------------------- generative
class TestGenerativeModel:
    def test_shapes(self, batch):
        cfg = batch.cfg
        assert batch.joint_likelihood.shape == (200, cfg.n_observations, *cfg.realization_shape)
        assert batch.marginal_likelihood.shape == (
            200, cfg.n_observations, cfg.n_contexts, cfg.n_realizations
        )
        assert batch.observations.shape == (200, cfg.n_steps, cfg.n_observations)
        assert batch.observations.dtype == bool

    def test_likelihoods_are_probabilities(self, batch):
        assert (batch.joint_likelihood > 0).all() and (batch.joint_likelihood < 1).all()

    def test_embeddings_orthonormal_across_channels(self, world):
        gram = np.einsum("sod,sed->soe", world.keys, world.keys)
        eye = np.eye(world.cfg.n_observations)
        assert np.allclose(gram, eye, atol=1e-10)

    def test_marginal_is_a_marginal_of_the_joint(self, batch):
        direct = batch.joint_likelihood.mean(axis=3)  # average out context 1
        assert np.allclose(batch.marginal_likelihood[:, :, 0, :], direct)

    def test_p_obs_matches_the_realized_cell(self, batch):
        for b in range(10):
            cell = batch.joint_likelihood[(b, slice(None), *batch.ctx_vals[b])]
            assert np.allclose(cell, batch.p_obs__vals[b])

    def test_observation_frequency_matches_p_obs(self, world):
        """Empirical Bernoulli frequency should track p_obs__vals."""
        batch = world.sample_episodes(400, rng=1)
        observed = batch.observations.mean(axis=1)
        assert np.abs(observed.mean(0) - batch.p_obs__vals.mean(0)).max() < 0.05


# ------------------------------------------------------------------ splits
class TestSplits:
    def test_held_out_uses_only_novel_vars(self, world):
        batch = world.sample_episodes(300, split="held_out", rng=2)
        assert (batch.ctx_inds < world.cfg.n_held_out_vars).all()

    def test_train_allows_at_most_one_novel_var(self, world):
        batch = world.sample_episodes(300, split="train", rng=3)
        novel = batch.ctx_inds < world.cfg.n_held_out_vars
        assert novel.sum(axis=1).max() <= 1

    def test_train_goal_is_never_novel(self, world):
        batch = world.sample_episodes(300, split="train", rng=4)
        goal_var = np.take_along_axis(
            batch.ctx_inds, batch.goal_ind[:, None], axis=1
        ).squeeze(1)
        assert (goal_var >= world.cfg.n_held_out_vars).all()

    def test_distinct_vars_by_default(self):
        world = World(SMALL)
        batch = world.sample_episodes(200)
        assert all(len(set(row)) == len(row) for row in batch.ctx_inds)

    @pytest.mark.parametrize("split", ["held_out", "train"])
    @pytest.mark.parametrize(
        "changes",
        [
            {"n_contexts": 3},
            {"n_contexts": 8},  # as many as held-out variables
        ],
    )
    def test_no_episode_repeats_a_variable(self, split, changes):
        cfg = SMALL.replace(**changes)
        batch = World(cfg).sample_episodes(2000, split=split, rng=5, expose_likelihood=False)
        ctx = batch.ctx_inds
        assert (ctx[:, 1:] > ctx[:, :-1]).all()  # sorted rows, so all distinct
        if split == "train":
            assert (ctx < cfg.n_held_out_vars).sum(axis=1).max() <= 1
            goal_var = np.take_along_axis(ctx, batch.goal_ind[:, None], axis=1)
            assert (goal_var >= cfg.n_held_out_vars).all()

    @pytest.mark.parametrize("split", ["held_out", "train"])
    def test_only_the_episodes_that_repeat_change(self, split):
        """A seed gives the episodes repeats would, except those that repeat."""
        cfg = SMALL.replace(n_contexts=3)
        old_world, new_world = World(cfg.replace(allow_repeated_vars=True)), World(cfg)
        for rng in (7, None):  # a fresh seed, then each world's own stream
            old = old_world.sample_episodes(1000, split=split, rng=rng, expose_likelihood=False)
            new = new_world.sample_episodes(1000, split=split, rng=rng, expose_likelihood=False)
            rows = np.sort(old.ctx_inds, axis=1)
            kept = ~(rows[:, 1:] == rows[:, :-1]).any(axis=1)
            assert 0 < kept.sum() < kept.size
            for name in ("ctx_inds", "goal_ind", "ctx_vals", "observations"):
                assert np.array_equal(getattr(new, name)[kept], getattr(old, name)[kept])
        assert new_world.rng.bit_generator.state == old_world.rng.bit_generator.state

    @pytest.mark.parametrize("split", ["held_out", "train"])
    @pytest.mark.parametrize("bit_generator", [np.random.PCG64, np.random.SFC64, np.random.MT19937, np.random.Philox])
    def test_redraws_draw_nothing_from_the_stream(self, bit_generator, split):
        """Whatever the bit generator, SFC64 included, which cannot jump."""
        cfg = SMALL.replace(n_contexts=3)
        old_rng, new_rng = (np.random.Generator(bit_generator(7)) for _ in range(2))
        old_ctx, old_goal = sample_contexts(cfg.replace(allow_repeated_vars=True), old_rng, split, 1000)
        new_ctx, new_goal = sample_contexts(cfg, new_rng, split, 1000)
        kept = ~(old_ctx[:, 1:] == old_ctx[:, :-1]).any(axis=1)  # the rows come sorted
        assert 0 < kept.sum() < kept.size
        assert np.array_equal(new_ctx[kept], old_ctx[kept]) and np.array_equal(new_goal[kept], old_goal[kept])
        assert new_rng.random() == old_rng.random()

    def test_redraws_do_not_replay_an_earlier_call(self):
        """Each call redraws from a fresh stream, however little the main stream moved in between.

        coggrid 0.4.0 redrew from a fixed jump ahead of the stream's position, so a call made once the stream had
        moved on by whole redraws replayed the previous call's redraws, shifted by as many rows.
        """
        from coggrid.sampling import _redraw_repeats

        held_out, train = np.arange(50), np.arange(50, 500)
        rng = np.random.default_rng(0)
        first, second = np.zeros((2, 200, 10), dtype=np.int64)  # every row repeats a variable
        _redraw_repeats(first, "held_out", held_out, train, rng)
        rng.random(10 * held_out.size)  # ten redraws' worth: each takes one number per held-out variable
        _redraw_repeats(second, "held_out", held_out, train, rng)
        assert (first[:, 1:] != first[:, :1]).all() and (second[:, 1:] != second[:, :1]).all()
        assert not (first[10:] == second[:-10]).all(axis=1).any()

    @pytest.mark.parametrize("split", ["held_out", "train"])
    def test_redrawn_episodes_follow_the_conditional_law(self, split):
        """Contexts are exactly the repeating sampler given distinct variables."""
        cfg = CogGridConfig(
            n_vars=10, n_held_out_vars=5, n_contexts=3, n_realizations=3,
            n_observations=2, embedding_dim=2, seed=0,
        )
        held, train = range(5), range(5, 10)
        pool = held if split == "held_out" else range(10)
        law: dict[tuple[int, ...], float] = {}
        for draw in itertools.product(pool, repeat=3):
            # Training episodes keep their first held-out variable and replace
            # the rest with independent training draws.
            novel = [i for i, x in enumerate(draw) if x in held][1:]
            novel = novel if split == "train" else []
            for refill in itertools.product(train, repeat=len(novel)):
                ctx = list(draw)
                for i, x in zip(novel, refill, strict=True):
                    ctx[i] = x
                if len(set(ctx)) == 3:
                    key = tuple(sorted(ctx))
                    law[key] = law.get(key, 0.0) + len(train) ** -len(novel)
        n = 200_000
        rng = np.random.default_rng(99)
        ctx, _ = sample_contexts(cfg, rng, split=split, batch_size=n)
        outcomes, counts = np.unique(ctx, axis=0, return_counts=True)
        observed = dict(zip(map(tuple, outcomes.tolist()), counts, strict=True))
        assert set(observed) <= set(law)
        expected = np.array([law[key] for key in law]) * n / sum(law.values())
        found = np.array([observed.get(key, 0) for key in law])
        chi2 = ((found - expected) ** 2 / expected).sum()
        assert chi2 < len(law) + 6 * (2 * len(law)) ** 0.5  # six sigma

    def test_one_context_has_no_split(self):
        """A lone variable is its episode's goal, so training covers every variable."""
        batch = World(SMALL.replace(n_contexts=1)).sample_episodes(500, split="train")
        assert (batch.ctx_inds < SMALL.n_held_out_vars).any()

    def test_rejects_unknown_split(self, world):
        with pytest.raises(ValueError, match="split"):
            world.sample_episodes(4, split="nonsense")  # type: ignore[arg-type]


# --------------------------------------------------------------- observers
class TestObservers:
    def test_beliefs_are_distributions(self, batch):
        for trace in run_observers(batch).values():
            assert np.allclose(trace.belief.sum(-1), 1.0)
            assert (trace.belief >= 0).all()

    def test_joint_dominates_naive(self, batch):
        traces = run_observers(batch)
        assert traces["joint"].final()["p_correct"] > traces["naive"].final()["p_correct"]
        assert traces["joint"].final()["mse"] < traces["naive"].final()["mse"]

    def test_evidence_accumulates(self, batch):
        curve = run_observers(batch)["joint"].mean_curves()["p_correct"]
        assert curve[-1] > curve[0]

    def test_identical_when_single_context(self):
        """With one active variable there is no interaction to lose."""
        world = World(SMALL.replace(n_contexts=1))
        traces = run_observers(world.sample_episodes(100))
        assert np.allclose(traces["joint"].belief, traces["naive"].belief, atol=1e-12)

    def test_regret_is_non_negative(self, batch):
        traces = run_observers(batch)
        assert (factorization_regret(traces["joint"], traces["naive"]) >= 0).all()

    def test_score_belief_rejects_wrong_shape(self, batch):
        with pytest.raises(ValueError, match="belief must have shape"):
            score_belief(np.zeros((200, 15, 99, 99)), batch)

    def test_no_underflow_at_long_horizons(self):
        """Log-space accumulation must stay finite at horizons that would underflow."""
        world = World(SMALL.replace(n_steps=4000))
        traces = run_observers(world.sample_episodes(16))
        for trace in traces.values():
            assert np.isfinite(trace.belief).all()
            assert np.allclose(trace.belief.sum(-1), 1.0)
            assert np.isfinite(trace.log_goal_belief).all()
            assert np.allclose(
                np.exp(trace.log_goal_belief), trace.goal_belief, rtol=0, atol=1e-10
            )
        for symmetric in (False, True):
            regret = factorization_regret(
                traces["joint"], traces["naive"], symmetric=symmetric
            )
            assert np.isfinite(regret).all()
            assert (regret >= -1e-12).all()


class TestPhaseStructure:
    """The interaction phase ``z`` enters the likelihood only as a shift of one sinusoid.

    The README and ``plot_interaction_phases`` both claim every likelihood table is
    one standard pattern, translated. These pin that down.
    """

    @staticmethod
    def _sinusoid(cfg, n_samples=4001):
        """The standard sinusoid, read off as the phase sweeps a turn."""
        from coggrid.likelihood import get_sinusoids, soft_roll

        turn = np.linspace(0.0, 1.0, n_samples)[:-1]
        return turn, soft_roll(turn, get_sinusoids(cfg))[:, 0]

    def test_the_shift_is_linear_in_the_interaction_phase(self):
        """The outer vector's Fourier phase advances by ``-2*pi*likelihood_freq*z``, with fixed amplitude."""
        from coggrid.likelihood import get_sinusoids, likelihood_offset_value, soft_roll

        for freq in (1.0, 2.0):
            cfg = CogGridConfig(n_vars=60, n_realizations=10,
                                likelihood_freq=freq, seed=0)
            sinusoids = get_sinusoids(cfg)
            # The offset adds one constant to every outer vector, whatever z is. Take it off:
            # this sum runs over the R realizations only, not a whole period, so it is not blind to constants.
            offset = likelihood_offset_value(cfg)
            r = np.arange(cfg.n_realizations)
            basis = np.exp(-2j * np.pi * freq * r / cfg.n_roll)

            zs = np.linspace(-0.45, 0.45, 31)
            comp = np.array([
                basis @ (soft_roll(np.array(z), sinusoids) - offset)
                for z in zs
            ])
            slope, intercept = np.polyfit(zs, np.unwrap(np.angle(comp)), 1)
            assert slope == pytest.approx(-2 * np.pi * freq, rel=0.02)
            # A pure phase shift leaves the amplitude alone.
            assert np.ptp(np.abs(comp)) / np.abs(comp).mean() < 0.15
            residual = np.abs(np.unwrap(np.angle(comp)) - (slope * zs + intercept))
            assert residual.max() < 0.1

    def test_every_likelihood_table_is_the_same_pattern_translated(self):
        """Rebuild each table from one sinusoid plus its two phases."""
        from coggrid.likelihood import sigmoid

        cfg = CogGridConfig(n_vars=200, n_contexts=2, n_realizations=10, seed=4)
        batch = World(cfg).sample_episodes(6)
        turn, sinusoid = self._sinusoid(cfg)
        r = np.arange(cfg.n_realizations)

        def sinusoid_at(position):
            return np.interp(np.mod(position, cfg.n_roll) / cfg.n_roll,
                             turn, sinusoid, period=1.0)

        worst = 0.0
        for e in range(batch.batch_size):
            for c in range(cfg.n_observations):
                z_ij, z_ji = batch.interactions[e, c, 0], batch.interactions[e, c, 1]
                rebuilt = sigmoid(np.outer(sinusoid_at(z_ij * cfg.n_roll - r),
                                           sinusoid_at(z_ji * cfg.n_roll - r)))
                worst = max(worst, np.abs(rebuilt - batch.joint_likelihood[e, c]).max())
        assert worst < 1e-5


# ------------------------------------------------------------ dis-entanglement
class TestDisentanglement:
    """Dis-entanglement, independently of anything that draws it."""

    @staticmethod
    def _episodes(n_contexts):
        batch = World(SMALL.replace(n_contexts=n_contexts)).sample_episodes(8)
        return batch, run_observers(batch)

    def test_is_the_jeffreys_divergence(self):
        """Jeffreys is the *sum* of both KL directions, not their average."""
        from coggrid.observers import _log_marginal_belief, _normalized_update

        batch, traces = self._episodes(2)
        conditioned = _normalized_update(_log_marginal_belief(traces["joint"], 2))
        naive = _normalized_update(_log_marginal_belief(traces["naive"], 2))
        forward = (conditioned * np.log(conditioned / naive)).sum(-1)
        reverse = (naive * np.log(naive / conditioned)).sum(-1)

        values = disentanglement(
            traces["joint"], traces["naive"], batch, per_variable=True
        )
        assert np.allclose(values, forward + reverse)
        assert values.max() > 0

    def test_naive_update_equals_the_evidence_likelihood(self):
        """Independent derivation: no beliefs, straight from the likelihood table.

        The naive observer's per-step update *is* the marginal likelihood of that
        step's evidence. Computing it both ways pins the whole update
        construction, and catches the underflow that belief ratios hit once an
        observer becomes confident.
        """
        from coggrid.observers import (
            LIKELIHOOD_FLOOR,
            _log_marginal_belief,
            _normalized_update,
        )

        for n_contexts in (1, 2, 3):
            batch, traces = self._episodes(n_contexts)
            via_belief = _normalized_update(
                _log_marginal_belief(traces["naive"], n_contexts)
            )
            p = np.clip(batch.marginal_likelihood, LIKELIHOOD_FLOOR, 1 - LIKELIHOOD_FLOOR)
            obs = batch.observations.astype(float)
            log_lik = np.einsum("bto,bocr->btcr", obs, np.log(p)) + np.einsum(
                "bto,bocr->btcr", 1 - obs, np.log1p(-p)
            )
            direct = np.exp(log_lik - log_lik.max(-1, keepdims=True))
            direct /= direct.sum(-1, keepdims=True)
            assert np.allclose(via_belief, direct, atol=1e-12)

    def test_joint_update_differs_from_the_marginal_likelihood(self):
        """The joint observer reads the same evidence differently — that is the point."""
        from coggrid.observers import _log_marginal_belief, _normalized_update

        _, traces = self._episodes(2)
        joint = _normalized_update(_log_marginal_belief(traces["joint"], 2))
        naive = _normalized_update(_log_marginal_belief(traces["naive"], 2))
        assert np.abs(joint - naive).max() > 1e-3

    def test_vanishes_when_there_is_nothing_to_factorize(self):
        batch, traces = self._episodes(1)
        values = disentanglement(traces["joint"], traces["naive"], batch)
        assert values.shape == (8, SMALL.n_steps)
        assert np.allclose(values, 0.0, atol=1e-9)

    @pytest.mark.parametrize("n_contexts", [1, 2, 3])
    def test_goal_slice_matches_the_per_variable_form(self, n_contexts):
        batch, traces = self._episodes(n_contexts)
        per_var = disentanglement(
            traces["joint"], traces["naive"], batch, per_variable=True
        )
        goal = disentanglement(traces["joint"], traces["naive"], batch)
        expected = per_var[np.arange(batch.batch_size), :, batch.goal_ind]
        assert np.array_equal(goal, expected)


# ------------------------------------------------------- factorization regret
def _logsumexp(x, axis):
    peak = x.max(axis=axis, keepdims=True)
    return peak + np.log(np.exp(x - peak).sum(axis=axis, keepdims=True))


class TestFactorizationRegret:
    """Factorization regret, exact however confident the observers become."""

    @staticmethod
    def _log_goal_beliefs(batch):
        """Both observers' log beliefs over the goal, straight from the likelihood table.

        Episode by episode, in log space throughout, sharing no code with the
        observers: the naive table is the joint one averaged over the other variables.
        """
        from coggrid.observers import LIKELIHOOD_FLOOR

        ones = batch.observations.cumsum(axis=1, dtype=float)
        zeros = np.arange(1, batch.n_steps + 1)[:, None] - ones
        joint, naive = [], []
        for b in range(batch.batch_size):
            # (n_observations, goal value, every combination of the other values)
            table = np.moveaxis(batch.joint_likelihood[b], 1 + batch.goal_ind[b], 1)
            table = table.reshape(*table.shape[:2], -1)
            for out, p in ((joint, table), (naive, table.mean(-1, keepdims=True))):
                p = np.clip(p, LIKELIHOOD_FLOOR, 1 - LIKELIHOOD_FLOOR)
                log_lik = np.einsum("to,ork->trk", ones[b], np.log(p)) + np.einsum(
                    "to,ork->trk", zeros[b], np.log1p(-p)
                )
                marginal = _logsumexp(log_lik, -1)[..., 0]
                out.append(marginal - _logsumexp(marginal, -1))
        return np.stack(joint), np.stack(naive)

    @pytest.mark.parametrize("n_steps", [15, 300, 1000, 4000])
    @pytest.mark.parametrize("n_contexts", [1, 2, 3])
    def test_matches_an_independent_computation(self, n_contexts, n_steps):
        """At every horizon, including those where the shortcuts give out.

        From 1000 steps clipping caps the regret, and by 4000 the beliefs
        underflow to 0. At 300, some episodes' beliefs come near underflow and
        others' do not, which the joint observer computes two ways.
        """
        cfg = SMALL.replace(n_contexts=n_contexts, n_steps=n_steps)
        # A seed whose four episodes reach each of those regimes, at 2 contexts and at 3.
        batch = World(cfg).sample_episodes(4, rng=13)
        traces = run_observers(batch)
        joint, naive = traces["joint"], traces["naive"]
        log_p, log_q = self._log_goal_beliefs(batch)
        np.testing.assert_allclose(joint.log_goal_belief, log_p, rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(naive.log_goal_belief, log_q, rtol=1e-12, atol=1e-9)

        forward = (np.exp(log_p) * (log_p - log_q)).sum(-1)
        reverse = (np.exp(log_q) * (log_q - log_p)).sum(-1)
        regret = factorization_regret(joint, naive)
        np.testing.assert_allclose(regret, forward, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(
            factorization_regret(joint, naive, symmetric=True), (forward + reverse) / 2,
            rtol=1e-9, atol=1e-9,
        )
        lean = run_observers(batch, keep_log_posterior=False)["joint"]
        assert np.array_equal(lean.log_goal_belief, joint.log_goal_belief)

        if n_contexts > 1 and n_steps >= 1000:
            clipped = factorization_regret(joint, naive, clip=1e-15)
            assert clipped.max() < 34.6 < regret.max()
        if n_contexts > 1 and n_steps == 4000:
            assert (naive.goal_belief == 0).any()
            bare = [dataclasses.replace(t, log_goal_belief=None) for t in (joint, naive)]
            assert factorization_regret(*bare).max() < 709 < regret.max()

    @pytest.mark.parametrize("symmetric", [False, True])
    def test_clip_is_the_old_formula(self, batch, symmetric):
        """``clip=1e-15`` is coggrid 0.3.0's arithmetic, bit for bit: the paper's regret curves."""
        traces = run_observers(batch)
        p = np.clip(traces["joint"].goal_belief, 1e-15, 1.0 - 1e-15)
        q = np.clip(traces["naive"].goal_belief, 1e-15, 1.0 - 1e-15)
        forward = (p * np.log(p / q)).sum(-1)
        expected = (forward + (q * np.log(q / p)).sum(-1)) / 2.0 if symmetric else forward
        got = factorization_regret(
            traces["joint"], traces["naive"], symmetric=symmetric, clip=1e-15
        )
        assert np.array_equal(got, expected)

    def test_eps_is_a_deprecated_alias_of_clip(self, batch):
        joint, naive = run_observers(batch).values()
        with pytest.deprecated_call():
            old = factorization_regret(joint, naive, eps=1e-6)
        assert np.array_equal(old, factorization_regret(joint, naive, clip=1e-6))
        with pytest.raises(TypeError, match="not both"):
            factorization_regret(joint, naive, clip=1e-6, eps=1e-6)
        # 0.3.0 took eps=0, so the error names the argument the caller passed.
        with pytest.deprecated_call(), pytest.raises(ValueError, match="eps must be in"):
            factorization_regret(joint, naive, eps=0.0)

    @pytest.mark.parametrize("clip", [0.0, -1e-15, 0.5, 1.0, float("nan")])
    def test_rejects_a_bad_clip(self, batch, clip):
        joint, naive = run_observers(batch).values()
        with pytest.raises(ValueError, match="clip must be in"):
            factorization_regret(joint, naive, clip=clip)

    @pytest.mark.filterwarnings("error")
    def test_traces_built_by_hand(self, batch):
        """Without log beliefs it reads the probabilities.

        Either way an impossible value adds 0 to the divergence, not ``0 * inf = NaN``.
        """
        joint, naive = run_observers(batch).values()
        bare = [dataclasses.replace(t, log_goal_belief=None) for t in (joint, naive)]
        np.testing.assert_allclose(
            factorization_regret(*bare), factorization_regret(joint, naive),
            rtol=1e-12, atol=1e-12,
        )

        p, q = np.array([[[0.5, 0.5, 0.0]]]), np.array([[[0.25, 0.75, 0.0]]])
        forward = 0.5 * np.log(0.5 / 0.25) + 0.5 * np.log(0.5 / 0.75)
        reverse = 0.25 * np.log(0.25 / 0.5) + 0.75 * np.log(0.75 / 0.5)
        with np.errstate(divide="ignore"):
            log_p, log_q = np.log(p), np.log(q)
        for log_beliefs in ((log_p, log_q), (None, None)):
            pair = [
                dataclasses.replace(t, goal_belief=b, log_goal_belief=log_b)
                for t, b, log_b in zip((joint, naive), (p, q), log_beliefs, strict=True)
            ]
            np.testing.assert_allclose(factorization_regret(*pair), [[forward]])
            np.testing.assert_allclose(
                factorization_regret(*pair, symmetric=True), [[(forward + reverse) / 2]]
            )

    def test_log_beliefs_that_no_longer_match(self, batch):
        """Swap another belief into a trace, an agent's, say, and it keeps its old log belief.

        That one no longer matches ``goal_belief``, so the probabilities are read instead.
        """
        joint, naive = run_observers(batch).values()
        agent = np.full_like(naive.belief, 1.0 / batch.cfg.n_realizations)
        swapped = dataclasses.replace(naive, belief=agent, **score_belief(agent, batch))
        bare = dataclasses.replace(swapped, log_goal_belief=None)
        regret = factorization_regret(joint, swapped)
        assert np.array_equal(regret, factorization_regret(joint, bare))
        assert not np.allclose(regret, factorization_regret(joint, naive))

        # Nor does a log belief off by a constant, which is not normalized.
        unnormalized = dataclasses.replace(joint, log_goal_belief=joint.log_goal_belief + 3.0)
        np.testing.assert_allclose(
            factorization_regret(unnormalized, naive), factorization_regret(joint, naive),
            rtol=1e-12, atol=1e-12,
        )

    def test_traces_pickled_by_0_3_0(self, batch):
        """They unpickle without ``log_goal_belief``, which 0.3.0 did not have.

        So the probabilities are read, as for a trace built by hand.
        """
        joint, naive = run_observers(batch).values()
        old = []
        for trace in (joint, naive):
            unpickled = object.__new__(BeliefTrace)
            for field in dataclasses.fields(BeliefTrace)[:-1]:  # what unpickling sets
                object.__setattr__(unpickled, field.name, getattr(trace, field.name))
            old.append(unpickled)
        bare = [dataclasses.replace(t, log_goal_belief=None) for t in (joint, naive)]
        assert np.array_equal(factorization_regret(*old), factorization_regret(*bare))


# ----------------------------------------------------------- reproducibility
class TestReproducibility:
    def test_same_seed_same_batch(self):
        a = World(SMALL).sample_episodes(20, rng=99)
        b = World(SMALL).sample_episodes(20, rng=99)
        assert np.array_equal(a.observations, b.observations)
        assert np.array_equal(a.ctx_inds, b.ctx_inds)

    def test_different_seed_different_batch(self):
        a = World(SMALL).sample_episodes(20, rng=1)
        b = World(SMALL).sample_episodes(20, rng=2)
        assert not np.array_equal(a.observations, b.observations)

    def test_roundtrip_through_disk(self, batch, tmp_path):
        from coggrid.world import EpisodeBatch

        restored = EpisodeBatch.load(batch.save(tmp_path / "batch"))
        assert restored.cfg == batch.cfg
        assert np.array_equal(restored.observations, batch.observations)
        assert np.allclose(restored.joint_likelihood, batch.joint_likelihood)

    def test_numpy_scalars_become_python_numbers(self):
        """A sweep over ``np.linspace`` or ``np.arange`` hands the config NumPy scalars; it keeps the numbers they hold."""
        cfg = CogGridConfig(
            n_vars=np.int64(80), n_contexts=np.arange(4)[3], likelihood_temp=np.float64(1.5),
            likelihood_freq=np.float32(2.0), allow_repeated_vars=np.bool_(False), seed=np.int64(0),
        )
        assert cfg == CogGridConfig(n_vars=80, n_contexts=3, likelihood_temp=1.5, likelihood_freq=2.0, seed=0)
        for field in dataclasses.fields(cfg):
            assert not isinstance(getattr(cfg, field.name), np.generic), field.name
        assert type(cfg.n_held_out_vars) is int
        assert type(CogGridConfig(likelihood_temp=np.longdouble(1.5)).likelihood_temp) is float  # which .item() leaves as it is

    def test_roundtrip_with_numpy_scalars(self, tmp_path):
        from coggrid.world import EpisodeBatch

        cfg = SMALL.replace(n_steps=np.int64(5), likelihood_temp=np.float64(1.5), seed=np.int64(3))
        batch = World(cfg).sample_episodes(4)
        restored = EpisodeBatch.load(batch.save(tmp_path / "batch"))
        assert restored.cfg == cfg
        assert np.array_equal(restored.observations, batch.observations)

    def test_loads_numpy_scalars_saved_by_0_4_0(self, batch, tmp_path):
        """Under NumPy 2, coggrid 0.4.0 saved them as ``np.int64(15)``, which is not a literal."""
        from coggrid.world import EpisodeBatch

        path = batch.save(tmp_path / "batch")
        with np.load(path) as data:
            arrays = dict(data)

        def load(config):
            np.savez_compressed(path, **{**arrays, "_config": np.array([config])})
            return EpisodeBatch.load(path)

        old = (
            "{'n_vars': np.int64(80), 'n_contexts': 2, 'n_realizations': 6, 'n_observations': 4, 'n_steps': np.int64(15), "
            "'embedding_dim': 10, 'likelihood_temp': np.float64(2.0), 'likelihood_freq': np.float32(1.0), 'batch_size': 1000, "
            "'n_held_out_vars': np.int64(8), 'allow_repeated_vars': np.False_, 'seed': np.int64(0)}"
        )
        # Saved before default_likelihood_offset existed, so drawn with unshifted sinusoids: their bias, restored exactly.
        from coggrid.likelihood import _sinusoid_moments

        assert load(old).cfg == batch.cfg.replace(default_likelihood_offset=_sinusoid_moments(batch.cfg)[0])
        with pytest.raises(ValueError):  # any other call is still refused
            load(old.replace("np.int64(80)", "int(80)"))

    def test_select_preserves_content(self, batch):
        one = batch.select(3)
        assert len(one) == 1
        assert np.array_equal(one.observations[0], batch.observations[3])


# ---------------------------------------------------------------- gym api
class TestGymEnv:
    def test_reset_step_contract(self):
        env = CogGridEnv(SMALL, seed=0)
        obs, info = env.reset()
        assert env.observation_space.contains(obs)
        steps = 0
        terminated = False
        while not terminated:
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            steps += 1
            assert env.observation_space.contains(obs)
            assert not truncated
        assert steps == SMALL.n_steps

    @pytest.mark.filterwarnings("error")
    @pytest.mark.parametrize("expose_likelihood", [False, True])
    def test_passes_gymnasiums_env_checker(self, expose_likelihood):
        from gymnasium.utils.env_checker import check_env

        check_env(CogGridEnv(SMALL, expose_likelihood=expose_likelihood, seed=0), skip_render_check=True)

    def test_gym_make_with_render_mode_none(self):
        """Generic training scripts pass ``render_mode=None``; any other mode is refused, since nothing is drawn."""
        import gymnasium as gym
        from gymnasium.envs.registration import EnvSpec

        # The spec register() adds, without touching the global registry.
        spec = EnvSpec("CogGrid-v0", entry_point="coggrid.env:CogGridEnv")
        env = gym.make(spec, cfg=SMALL, seed=0, render_mode=None)
        assert env.render_mode is None and env.unwrapped.metadata["render_modes"] == []
        assert env.observation_space.contains(env.reset()[0])
        with pytest.raises(ValueError, match="render_mode"):
            CogGridEnv(SMALL, render_mode="human")

    def test_np_random_does_not_replay_the_episode_stream(self):
        env = CogGridEnv(SMALL)
        env.reset(seed=5)
        assert env.np_random.random() != np.random.default_rng(5).random()

    def test_np_random_seed_reports_the_seed(self):
        """Gymnasium 1.0 added ``np_random_seed``, which reads -1, unknown, unless reset records the seed."""
        if not hasattr(CogGridEnv, "np_random_seed"):
            pytest.skip("Gymnasium < 1.0 has no np_random_seed")
        env = CogGridEnv(SMALL)
        env.reset(seed=42)
        assert env.np_random_seed == 42
        env.reset(seed=np.int64(7))
        env.reset()
        assert env.np_random_seed == 7 and type(env.np_random_seed) is int

    def test_step_before_reset_raises(self):
        with pytest.raises(RuntimeError, match="reset"):
            CogGridEnv(SMALL).step(0)

    def test_rejects_out_of_range_action(self):
        env = CogGridEnv(SMALL, seed=0)
        env.reset()
        with pytest.raises(ValueError, match="Discrete"):
            env.step(SMALL.n_realizations)

    @pytest.mark.parametrize("action", [2.7, 2.0, np.float64(1.0), "2", np.array([1])])
    def test_rejects_a_non_integer_action(self, action):
        """Refused rather than truncated: ``int(2.7)`` would score a guess of 2."""
        env = CogGridEnv(SMALL, seed=0)
        env.reset()
        with pytest.raises(TypeError, match="action must be an integer"):
            env.step(action)
        assert env.step(1)[4]["step"] == 1  # the refused action did not count as a step

    @pytest.mark.parametrize("action", [1, np.int64(1), np.uint8(1), np.array(1)])
    def test_accepts_any_integer_action(self, action):
        env = CogGridEnv(SMALL, seed=0)
        env.reset()
        assert env.step(action)[4]["step"] == 1

    def test_perfect_agent_scores_every_dense_step(self):
        env = CogGridEnv(SMALL, reward_mode="dense", seed=0)
        _, info = env.reset()
        total = sum(env.step(info["goal_val"])[1] for _ in range(SMALL.n_steps))
        assert total == pytest.approx(SMALL.n_steps)

    def test_reward_is_terminal_by_default(self):
        env = CogGridEnv(SMALL, seed=0)
        _, info = env.reset()
        rewards = [env.step(info["goal_val"])[1] for _ in range(SMALL.n_steps)]
        assert rewards[:-1] == [0.0] * (SMALL.n_steps - 1)
        assert rewards[-1] == 1.0

    def test_seeded_reset_is_reproducible(self):
        a = CogGridEnv(SMALL).reset(seed=5)[0]
        b = CogGridEnv(SMALL).reset(seed=np.int64(5))[0]  # a numpy integer seeds the same way
        assert np.array_equal(a["observation"], b["observation"])
        assert np.array_equal(a["ctx_inds"], b["ctx_inds"])

    def test_seeded_reset_makes_an_unseeded_env_reproducible(self):
        """``gym.make("CogGrid-v0")`` then ``reset(seed=0)``: the first reset draws the world from that seed too."""
        cfg = SMALL.replace(seed=None)

        def rollout(env):
            seen = []
            for episode in range(3):  # a seeded reset, then two that carry on from it
                seen.append(env.reset(seed=0 if episode == 0 else None))
                seen.extend(env.step(1)[::4] for _ in range(cfg.n_steps))  # (observation, info)
            return seen

        a, b = (CogGridEnv(cfg, expose_likelihood=True) for _ in range(2))
        for (obs_a, info_a), (obs_b, info_b) in zip(rollout(a), rollout(b), strict=True):
            for key in obs_a:
                assert np.array_equal(obs_a[key], obs_b[key]), key
            for key in info_a:  # p_obs__vals, joint_likelihood and marginal_likelihood among them
                assert np.array_equal(info_a[key], info_b[key]), key
        # The world a constructor seed would have given.
        assert np.array_equal(a.world.keys, CogGridEnv(cfg, seed=0).world.keys)

    def test_only_a_first_seeded_reset_draws_the_world(self):
        cfg = SMALL.replace(seed=None)
        env = CogGridEnv(cfg)
        env.reset(seed=3)
        world = env.world
        env.reset(seed=4)
        assert env.world is world and env.cfg.seed == 3
        late = CogGridEnv(cfg)
        unseeded = late.world
        late.reset()
        late.reset(seed=3)  # episodes have come from the unseeded world, so it stays
        assert late.world is unseeded
        for env in (CogGridEnv(SMALL), CogGridEnv(cfg, seed=5), CogGridEnv(world=World(cfg))):
            given = env.world  # a seed, or a world, from the start
            env.reset(seed=3)
            assert env.world is given

    def test_a_world_taken_after_the_first_seeded_reset_is_shared(self):
        """The order the README gives: that reset replaces the world, so one taken before it is left behind."""
        cfg = SMALL.replace(seed=None)
        train = CogGridEnv(cfg, split="train")
        early = CogGridEnv(world=train.world)  # too soon
        train.reset(seed=0)
        held_out = CogGridEnv(world=train.world)
        held_out.reset(seed=1)
        train.reset(seed=2)
        assert held_out.world is train.world and np.array_equal(held_out.world.keys, train.world.keys)
        assert early.world is not train.world

    def test_a_constructor_seed_shares_one_world_across_vector_copies(self):
        """A vector env seeds its copies 0, 1, 2: each draws its own world, unless the constructor fixed one."""
        from gymnasium.vector import SyncVectorEnv

        cfg = SMALL.replace(seed=None)
        apart = SyncVectorEnv([lambda: CogGridEnv(cfg)] * 3)
        shared = SyncVectorEnv([lambda: CogGridEnv(cfg, seed=7)] * 3)
        keys = []
        for envs in (apart, shared):
            envs.reset(seed=0)
            keys.append([env.unwrapped.world.keys for env in envs.envs])
        assert not np.array_equal(keys[0][0], keys[0][1])
        assert all(np.array_equal(keys[1][0], k) for k in keys[1][1:])

    @pytest.mark.filterwarnings("error")
    def test_an_unseeded_env_passes_gymnasiums_env_checker(self):
        """A world drawn by a first seeded reset passes the checker, whose own first reset has no seed."""
        from gymnasium.utils.env_checker import check_env

        env = CogGridEnv(SMALL.replace(seed=None))
        env.reset(seed=0)
        world = env.world
        assert world.cfg.seed == 0  # drawn by that reset
        check_env(env, skip_render_check=True)
        assert env.world is world  # the checker's seeded resets keep it

    def test_env_episode_is_scoreable(self):
        """The episode an agent saw can be handed straight to an observer."""
        env = CogGridEnv(SMALL, seed=0)
        env.reset()
        traces = run_observers(env.episode)
        assert traces["joint"].belief.shape[0] == 1
