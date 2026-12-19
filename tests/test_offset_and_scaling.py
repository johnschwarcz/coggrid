"""default_likelihood_offset and C_independent_likelihood_scaling: the sinusoids' bias, and their scale with n_contexts."""

from __future__ import annotations

import numpy as np
import pytest

from coggrid import CogGridConfig, EpisodeBatch, World, likelihood

SMALL = CogGridConfig(
    n_vars=80, n_held_out_vars=8, n_contexts=2, n_realizations=6,
    n_observations=4, n_steps=15, embedding_dim=10, seed=0,
)
FIELDS = ("observations", "p_obs__vals", "interactions", "joint_likelihood", "marginal_likelihood")


def _paper_sinusoids(cfg: CogGridConfig) -> np.ndarray:
    """The construction before these options existed, written out."""
    grid = np.linspace(-1.0, 1.0, cfg.n_roll + 1)[1:]
    base = cfg.likelihood_temp * np.sin(grid * np.pi * cfg.likelihood_freq)
    return np.stack([np.roll(base, r) for r in range(cfg.n_realizations)])


def _mean_term(cfg: CogGridConfig, n: int = 40_000) -> float:
    """Mean over realizations of the sinusoid read at the phase of random unit embeddings (Monte Carlo)."""
    rng = np.random.default_rng(0)
    k, q = rng.standard_normal((2, n, cfg.embedding_dim))
    z = np.einsum("nd,nd->n", k, q) / np.linalg.norm(k, axis=1) / np.linalg.norm(q, axis=1)
    return float(likelihood.soft_roll(z * cfg.z_scale, likelihood.get_sinusoids(cfg)).mean())


class TestOffset:
    def test_paper_leaves_the_sinusoids_as_they_were(self):
        for cfg in (CogGridConfig(), SMALL.replace(likelihood_temp=1.5, likelihood_freq=2.0)):
            cfg = cfg.replace(default_likelihood_offset="paper")
            assert np.array_equal(likelihood.get_sinusoids(cfg), _paper_sinusoids(cfg))
            assert likelihood.likelihood_offset_value(cfg) == 0.0

    def test_the_default_is_no_bias(self):
        assert CogGridConfig().default_likelihood_offset == 0.0
        assert _mean_term(CogGridConfig(default_likelihood_offset="paper")) == pytest.approx(0.58, abs=0.02)
        for cfg in (CogGridConfig(), CogGridConfig(z_ref_dim=10), CogGridConfig(embedding_dim=8), SMALL):
            assert abs(_mean_term(cfg)) < 0.02, cfg

    def test_a_number_is_added_to_the_no_bias_sinusoids(self):
        zero, shifted = (likelihood.get_sinusoids(SMALL.replace(default_likelihood_offset=b)) for b in (0.0, 0.3))
        np.testing.assert_allclose(shifted - zero, 0.3, rtol=0, atol=1e-12)
        assert likelihood.likelihood_offset_value(CogGridConfig()) == pytest.approx(-0.5786, abs=1e-4)

    @pytest.mark.parametrize("n_contexts", [2, 3, 4, 6])
    def test_no_drift_with_n_contexts(self, n_contexts):
        """Half the observations read 1 at any n_contexts without the bias; with it the share grows."""
        cfg = CogGridConfig(n_vars=200, n_contexts=n_contexts, seed=0)
        ones = World(cfg).sample_episodes(400, expose_likelihood=False, rng=1).observations.mean()
        assert abs(ones - 0.5) < 0.03
        if n_contexts >= 4:
            paper = World(cfg.replace(default_likelihood_offset="paper"))
            assert paper.sample_episodes(400, expose_likelihood=False, rng=1).observations.mean() > 0.6

    @pytest.mark.parametrize("n_contexts", [1, 2, 3])
    def test_the_tables_still_match_the_episodes(self, n_contexts):
        """p_obs__vals is the joint table read at ctx_vals, to the last bit, with the shifted sinusoids too."""
        cfg = SMALL.replace(n_contexts=n_contexts, default_likelihood_offset=0.4, C_independent_likelihood_scaling=True)
        batch = World(cfg).sample_episodes(30, rng=3)
        at_vals = batch.joint_likelihood[(np.arange(30)[:, None], np.arange(cfg.n_observations)[None, :], *[batch.ctx_vals[:, c, None] for c in range(n_contexts)])]
        assert np.array_equal(at_vals, batch.p_obs__vals)
        assert np.array_equal(likelihood.joint_likelihood(cfg, batch.interactions), batch.joint_likelihood)


class TestCScaling:
    def test_the_factor(self):
        scale = [likelihood.likelihood_C_scale(CogGridConfig(n_contexts=c, C_independent_likelihood_scaling=True)) for c in (1, 2, 3, 5)]
        assert scale == [1.0, 1.0, 3 ** -0.25, 10 ** -0.25]
        assert likelihood.likelihood_C_scale(CogGridConfig(n_contexts=5)) == 1.0

    @pytest.mark.parametrize("n_contexts", [1, 2])
    def test_no_change_up_to_two_contexts(self, n_contexts):
        cfg = SMALL.replace(n_contexts=n_contexts)
        a = World(cfg).sample_episodes(40, rng=2)
        b = World(cfg.replace(C_independent_likelihood_scaling=True)).sample_episodes(40, rng=2)
        for name in FIELDS:
            assert np.array_equal(getattr(a, name), getattr(b, name)), name

    def test_the_spread_stays_at_two_contexts(self):
        def spread(n_contexts: int, scaling: bool) -> float:
            cfg = CogGridConfig(n_vars=200, n_contexts=n_contexts, C_independent_likelihood_scaling=scaling, seed=0)
            p = World(cfg).sample_episodes(400, expose_likelihood=False, rng=1).p_obs__vals
            return float(np.std(np.log(p) - np.log1p(-p)))

        base = spread(2, False)
        for n_contexts in (3, 4, 6):
            assert spread(n_contexts, True) == pytest.approx(base, rel=0.1)
            assert spread(n_contexts, False) > 1.5 * base


class TestConfig:
    @pytest.mark.parametrize("value", ["centered", "", float("nan"), float("inf"), True, None, 10**400, [0.0]])
    def test_bad_offsets_are_refused(self, value):
        with pytest.raises(ValueError, match="default_likelihood_offset must be a finite number or 'paper'"):
            CogGridConfig(default_likelihood_offset=value)

    def test_good_offsets_and_numpy_scalars(self):
        assert CogGridConfig(default_likelihood_offset="paper").default_likelihood_offset == "paper"
        assert CogGridConfig(default_likelihood_offset=1).default_likelihood_offset == 1
        assert type(CogGridConfig(default_likelihood_offset=np.float64(0.25)).default_likelihood_offset) is float
        assert CogGridConfig(C_independent_likelihood_scaling=np.bool_(True)).C_independent_likelihood_scaling is True
        with pytest.raises(ValueError, match="C_independent_likelihood_scaling must be a bool"):
            CogGridConfig(C_independent_likelihood_scaling=1)

    def test_save_and_load_keep_them(self, tmp_path):
        cfg = SMALL.replace(n_contexts=3, default_likelihood_offset=0.3, C_independent_likelihood_scaling=True)
        batch = World(cfg).sample_episodes(5)
        back = EpisodeBatch.load(batch.save(tmp_path / "batch"))
        assert back.cfg == cfg
        paper = World(SMALL.replace(default_likelihood_offset="paper")).sample_episodes(5)
        assert EpisodeBatch.load(paper.save(tmp_path / "paper")).cfg.default_likelihood_offset == "paper"
