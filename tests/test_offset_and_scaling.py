"""likelihood_offset and fixed_logit_std: the sinusoids' bias, and the logit's standard deviation."""

from __future__ import annotations

import math

import numpy as np
import pytest

from coggrid import CogGridConfig, EpisodeBatch, World, likelihood

SMALL = CogGridConfig(
    n_vars=80, n_held_out_vars=8, n_contexts=2, n_realizations=6,
    n_observations=4, n_steps=15, embedding_dim=10, seed=0,
)
FIELDS = ("observations", "p_obs__vals", "interactions", "joint_likelihood", "marginal_likelihood")


def _unshifted(cfg: CogGridConfig) -> np.ndarray:
    """The sinusoids as built before the offset existed, written out."""
    grid = np.linspace(-1.0, 1.0, cfg.n_roll + 1)[1:]
    base = cfg.likelihood_temp * np.sin(grid * np.pi * cfg.likelihood_freq)
    return np.stack([np.roll(base, r) for r in range(cfg.n_realizations)])


def _bias(cfg: CogGridConfig, n: int = 40_000) -> float:
    """Mean over realizations of the sinusoid read at the phase of random unit embeddings (Monte Carlo)."""
    rng = np.random.default_rng(0)
    k, q = rng.standard_normal((2, n, cfg.embedding_dim))
    z = np.einsum("nd,nd->n", k, q) / np.linalg.norm(k, axis=1) / np.linalg.norm(q, axis=1)
    return float(likelihood.soft_roll(z * cfg.z_factor, likelihood.get_sinusoids(cfg)).mean())


def _logit_sd(cfg: CogGridConfig, n: int = 3000) -> float:
    """Standard deviation of the logit that generated the observations, over episodes and observables."""
    p = World(cfg).sample_episodes(n, expose_likelihood=False, rng=1).p_obs__vals
    return float(np.std(np.log(p) - np.log1p(-p)))


class TestOffset:
    def test_the_default_is_no_bias(self):
        assert CogGridConfig().likelihood_offset == 0.0
        for cfg in (CogGridConfig(), CogGridConfig(fixed_z_std=0.3), CogGridConfig(embedding_dim=8), SMALL):
            assert abs(_bias(cfg)) < 0.02, cfg

    def test_the_offset_sets_the_bias(self):
        assert _bias(CogGridConfig(likelihood_offset=0.4)) == pytest.approx(0.4, abs=0.02)
        assert _bias(CogGridConfig(likelihood_offset=0.4, fixed_logit_std=3.0)) == pytest.approx(0.4, abs=0.02)
        zero, shifted = (likelihood.get_sinusoids(SMALL.replace(likelihood_offset=b)) for b in (0.0, 0.3))
        np.testing.assert_allclose(shifted - zero, 0.3, rtol=0, atol=1e-12)

    def test_the_unshifted_bias_reproduces_the_old_sinusoids_exactly(self):
        """The paper's sinusoids were not shifted: their own bias, about 0.579 at the defaults, as the offset gives them back bit for bit."""
        for cfg in (CogGridConfig(), SMALL.replace(likelihood_temp=1.5, likelihood_freq=2.0), CogGridConfig(fixed_z_std=0.3)):
            bias = likelihood._sinusoid_moments(cfg)[0]
            assert np.array_equal(likelihood.get_sinusoids(cfg.replace(likelihood_offset=bias)), _unshifted(cfg))
        assert likelihood._sinusoid_moments(CogGridConfig())[0] == pytest.approx(0.5786, abs=1e-4)
        assert likelihood._sinusoid_shift(CogGridConfig()) == pytest.approx(-0.5786, abs=1e-4)

    @pytest.mark.parametrize("n_contexts", [2, 3, 4, 6])
    def test_no_drift_with_n_contexts(self, n_contexts):
        """Half the observations read 1 at any n_contexts without a bias; with the unshifted sinusoids' bias the share grows."""
        cfg = CogGridConfig(n_vars=200, n_contexts=n_contexts, seed=0)
        ones = World(cfg).sample_episodes(400, expose_likelihood=False, rng=1).observations.mean()
        assert abs(ones - 0.5) < 0.03
        if n_contexts >= 4:
            biased = World(cfg.replace(likelihood_offset=likelihood._sinusoid_moments(cfg)[0]))
            assert biased.sample_episodes(400, expose_likelihood=False, rng=1).observations.mean() > 0.6

    @pytest.mark.parametrize("n_contexts", [1, 2, 3])
    def test_the_tables_still_match_the_episodes(self, n_contexts):
        """p_obs__vals is the joint table read at ctx_vals, to the last bit, with shifted and scaled sinusoids too."""
        cfg = SMALL.replace(n_contexts=n_contexts, likelihood_offset=0.4, fixed_logit_std=2.0)
        batch = World(cfg).sample_episodes(30, rng=3)
        grid = (np.arange(30)[:, None], np.arange(cfg.n_observations)[None, :], *[batch.ctx_vals[:, c, None] for c in range(n_contexts)])
        assert np.array_equal(batch.joint_likelihood[grid], batch.p_obs__vals)
        assert np.array_equal(likelihood.joint_likelihood(cfg, batch.interactions), batch.joint_likelihood)


class TestFixedLikelihoodScale:
    @pytest.mark.parametrize("offset", [0.0, 0.4])
    @pytest.mark.parametrize("n_contexts", [1, 2, 3, 4, 6])
    def test_the_logit_has_that_standard_deviation(self, n_contexts, offset):
        cfg = CogGridConfig(n_vars=300, n_contexts=n_contexts, likelihood_offset=offset, fixed_logit_std=1.5, seed=0)
        assert _logit_sd(cfg) == pytest.approx(1.5, rel=0.04)

    def test_bigger_is_wider_and_none_leaves_it_alone(self):
        def sd(n_contexts: int, scale: float | None) -> float:
            return _logit_sd(CogGridConfig(n_vars=300, n_contexts=n_contexts, fixed_logit_std=scale, seed=0), n=1000)

        assert sd(3, 0.5) < sd(3, 1.0) < sd(3, 2.0)
        assert sd(6, None) > 1.5 * sd(2, None)  # unfixed, the spread grows with the number of pairs
        assert likelihood.likelihood_factor(CogGridConfig()) == 1.0

    def test_temperature_no_longer_sets_the_spread(self):
        """With the scale fixed and no bias, the sinusoids are the same whatever likelihood_temp is."""
        a, b = (likelihood.get_sinusoids(CogGridConfig(n_contexts=3, likelihood_temp=t, fixed_logit_std=1.5)) for t in (1.0, 4.0))
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)

    def test_the_factor_depends_on_the_config_only(self):
        """The same factor for every episode and world: it varies with n_contexts, never with which variables are active or their phases."""
        cfg = CogGridConfig(n_contexts=3, fixed_logit_std=1.5, seed=0)
        assert likelihood.likelihood_factor(cfg) == likelihood.likelihood_factor(cfg.replace(seed=7, n_vars=300))
        assert likelihood.likelihood_factor(cfg) != likelihood.likelihood_factor(cfg.replace(n_contexts=4))
        a, b = World(cfg).sample_episodes(50, rng=1), World(cfg.replace(seed=7)).sample_episodes(50, rng=2)
        assert not np.array_equal(a.interactions, b.interactions)
        for batch in (a, b):  # every table is the one sinusoid, read at that episode's phases
            assert np.array_equal(likelihood.joint_likelihood(cfg, batch.interactions), batch.joint_likelihood)

    def test_the_unscaled_spread_leaves_the_sinusoids_alone(self):
        cfg = CogGridConfig(n_contexts=3)
        _, var, _ = likelihood._sinusoid_moments(cfg)
        unscaled_sd = math.sqrt(3) * var  # three pairs, no bias: variance 3 var^2
        scaled = likelihood.get_sinusoids(cfg.replace(fixed_logit_std=unscaled_sd))
        np.testing.assert_allclose(scaled, likelihood.get_sinusoids(cfg), rtol=0, atol=1e-12)


class TestConfig:
    @pytest.mark.parametrize("value", ["paper", "", float("nan"), float("inf"), True, None, 10**400, [0.0]])
    def test_bad_offsets_are_refused(self, value):
        with pytest.raises(ValueError, match="likelihood_offset must be a finite number"):
            CogGridConfig(likelihood_offset=value)

    @pytest.mark.parametrize("value", [0, -1.5, float("nan"), float("inf"), "1.5", True])
    def test_bad_likelihood_scales_are_refused(self, value):
        with pytest.raises(ValueError, match="fixed_logit_std must be None or a positive number"):
            CogGridConfig(fixed_logit_std=value)

    def test_numpy_scalars(self):
        assert CogGridConfig(likelihood_offset=1).likelihood_offset == 1
        assert type(CogGridConfig(likelihood_offset=np.float64(0.25)).likelihood_offset) is float
        assert type(CogGridConfig(fixed_logit_std=np.float32(1.5)).fixed_logit_std) is float

    def test_save_and_load_keep_them(self, tmp_path):
        cfg = SMALL.replace(n_contexts=3, likelihood_offset=0.3, fixed_logit_std=1.5, fixed_z_std=0.25)
        batch = World(cfg).sample_episodes(5)
        assert EpisodeBatch.load(batch.save(tmp_path / "batch")).cfg == cfg

    def test_files_from_0_5_load_as_they_were_drawn(self, tmp_path):
        """coggrid 0.5 wrote z_ref_dim = d (standard deviation 1 / sqrt(d)) and drew every batch with unshifted sinusoids."""
        path = World(SMALL).sample_episodes(5).save(tmp_path / "batch")
        with np.load(path) as data:
            arrays = dict(data)
        old = repr({
            "n_vars": 80, "n_contexts": 2, "n_realizations": 6, "n_observations": 4, "n_steps": 15, "embedding_dim": 10,
            "likelihood_temp": 2.0, "likelihood_freq": 1.0, "batch_size": 1000, "n_held_out_vars": 8,
            "allow_repeated_vars": False, "seed": 0, "z_ref_dim": 5,
        })
        np.savez_compressed(path, **{**arrays, "_config": np.array([old])})
        back = EpisodeBatch.load(path).cfg
        assert back.fixed_z_std == pytest.approx(5 ** -0.5) and back.z_factor == pytest.approx(math.sqrt(10 / 5))
        assert np.array_equal(likelihood.get_sinusoids(back), _unshifted(back))
