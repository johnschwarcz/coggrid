"""default_likelihood_offset and fixed_likelihood_scale: the sinusoids' bias, and their scale with n_contexts."""

from __future__ import annotations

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
    return float(likelihood.soft_roll(z * cfg.z_scale, likelihood.get_sinusoids(cfg)).mean())


class TestOffset:
    def test_the_default_is_no_bias(self):
        assert CogGridConfig().default_likelihood_offset == 0.0
        for cfg in (CogGridConfig(), CogGridConfig(fixed_z_scale=10), CogGridConfig(embedding_dim=8), SMALL):
            assert abs(_bias(cfg)) < 0.02, cfg

    def test_the_offset_sets_the_bias(self):
        assert _bias(CogGridConfig(default_likelihood_offset=0.4)) == pytest.approx(0.4, abs=0.02)
        zero, shifted = (likelihood.get_sinusoids(SMALL.replace(default_likelihood_offset=b)) for b in (0.0, 0.3))
        np.testing.assert_allclose(shifted - zero, 0.3, rtol=0, atol=1e-12)

    def test_the_unshifted_bias_reproduces_the_old_sinusoids_exactly(self):
        """The paper's sinusoids were not shifted: their own bias, about 0.579 at the defaults, as the offset gives them back bit for bit."""
        for cfg in (CogGridConfig(), SMALL.replace(likelihood_temp=1.5, likelihood_freq=2.0), CogGridConfig(fixed_z_scale=10)):
            bias = likelihood._sinusoid_bias(cfg)
            assert np.array_equal(likelihood.get_sinusoids(cfg.replace(default_likelihood_offset=bias)), _unshifted(cfg))
        assert likelihood._sinusoid_bias(CogGridConfig()) == pytest.approx(0.5786, abs=1e-4)
        assert likelihood.likelihood_offset_value(CogGridConfig()) == pytest.approx(-0.5786, abs=1e-4)

    @pytest.mark.parametrize("n_contexts", [2, 3, 4, 6])
    def test_no_drift_with_n_contexts(self, n_contexts):
        """Half the observations read 1 at any n_contexts without a bias; with the unshifted sinusoids' bias the share grows."""
        cfg = CogGridConfig(n_vars=200, n_contexts=n_contexts, seed=0)
        ones = World(cfg).sample_episodes(400, expose_likelihood=False, rng=1).observations.mean()
        assert abs(ones - 0.5) < 0.03
        if n_contexts >= 4:
            biased = World(cfg.replace(default_likelihood_offset=likelihood._sinusoid_bias(cfg)))
            assert biased.sample_episodes(400, expose_likelihood=False, rng=1).observations.mean() > 0.6

    @pytest.mark.parametrize("n_contexts", [1, 2, 3])
    def test_the_tables_still_match_the_episodes(self, n_contexts):
        """p_obs__vals is the joint table read at ctx_vals, to the last bit, with shifted and scaled sinusoids too."""
        cfg = SMALL.replace(n_contexts=n_contexts, default_likelihood_offset=0.4, fixed_likelihood_scale=2)
        batch = World(cfg).sample_episodes(30, rng=3)
        grid = (np.arange(30)[:, None], np.arange(cfg.n_observations)[None, :], *[batch.ctx_vals[:, c, None] for c in range(n_contexts)])
        assert np.array_equal(batch.joint_likelihood[grid], batch.p_obs__vals)
        assert np.array_equal(likelihood.joint_likelihood(cfg, batch.interactions), batch.joint_likelihood)


class TestFixedLikelihoodScale:
    def test_the_factor(self):
        def scale(n_contexts: int, fixed: int | None) -> float:
            return CogGridConfig(n_contexts=n_contexts, fixed_likelihood_scale=fixed).likelihood_scale

        assert [scale(c, None) for c in (1, 2, 5)] == [1.0, 1.0, 1.0]
        assert [scale(c, 2) for c in (1, 2, 3, 5)] == [1.0, 1.0, 3 ** -0.25, 10 ** -0.25]
        assert scale(5, 5) == 1.0 and scale(3, 5) == pytest.approx(10 ** 0.25 / 3 ** 0.25)

    @pytest.mark.parametrize("n_contexts", [1, 2])
    def test_no_change_at_its_own_number_of_contexts(self, n_contexts):
        cfg = SMALL.replace(n_contexts=n_contexts)
        a = World(cfg).sample_episodes(40, rng=2)
        b = World(cfg.replace(fixed_likelihood_scale=2)).sample_episodes(40, rng=2)
        for name in FIELDS:
            assert np.array_equal(getattr(a, name), getattr(b, name)), name

    def test_the_spread_stays_at_the_reference(self):
        def spread(n_contexts: int, fixed: int | None) -> float:
            cfg = CogGridConfig(n_vars=200, n_contexts=n_contexts, fixed_likelihood_scale=fixed, seed=0)
            p = World(cfg).sample_episodes(400, expose_likelihood=False, rng=1).p_obs__vals
            return float(np.std(np.log(p) - np.log1p(-p)))

        for reference in (2, 3):
            base = spread(reference, None)
            for n_contexts in (2, 3, 4, 6):
                assert spread(n_contexts, reference) == pytest.approx(base, rel=0.1), (reference, n_contexts)
        assert spread(6, None) > 1.5 * spread(2, None)


class TestConfig:
    @pytest.mark.parametrize("value", ["paper", "", float("nan"), float("inf"), True, None, 10**400, [0.0]])
    def test_bad_offsets_are_refused(self, value):
        with pytest.raises(ValueError, match="default_likelihood_offset must be a finite number"):
            CogGridConfig(default_likelihood_offset=value)

    @pytest.mark.parametrize("value", [0, -2, 1.5, "2", True])
    def test_bad_likelihood_scales_are_refused(self, value):
        with pytest.raises(ValueError, match="fixed_likelihood_scale must be None or a positive int"):
            CogGridConfig(fixed_likelihood_scale=value)

    def test_numpy_scalars(self):
        assert CogGridConfig(default_likelihood_offset=1).default_likelihood_offset == 1
        assert type(CogGridConfig(default_likelihood_offset=np.float64(0.25)).default_likelihood_offset) is float
        assert type(CogGridConfig(fixed_likelihood_scale=np.int64(2)).fixed_likelihood_scale) is int

    def test_save_and_load_keep_them(self, tmp_path):
        cfg = SMALL.replace(n_contexts=3, default_likelihood_offset=0.3, fixed_likelihood_scale=2, fixed_z_scale=5)
        batch = World(cfg).sample_episodes(5)
        assert EpisodeBatch.load(batch.save(tmp_path / "batch")).cfg == cfg

    def test_files_from_0_5_load_as_they_were_drawn(self, tmp_path):
        """coggrid 0.5 wrote z_ref_dim, and drew every batch with unshifted sinusoids."""
        cfg = SMALL.replace(fixed_z_scale=5)
        path = World(cfg).sample_episodes(5).save(tmp_path / "batch")
        with np.load(path) as data:
            arrays = dict(data)
        old = repr({
            "n_vars": 80, "n_contexts": 2, "n_realizations": 6, "n_observations": 4, "n_steps": 15, "embedding_dim": 10,
            "likelihood_temp": 2.0, "likelihood_freq": 1.0, "batch_size": 1000, "n_held_out_vars": 8,
            "allow_repeated_vars": False, "seed": 0, "z_ref_dim": 5,
        })
        np.savez_compressed(path, **{**arrays, "_config": np.array([old])})
        back = EpisodeBatch.load(path).cfg
        assert back.fixed_z_scale == 5
        assert np.array_equal(likelihood.get_sinusoids(back), _unshifted(back))
