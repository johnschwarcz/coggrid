"""Every tunable of a CogGrid world, in one validated, immutable dataclass."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

__all__ = ["CogGridConfig", "MemoryWarning"]


class MemoryWarning(UserWarning):
    """Issued by :meth:`CogGridConfig.warn_if_large` before a joint likelihood table that is likely to hurt is built.
    A ``UserWarning``, so Python shows it by default; ``warnings.simplefilter("ignore", MemoryWarning)`` silences it."""


@dataclass(frozen=True, slots=True)
class CogGridConfig:
    """Immutable description of a CogGrid world, a stationary POMDP. On each episode:

    1. ``n_contexts`` latent variables are drawn from a pool of ``n_vars``;
    2. The likelihood comes from pairwise interactions between the active variables.
    3. each active variable takes one of ``n_realizations`` discrete values;
    4. those values jointly set the likelihood, the probability that each of ``n_observations`` binary channels reads 1;
    5. the agent sees ``n_steps`` i.i.d. samples of those channels and must infer the value of the single *goal* variable.

    Attributes
    ----------
    n_vars: Size of the latent variable pool.
    n_contexts: Active variables per episode. The joint likelihood table is ``n_realizations ** n_contexts`` wide, so this drives memory.
    n_realizations: Values each active variable can take.
    n_observations: Binary observation channels.
    n_steps: Observation samples per episode (the horizon).
    embedding_dim: Length of each key/query embedding; at least ``n_observations``, since embeddings are orthogonalized across channels.
    z_ref_dim: Optional. ``None`` (the default) leaves each interaction phase ``z = <key, query>`` as it is: for unit vectors, ``Var(z) = 1 / embedding_dim``.
        An int fixes ``Var(z) = 1 / z_ref_dim`` whatever ``embedding_dim`` is, by multiplying every ``z`` by :attr:`z_scale`, so that ``embedding_dim`` can vary with ``Var(z)`` held fixed.
    likelihood_temp: Amplitude of the sinusoids; larger pushes the likelihood towards 0/1.
    likelihood_freq: Number of periods in each sinusoid.
    default_likelihood_offset: The sinusoids' bias: one constant added to them, the same for every episode and variable
        (:func:`~coggrid.likelihood.likelihood_offset_value`). ``0`` (the default): no bias. The sinusoids are shifted so that, averaged over the
        realizations and over the interaction phases of random embeddings, they are 0, so a pair's logit term has mean 0 and the logit does not
        drift with ``n_contexts``. ``"paper"``: the construction of arXiv:2603.27134, unshifted. It carries a bias of about +0.58 at the defaults
        (+0.33 per pair term), so the logit drifts upward with the number of pairs and observations saturate towards 1 as ``n_contexts`` grows.
        A number ``b``: the no-bias sinusoids plus ``b`` (a pair's term then has mean ``b ** 2``).
    C_independent_likelihood_scaling: Off by default: the logit is a sum over the ``n_contexts * (n_contexts - 1) / 2`` pairs, so its spread grows
        like ``sqrt(pairs)`` and observations get more deterministic as ``n_contexts`` grows. On: the sinusoids are multiplied by ``pairs ** -0.25``
        (each pair's term by ``pairs ** -0.5``), so the logit's spread stays at 2 contexts'; the same as ``likelihood_temp * pairs ** -0.25``.
        No change at ``n_contexts <= 2``. Applied after the offset.
    batch_size: Episodes per :meth:`~coggrid.World.sample_episodes` call (and per refill of :class:`~coggrid.CogGridEnv`) when no number is given.
    n_held_out_vars: Size of the held-out pool, ``range(n_held_out_vars)``; the rest are training variables. ``None`` means ``n_vars // 10``.
    allow_repeated_vars: Whether one episode may activate the same variable twice.  Off by default: two slots holding one variable cannot be told apart.
    seed: Seed for the default RNG. ``None`` means non-reproducible.
    """

    n_vars: int = 500
    n_contexts: int = 2
    n_realizations: int = 10
    n_observations: int = 5
    n_steps: int = 30
    embedding_dim: int = 30
    likelihood_temp: float = 2.0
    likelihood_freq: float = 1.0
    batch_size: int = 1000
    n_held_out_vars: int | None = None
    allow_repeated_vars: bool = False
    seed: int | None = None
    z_ref_dim: int | None = None  # this and the fields below come last, so that positional arguments keep their meaning
    default_likelihood_offset: float | str = 0.0
    C_independent_likelihood_scaling: bool = False

    def __post_init__(self) -> None:
        # NumPy scalars (a sweep over np.linspace, say) become the Python numbers they hold: EpisodeBatch.save stores the config's repr,
        # which has to be a literal, and NumPy 2 writes a scalar as np.float64(1.5).
        # float() for a NumPy float, since .item() returns an np.longdouble as it is: no Python type holds one.
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, np.generic):
                object.__setattr__(self, field.name, float(value) if isinstance(value, np.floating) else value.item())
        for name in ("n_vars", "n_contexts", "n_realizations", "n_observations", "n_steps", "embedding_dim", "batch_size"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        if self.z_ref_dim is not None and (not isinstance(self.z_ref_dim, (int, np.integer)) or self.z_ref_dim < 1):
            raise ValueError(f"z_ref_dim must be None or a positive int, got {self.z_ref_dim!r}")
        if self.embedding_dim < self.n_observations:
            raise ValueError(f"embedding_dim ({self.embedding_dim}) must be >= n_observations ({self.n_observations}).")
        for name in ("likelihood_temp", "likelihood_freq"):
            value = getattr(self, name)
            # NaN or inf would give NaN probabilities and beliefs, with nothing louder than NumPy's RuntimeWarnings.
            try:
                finite = isinstance(value, (int, float)) and math.isfinite(value)
            except OverflowError:  # an int past the largest float
                finite = False
            if not finite:
                raise ValueError(f"{name} must be a finite number, got {value!r}")
        if self.likelihood_temp <= 0:
            raise ValueError(f"likelihood_temp must be > 0, got {self.likelihood_temp}")
        offset = self.default_likelihood_offset
        if isinstance(offset, str):
            valid = offset == "paper"
        else:
            try:
                valid = isinstance(offset, (int, float)) and not isinstance(offset, bool) and math.isfinite(offset)
            except OverflowError:  # an int past the largest float
                valid = False
        if not valid:
            raise ValueError(f"default_likelihood_offset must be a finite number or 'paper', got {offset!r}")
        if not isinstance(self.C_independent_likelihood_scaling, bool):
            raise ValueError(f"C_independent_likelihood_scaling must be a bool, got {self.C_independent_likelihood_scaling!r}")

        # Resolve the "auto" default once, so every reader downstream sees an int.
        held_out = self.n_vars // 10 if self.n_held_out_vars is None else self.n_held_out_vars
        object.__setattr__(self, "n_held_out_vars", held_out)
        if not 0 <= held_out <= self.n_vars:
            raise ValueError(f"n_held_out_vars ({held_out}) must be in [0, n_vars={self.n_vars}]")
        if held_out == 0:
            raise ValueError("n_held_out_vars resolved to 0.")
        if held_out == self.n_vars:
            raise ValueError("n_held_out_vars equals n_vars.")
        smaller_pool = min(held_out, self.n_vars - held_out)
        if not self.allow_repeated_vars and self.n_contexts > smaller_pool:
            pool = "held-out" if held_out <= self.n_vars - held_out else "training"
            raise ValueError(f"n_contexts ({self.n_contexts}) exceeds the {pool} pool ({smaller_pool} variables). Enlarge it, or set allow_repeated_vars=True.")

    @property
    def n_train_vars(self) -> int:
        """Number of latent variables reserved for training episodes."""
        return self.n_vars - self.n_held_out_vars

    @property
    def z_scale(self) -> float:
        """Factor every interaction phase ``z = <key, query>`` is multiplied by: ``sqrt(embedding_dim / z_ref_dim)``, or 1.0 when ``z_ref_dim`` is ``None``."""
        return 1.0 if self.z_ref_dim is None else math.sqrt(self.embedding_dim / self.z_ref_dim)

    @property
    def n_roll(self) -> int:
        """Length of each sinusoid, in slots around a circle: ``1 + 2 * n_realizations``."""
        return 1 + 2 * self.n_realizations

    @property
    def realization_shape(self) -> tuple[int, ...]:
        """Shape of the joint realization axes: ``(n_realizations,) * n_contexts``."""
        return (self.n_realizations,) * self.n_contexts

    def joint_likelihood_shape(self, batch_size: int | None = None) -> tuple[int, ...]:
        """Shape of the joint likelihood table for a batch."""
        n = self.batch_size if batch_size is None else batch_size
        return (n, self.n_observations, *self.realization_shape)

    def memory_report(self, batch_size: int | None = None) -> str:
        """Human-readable estimate of the dominant allocation."""
        n = self.batch_size if batch_size is None else batch_size
        table = int(np.prod(self.joint_likelihood_shape(n), dtype=np.int64)) * 8
        log_posterior = table * self.n_steps / self.n_observations

        def human(x: float) -> str:
            for unit in ("B", "KiB", "MiB", "GiB"):
                if x < 1024:
                    return f"{x:.1f} {unit}"
                x /= 1024
            return f"{x:.1f} TiB"

        return (
            f"{n} episodes x {self.n_observations} channels x {self.n_realizations}^{self.n_contexts} realizations\n"
            f"  joint likelihood    : {human(table)}\n"
            f"  joint log posterior : {human(log_posterior)}\n"
            f"  peak (approx)       : {human(table + log_posterior)}"
        )

    def warn_if_large(self, batch_size: int | None = None, limit_gib: float = 2.0) -> None:
        """Emit a :class:`MemoryWarning` when the joint table is likely to hurt."""
        shape = self.joint_likelihood_shape(batch_size)
        if int(np.prod(shape, dtype=np.int64)) * 8 > limit_gib * 1024**3:
            warnings.warn(f"joint likelihood is large:\n{self.memory_report(batch_size)}.", MemoryWarning, stacklevel=3)

    def rng(self, seed: int | np.random.Generator | None = None) -> np.random.Generator:
        """Build a ``Generator``, preferring an explicit ``seed`` over ``self.seed``."""
        if isinstance(seed, np.random.Generator):
            return seed
        return np.random.default_rng(self.seed if seed is None else seed)

    def replace(self, **changes: Any) -> CogGridConfig:
        """Return a copy with ``changes`` applied (validation re-runs).
        An automatic ``n_held_out_vars`` keeps the value it resolved to; pass ``n_held_out_vars=None`` to re-derive it."""
        return replace(self, **changes)
