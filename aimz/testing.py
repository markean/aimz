# Copyright 2025 Eli Lilly and Company
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""A kernel, data, and model for examples and tests.

None of this is a modeling component: the kernel exists so that the examples in the
documentation run as written.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpyro.distributions as dist
from jax import random
from numpyro import deterministic, plate, sample
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from numpyro.optim import Adam

from aimz.model.impact_model import ImpactModel

if TYPE_CHECKING:
    import numpy.typing as npt
    from jax import Array

    from aimz.model.causal_card import CausalCard

__all__ = ["kernel", "make_data", "make_model"]


def kernel(
    X: Array,
    trt: Array,
    y: Array | None = None,
    n_obs: int | None = None,
) -> None:
    """Linear Gaussian kernel with a binary treatment ``trt``.

    The latent sites are ``b``, ``w``, ``tau`` (the treatment effect), and
    ``sigma``. The expected outcome is the deterministic site ``mu`` and the output is
    ``y``, both inside ``plate("obs", ...)``.

    Args:
        X: Features, of shape ``(n, n_features)``.
        trt: Treatment indicator, of shape ``(n,)``.
        y: Outcome, of shape ``(n,)``, or ``None`` to draw it.
        n_obs: The number of observations in the data, which scales a minibatch of
            :meth:`~aimz.ImpactModel.fit` to the whole data; by default ``X.shape[0]``.
    """
    b = sample("b", dist.Normal(0.0, 1.0))
    w = sample("w", dist.Normal(0.0, 1.0).expand([X.shape[1]]).to_event(1))
    tau = sample("tau", dist.Normal(0.0, 1.0))
    sigma = sample("sigma", dist.HalfNormal(1.0))
    with plate("obs", n_obs or X.shape[0], subsample_size=X.shape[0]):
        mu = deterministic("mu", b + X @ w + tau * trt)
        sample("y", dist.Normal(mu, sigma), obs=y)


def make_data(
    n_obs: int = 500,
    *,
    effect: float = 1.0,
    seed: int = 0,
) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Simulate data for :func:`kernel` with a known treatment effect.

    Args:
        n_obs: The number of observations.
        effect: The true effect of ``trt`` on the outcome.
        seed: Seed of the NumPy generator.

    Returns:
        The features ``X`` of shape ``(n_obs, 2)``, the outcome ``y``, and the
        treatment ``trt``, as NumPy arrays.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_obs, 2))
    trt = rng.binomial(1, 0.5, size=n_obs).astype(float)
    y = 0.5 + X @ np.array([1.0, -0.5]) + effect * trt + rng.normal(size=n_obs)

    return X, y, trt


def make_model(*, seed: int = 0, card: CausalCard | None = None) -> ImpactModel:
    """Return an unfitted :class:`~aimz.ImpactModel` of :func:`kernel`.

    Args:
        seed: Seed of the model's key.
        card: A :class:`~aimz.CausalCard` to attach, or ``None``.

    Returns:
        A model with SVI, an :external:class:`~numpyro.infer.autoguide.AutoNormal`
        guide, and Adam with a step size of 0.05.
    """
    svi = SVI(kernel, AutoNormal(kernel), Adam(0.05), Trace_ELBO())

    return ImpactModel(kernel, rng_key=random.key(seed), inference=svi, card=card)
