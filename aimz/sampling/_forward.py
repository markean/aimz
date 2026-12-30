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

"""Forward sampling implementations."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
from jax import Array, lax, tree, vmap
from jax.core import Tracer
from numpyro.handlers import do, mask, seed, substitute, trace

from aimz.utils._log_likelihood import _TRACE_LOCK, _substitute_latent

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping


def _sample_forward(
    model: Callable,
    *,
    rng_keys: Array,
    return_sites: tuple[str, ...] | None,
    samples: dict[str, Array] | None,
    params: dict[str, Array] | None,
    intervention: dict | None,
    model_kwargs: Mapping[str, object] | None,
) -> dict[str, Array]:
    """Draw forward samples from a model, one trace per key in ``rng_keys``.

    Each draw conditions its latent sites on its row of ``samples``. Draws run under
    :external:func:`jax.lax.map` inside a trace and under :external:func:`jax.vmap`
    eagerly, since an eager ``lax.map`` caches a program per call.

    Args:
        model: A probabilistic model with NumPyro primitives.
        rng_keys: Per-draw keys with shape ``(num_samples,)``.
        return_sites: Names of the sites to return; by default every sample site not
            conditioned on and every deterministic site.
        samples: Samples to condition on, with the draws on the leading axis.
        params: Values of the model's ``param`` sites and mutable state, shared by all
            draws.
        intervention: Replacement values by sample site name.
        model_kwargs: Arguments passed to the model.

    Returns:
        The traced values of each return site, with the draws on the leading axis.

    Raises:
        ValueError: If ``intervention`` names a site that is not a sample site.
    """
    if params:
        model = substitute(model, data=params)
    if intervention:
        model = do(model, data=intervention)
    # A plate smaller than its subsample size, as over a device's share of the rows,
    # takes all its rows in order
    model = substitute(
        model,
        substitute_fn=lambda msg: (
            jnp.arange(msg["args"][0])
            if msg["type"] == "plate" and (msg["args"][1] or 0) > msg["args"][0]
            else None
        ),
    )
    lengths = [
        v.shape[0]
        for v in tree.leaves(model_kwargs)
        if isinstance(v, (Array, np.ndarray)) and v.ndim
    ]

    def _trace_one_sample(
        sample_input: tuple[Array, dict[str, Array]],
    ) -> dict[str, Array]:
        rng_key, sample = sample_input
        masked_model = mask(model, mask=False)
        substituted_model = substitute(
            masked_model,
            substitute_fn=partial(
                _substitute_latent,
                sample=sample,
                intervened=(intervention or {}).keys(),
            ),
        )
        # A plate subsampled to an array argument's length takes the leading indices,
        # as drawing them needs memory for the whole plate per draw; outside `seed`,
        # which still splits the plate's key, so the other sites keep theirs.
        pinned_model = substitute(
            seed(substituted_model, rng_seed=rng_key),
            substitute_fn=lambda msg: (
                jnp.arange(msg["args"][1])
                if msg["type"] == "plate"
                and msg["value"] is None
                and msg["args"][1] in lengths
                else None
            ),
        )
        with _TRACE_LOCK:
            model_trace = trace(pinned_model).get_trace(**(model_kwargs or {}))

        # A data loader on an untraced model reaches here with its names unchecked
        sample_sites = [k for k, v in model_trace.items() if v["type"] == "sample"]
        if unknown := [k for k in intervention or {} if k not in sample_sites]:
            msg = (
                "Intervention site(s) not among the kernel's sample sites: "
                f"{', '.join(map(repr, unknown))}. Sample sites: "
                f"{', '.join(map(repr, sample_sites))}."
            )
            raise ValueError(msg)

        if return_sites is None:
            sites = {
                k
                for k, site in model_trace.items()
                if (site["type"] == "sample" and k not in sample)
                or (site["type"] == "deterministic")
            }
        else:
            sites = set(return_sites)

        return {k: v["value"] for k, v in model_trace.items() if k in sites}

    if isinstance(rng_keys, Tracer):
        return lax.map(_trace_one_sample, xs=(rng_keys, samples or {}))

    return vmap(_trace_one_sample)((rng_keys, samples or {}))
