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

"""Execution planning: the sharding strategy and the batch size of a streamed call."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Literal, cast
from warnings import warn

import jax.numpy as jnp
import numpy as np
from jax import ShapeDtypeStruct, eval_shape
from jax.typing import ArrayLike
from numpyro.handlers import do, seed, substitute, trace
from numpyro.infer import init_to_sample

from aimz._exceptions import _SKIP_FILE_PREFIXES, OutputWarning, PerformanceWarning
from aimz.utils._kwargs import (
    _combine,
    _group_kwargs,
    _partition,
    _split_intervention,
    _split_intervention_fields,
    _to_jax,
)
from aimz.utils._log_likelihood import _TRACE_LOCK
from aimz.utils.data import ArrayLoader
from aimz.utils.data._input_setup import MAX_BYTES, _resolve_batch_size

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sized
    from collections.abc import Set as AbstractSet

    from jax import Array

    from aimz.model.kernel_spec import KernelSpec

logger = logging.getLogger(__name__)


def _output_nbytes(
    site_sizes: Mapping[str, tuple[int, int]],
    return_sites: tuple[str, ...],
) -> tuple[int, int]:
    """Return one draw's output bytes per observation, and for sites without rows.

    Values count at the default float width, since the trace holds the observed data,
    whose type the output need not share. An unrecorded site counts as one value per
    observation.
    """
    itemsize = jnp.result_type(float).itemsize
    sizes = [site_sizes.get(site, (1, 0)) for site in return_sites]

    return itemsize * sum(n for n, _ in sizes), itemsize * sum(n for _, n in sizes)


def _plan_execution(
    X: ArrayLike | ArrayLoader | Iterable[Mapping[str, Array | np.ndarray]],
    *,
    shard_axis: Literal["obs", "draw"],
    batch_size: int | None,
    num_samples: int,
    nbytes: tuple[int, int],
    posterior: dict[str, Array] | None,
    return_sites: tuple[str, ...] = (),
    kwargs: Mapping[str, object] | None = None,
    intervention: dict | None = None,
    condition: dict | None = None,
    kernel: Callable,
    rng_key: Array,
    param_input: str,
    param_output: str,
    kernel_spec: KernelSpec | None,
    coupled_sites: AbstractSet[str],
    observed_sites: AbstractSet[str],
    num_devices: int,
    plan_cache: dict[tuple, tuple[frozenset[str], bool, dict[str, tuple[int, ...]]]],
    drawn_sites: AbstractSet[str] = frozenset(),
) -> tuple[Literal["obs", "draw"], int | None]:
    """Choose the sharding strategy and the batch size of a streamed call.

    When a kernel computes across observations, or a posterior site is sized by the
    row count, an array input's rows must stay whole: the call stays under ``"obs"``
    only as one batch on one device, and otherwise moves to ``"draw"`` with a warning.
    So does a call that draws a site all rows share, unless it runs as one batch on one
    device anyway. A ``condition`` value with one entry per observation is passed whole,
    so it moves the call to ``"draw"`` even then, warning only where ``"obs"`` would
    split the rows. Deterministic posterior sites are exempt, since the kernel
    recomputes them; observed and unrecorded ones are not, since a call may take their
    draws.

    Args:
        X: Input array, or a data loader, which batches itself.
        shard_axis: The requested sharding strategy.
        batch_size: The requested batch size, or ``None`` to choose it.
        num_samples: Number of draws the call produces.
        nbytes: Output bytes per draw, as :func:`_output_nbytes` returns them.
        posterior: The posterior samples the call conditions on, if any.
        return_sites: The sites the call returns, none for ``log_likelihood``; one
            without an observation axis moves the call to ``"draw"``.
        kwargs: The call's other kernel arguments.
        intervention: The call's intervention.
        condition: The call's condition.
        kernel: The model's kernel.
        rng_key: The model's key, which seeds the abstract traces.
        param_input: Name of the kernel's input parameter.
        param_output: Name of the kernel's output parameter.
        kernel_spec: The model's kernel spec.
        coupled_sites: The sites at which the kernel computes across observations.
        observed_sites: The sample sites that a trace observed.
        num_devices: Number of devices the call runs on.
        plan_cache: Outcomes of earlier calls' abstract traces, keyed by shapes and
            constants; updated in place.
        drawn_sites: The sample sites, the output aside, that an array input's call
            may draw because neither the posterior nor the call sets them.

    Returns:
        The sharding strategy and the batch size, ``None`` for a data loader.
    """
    if not isinstance(X, ArrayLike):
        # Loader batches split the rows (unless one `ArrayLoader` batch on one
        # device), and no rerun can keep them whole
        if coupled_sites and not (
            num_devices == 1
            and isinstance(X, ArrayLoader)
            and X.batch_size >= len(X.dataset)
        ):
            msg = (
                "The kernel computes across observations at site(s) "
                f"{', '.join(map(repr, sorted(coupled_sites)))}, which the "
                "batches of a data loader split. Pass the input as an array, which "
                "then runs under `shard_axis='draw'`."
            )
            warn(
                msg,
                category=OutputWarning,
                skip_file_prefixes=_SKIP_FILE_PREFIXES,
            )
        if (
            isinstance(X, ArrayLoader)
            and X.batch_size < len(X.dataset)
            and X.batch_size % num_devices
        ):
            msg = (
                f"The data loader's `batch_size` ({X.batch_size}) is not divisible by "
                f"the number of devices ({num_devices}). Use a multiple of "
                f"{num_devices} for optimal performance."
            )
            warn(
                msg,
                category=PerformanceWarning,
                skip_file_prefixes=_SKIP_FILE_PREFIXES,
            )
        return shard_axis, None

    n_obs = len(cast("Sized", X))
    row_nbytes, rest_nbytes = nbytes
    min_aligned_ndim = 2
    spec = cast("KernelSpec", kernel_spec)
    deterministic = set(spec.return_sites) - set(spec.sample_sites)
    conditioned = sorted(
        site for site, v in (condition or {}).items() if np.shape(v)[:1] == (n_obs,)
    )
    local = sorted(
        site
        for site, v in (posterior or {}).items()
        if site not in deterministic
        and v.ndim >= min_aligned_ndim
        and v.shape[1] == n_obs
    )
    # Whether `obs` would split the rows over devices or batches
    splits = num_devices > 1 or (
        batch_size < n_obs
        if batch_size is not None
        else n_obs * (num_samples * row_nbytes) >= MAX_BYTES
    )
    if shard_axis == "obs" and (coupled_sites or conditioned or local):
        if splits:
            reason = (
                "The kernel computes across observations at site(s) "
                f"{', '.join(map(repr, sorted(coupled_sites)))}, which "
                "`shard_axis='obs'` would split"
                if coupled_sites
                else "The `condition` values of site(s) "
                f"{', '.join(map(repr, conditioned))} have one entry per "
                "observation and are passed whole, so `shard_axis='obs'` cannot "
                "split them"
                if conditioned
                else "The posterior site(s) "
                f"{', '.join(map(repr, local))} are as long as the number of "
                "observations in each draw, so `shard_axis='obs'` cannot split them"
            )
            msg = (
                f"{reason}; rerunning with `shard_axis='draw'`. Pass "
                "`shard_axis='draw'` to silence this warning."
            )
            warn(
                msg,
                category=PerformanceWarning,
                skip_file_prefixes=_SKIP_FILE_PREFIXES,
            )
            shard_axis, batch_size = "draw", None
        elif conditioned:
            # One batch keeps the rows whole, but `obs` can reject a site set from a
            # whole `condition` value as lacking rows; `draw` checks only the output
            shard_axis, batch_size = "draw", None
        elif batch_size is None:
            batch_size = n_obs
    # Posterior sites `obs` replicates, deterministic and scalar ones aside; their
    # sizes matter only if the rows may be split or the batch size is open
    latent = sorted(
        k
        for k, v in (posterior or {}).items()
        if k not in deterministic and v.ndim > 1 and (splits or batch_size is None)
    )
    if (return_sites or latent) and (
        shard_axis == "obs" or param_output in return_sites
    ):
        # Return sites without rows cannot be split, and posterior sites sized by the
        # rows but not one per row (a random walk's increments) fit no device's rows.
        # Traces at n_obs and n_obs - 1 rows tell which sites follow the rows: earlier
        # traces may have had other arguments, and a global site may match the row
        # count. `draw` keeps rows and arguments whole, so only the output is checked.
        n_split = n_obs if shard_axis == "obs" else None
        kwargs_rows, kwargs_const = _group_kwargs(kwargs or {}, n_obs=n_split)
        constants, fields = _split_intervention(intervention, n_split)
        leaves, static = _partition(kwargs_const)

        def values(rows: dict[str, object], leaves: list) -> dict[str, object]:
            model_kwargs, intervention_rows = _split_intervention_fields(rows)
            model = (
                do(
                    kernel,
                    data=cast("dict", {**_to_jax(constants), **intervention_rows}),
                )
                if intervention
                else kernel
            )
            with _TRACE_LOCK:
                model_trace = trace(
                    substitute(
                        seed(model, rng_seed=rng_key),
                        # A site that already holds a value, as under `substitute`,
                        # keeps it.
                        substitute_fn=lambda msg: (
                            None if msg["value"] is not None else init_to_sample(msg)
                        ),
                    ),
                ).get_trace(**model_kwargs, **_combine(leaves, static))

            return {
                k: v["value"]
                for k, v in model_trace.items()
                if k in return_sites
                or k in latent
                # The seed gives keys only to the sites it draws
                or (
                    k in drawn_sites
                    and v["type"] == "sample"
                    and v["kwargs"]["rng_key"] is not None
                )
            }

        rows = {
            k: ShapeDtypeStruct(
                np.shape(v),
                jnp.result_type(v if hasattr(v, "dtype") else np.asarray(v)),
            )
            for k, v in {param_input: X, **kwargs_rows, **fields}.items()
        }

        def shapes_at(size: int) -> dict[str, ShapeDtypeStruct]:
            return eval_shape(
                values,
                {
                    k: ShapeDtypeStruct((size, *v.shape[1:]), v.dtype)
                    for k, v in rows.items()
                },
                leaves,
            )

        obs_batch_size = _resolve_batch_size(
            batch_size,
            axis_size=n_obs,
            other_size=num_samples,
            num_devices=num_devices,
            item_nbytes=num_samples * row_nbytes,
        )
        # Whether each device's batch has size n_obs - 1, which would otherwise mask
        # a posterior site of length n_obs - 1 (such as random-walk increments).
        fewer_rows = not return_sites and -(-obs_batch_size // num_devices) == (
            n_obs - 1
        )
        # The traces depend only on the call's shapes and constants (and, without
        # return sites, on the rows per device), so repeated calls reuse their outcome.
        key = (
            shard_axis,
            return_sites,
            tuple((k, v.shape, v.dtype) for k, v in rows.items()),
            tuple((np.shape(leaf), jnp.result_type(leaf)) for leaf in leaves),
            static,
            tuple(
                (
                    k,
                    np.shape(v),
                    jnp.result_type(v if hasattr(v, "dtype") else np.asarray(v)),
                )
                for k, v in sorted(constants.items())
            ),
            tuple(sorted(intervention or {})),
            posterior is None,
            tuple((k, cast("dict", posterior)[k].shape[1:]) for k in latent),
            fewer_rows,
            frozenset(drawn_sites),
        )
        if key not in plan_cache:
            # Without return sites (`log_likelihood`), the full-row trace runs only
            # if a latent site's draws do not fit one row fewer, or under `fewer_rows`.
            try:
                shapes = shapes_at(n_obs) if return_sites else {}
            # A kernel that fails on all the rows but runs on its batches (a
            # subsampling plate smaller than the input) plans untraced. An array or a
            # collection of several values passed whole keeps the error: one as long
            # as a device's rows would pass, each device taking it for its own rows.
            except Exception:
                if any(np.ndim(v) for v in (*leaves, *constants.values())) or any(
                    len(template) > 1 for *_, template in static
                ):
                    raise
                shapes = {}
            per_row = {
                k
                for k, v in shapes.items()
                if k in return_sites and v.shape[:1] == (n_obs,)
            }
            follows, shared, failed = {}, set(), False
            try:
                if (shapes or not return_sites) and n_obs > 1 and shard_axis == "obs":
                    fewer = shapes_at(n_obs - 1)
                    if not return_sites and (
                        fewer_rows
                        or any(
                            fewer[k].shape != cast("dict", posterior)[k].shape[1:]
                            for k in latent
                            if k in fewer
                        )
                    ):
                        shapes = shapes_at(n_obs)
                    per_row &= {
                        k for k, v in fewer.items() if v.shape[:1] == (n_obs - 1,)
                    }
                    follows = {
                        k: shapes[k].shape
                        for k in latent
                        if k in shapes
                        and k in fewer
                        and fewer[k].shape != shapes[k].shape
                    }
                    shared = {
                        k
                        for k in shapes.keys() & fewer.keys() & drawn_sites
                        if fewer[k].shape == shapes[k].shape
                    }
                    # The prior probe draws global sites from one row, so the kernel
                    # must run on one
                    if posterior is None:
                        shapes_at(1)
                # One row has no row fewer; two rows tell a global site of length one
                # from a site with one value per row
                elif shapes and shard_axis == "obs":
                    per_row &= {
                        k for k, v in shapes_at(2).items() if v.shape[:1] == (2,)
                    }
            # A kernel that fails on fewer rows (a fixed plate size) cannot be split;
            # one row never is
            except Exception:
                failed = n_obs > 1
            plan_cache[key] = (
                (frozenset(shapes.keys() & set(return_sites)) - per_row) | shared,
                failed,
                follows,
            )
        unsplit, failed, follows = plan_cache[key]
        # Draws that do not fit the rows fail as on one batch, though device batches
        # of the fitted row count would take them
        for k, shape in sorted(follows.items()):
            draws = (posterior or {})[k].shape[1:]
            if (
                k not in (intervention or {})
                and k not in observed_sites
                and len(draws) == len(shape)
                and draws != shape
            ):
                err_msg = (
                    f"Each posterior draw of site {k!r} has shape {draws}, which "
                    f"does not fit the shape {shape} the site has for the "
                    "observations being evaluated: a site with one value per "
                    "observation fits only the fitted observations, and a site "
                    "sized by a count read from the data fits only the fitted "
                    "count."
                )
                raise ValueError(err_msg)
        # A posterior site follows the rows only if its draws fit them all
        rowed = sorted(
            k for k, shape in follows.items() if (posterior or {})[k].shape[1:] == shape
        )
        msg, category = None, PerformanceWarning
        if failed and return_sites:
            msg = (
                "The kernel does not run on fewer observations than the input, so "
                "`shard_axis='obs'` cannot split it; rerunning with "
                "`shard_axis='draw'`. Pass `shard_axis='draw'` to silence this "
                "warning."
            )
        whole = sorted(unsplit.intersection(return_sites))
        shared = sorted(unsplit.difference(return_sites))
        if param_output in whole:
            msg = (
                f"The output site {param_output!r} does not have one value "
                "per observation of the input"
            ) + (
                ", so `shard_axis='obs'` cannot split it; rerunning with "
                "`shard_axis='draw'`."
                if shard_axis == "obs"
                else "."
            )
            category = OutputWarning
        elif whole and msg is None and shard_axis == "obs":
            msg = (
                f"Return site(s) {', '.join(map(repr, whole))} have no "
                "observation axis, so `shard_axis='obs'` cannot split them; "
                "rerunning with `shard_axis='draw'`. Pass `shard_axis='draw'`, "
                "or leave the site(s) out of `return_sites`, to silence this "
                "warning."
            )
        elif rowed and msg is None and splits:
            msg = (
                f"The posterior site(s) {', '.join(map(repr, rowed))} have a size "
                "that follows the number of observations in each draw, so "
                "`shard_axis='obs'` cannot split them; rerunning with "
                "`shard_axis='draw'`. Pass `shard_axis='draw'` to silence this "
                "warning."
            )
        elif shared and msg is None and (num_devices > 1 or obs_batch_size < n_obs):
            msg = (
                "The posterior has no draws for site(s) "
                f"{', '.join(map(repr, shared))}, which have no observation axis, so "
                "`shard_axis='obs'` would draw them anew for every batch and device; "
                "rerunning with `shard_axis='draw'`. Pass `shard_axis='draw'`, or add "
                "draws of the site(s) to the posterior, to silence this warning."
            )
        elif rowed and msg is None and batch_size is None:
            # One batch on one device keeps the rows whole
            batch_size = n_obs
        if msg is not None:
            warn(msg, category=category, skip_file_prefixes=_SKIP_FILE_PREFIXES)
            if shard_axis == "obs":
                shard_axis, batch_size = "draw", None
    if shard_axis == "obs" and batch_size is not None and batch_size % num_devices:
        msg = (
            f"The `batch_size` ({batch_size}) is not divisible by the number of "
            f"devices ({num_devices}). Use a multiple of {num_devices} "
            "for optimal performance."
        )
        warn(msg, category=PerformanceWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)

    resolved = (
        _resolve_batch_size(
            batch_size,
            axis_size=n_obs,
            other_size=num_samples,
            num_devices=num_devices,
            item_nbytes=num_samples * row_nbytes,
        )
        if shard_axis == "obs"
        else _resolve_batch_size(
            batch_size,
            axis_size=num_samples,
            other_size=n_obs,
            num_devices=num_devices,
            item_nbytes=n_obs * row_nbytes + rest_nbytes,
        )
    )
    if batch_size is None:
        logger.debug("Resolved batch_size=%d automatically.", resolved)

    return shard_axis, resolved
