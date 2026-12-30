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

"""Module for validating models and objects."""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from inspect import Parameter, signature
from typing import TYPE_CHECKING, cast
from warnings import warn

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from aimz._exceptions import (
    _SKIP_FILE_PREFIXES,
    KernelValidationError,
    NotFittedError,
    OutputWarning,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Container, Iterable
    from pathlib import Path

    import xarray as xr

    from aimz import ImpactModel
    from aimz.model.kernel_spec import KernelSpec
    from aimz.utils.data import ArrayLoader


def _is_arraylike(x: object) -> bool:
    """Returns whether the input is array-like."""
    if isinstance(x, (str, bytes, bytearray, Mapping)):
        return False

    return hasattr(x, "__len__") or hasattr(x, "shape") or hasattr(x, "__array__")


def _check_is_fitted(model: ImpactModel) -> None:
    """Check if the model is fitted.

    Raises:
        NotFittedError: If the model has not been fitted.
    """
    if not model.is_fitted():
        msg = (
            f"This {type(model).__name__} instance is not fitted yet. Call `.fit()`, "
            "`.fit_on_batch()`, or `.set_posterior_sample()` before using the model."
        )
        raise NotFittedError(msg)


def _validate_group(dt_baseline: xr.DataTree, dt_intervention: xr.DataTree) -> str:
    """Return the predictive group both scenarios share, checking they are comparable.

    The group is the first of ``predictions``, ``posterior_predictive``, and
    ``prior_predictive`` in ``dt_baseline``.

    Raises:
        ValueError: If the group is missing from either tree, or the trees share no
            site in it.

    Warns:
        OutputWarning: If the scenarios differ in the group's dimension sizes or
            coordinate labels, or hold different posterior samples.
    """
    group = next(
        (
            name
            for name in ("predictions", "posterior_predictive", "prior_predictive")
            if name in dt_baseline.children
        ),
        "posterior_predictive",
    )

    if group not in dt_baseline.children:
        msg = (
            f"Group {group!r} not found in `dt_baseline`. Available "
            f"groups: {', '.join(map(repr, dt_baseline.children))}"
        )
        raise ValueError(msg)

    if group not in dt_intervention.children:
        msg = (
            f"Group {group!r} not found in `dt_intervention`. Available "
            f"groups: {', '.join(map(repr, dt_intervention.children))}"
        )
        raise ValueError(msg)

    sites_baseline = dt_baseline[group].data_vars.keys()
    sites_intervention = dt_intervention[group].data_vars.keys()
    if not sites_baseline & sites_intervention:
        msg = (
            f"Baseline and intervention share no site in group {group!r}: the "
            f"baseline has {sorted(map(str, sites_baseline))} and the intervention "
            f"has {sorted(map(str, sites_intervention))}. Check the `return_sites` "
            "of both scenarios."
        )
        raise ValueError(msg)

    if dict(dt_baseline[group].sizes) != dict(dt_intervention[group].sizes):
        msg = (
            f"Baseline and intervention have different dimension sizes in group "
            f"{group!r}: {dict(dt_baseline[group].sizes)} vs "
            f"{dict(dt_intervention[group].sizes)}."
        )
        warn(msg, category=OutputWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)
    elif unmatched := [
        dim
        for dim, index in dt_baseline[group].indexes.items()
        if dim in dt_intervention[group].indexes
        and not index.difference(dt_intervention[group].indexes[dim]).empty
    ]:
        msg = (
            f"Baseline and intervention have different coordinate labels along "
            f"{', '.join(map(repr, unmatched))} in group {group!r}; the effect "
            "covers only the labels present in both."
        )
        warn(msg, category=OutputWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)

    # Draws under the prior do not come from the posterior samples
    if (
        group != "prior_predictive"
        and "posterior" in dt_baseline.children
        and "posterior" in dt_intervention.children
        and not dt_baseline.children["posterior"].equals(
            dt_intervention.children["posterior"],
        )
    ):
        msg = "Baseline and intervention have different posterior samples."
        warn(msg, category=OutputWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)

    return group


def _validate_intervention(
    intervention: dict | None,
    kernel_spec: KernelSpec | None,
    *,
    argument: str = "intervention",
) -> None:
    """Check that the intervened sites are sample sites, if the kernel is traced.

    ``argument`` names the mapping in the error, such as ``"condition"``.

    Raises:
        ValueError: If ``intervention`` names a site that is not a sample site.
    """
    if intervention is None or kernel_spec is None or not kernel_spec.traced:
        return
    unknown = [site for site in intervention if site not in kernel_spec.sample_sites]
    if unknown:
        msg = (
            f"{argument.capitalize()} site(s) not among the kernel's sample sites: "
            f"{', '.join(map(repr, unknown))}. Sample sites: "
            f"{', '.join(map(repr, kernel_spec.sample_sites))}."
        )
        raise ValueError(msg)


def _validate_condition(
    condition: dict | None,
    *,
    kernel_spec: KernelSpec | None,
    fixed: AbstractSet[str],
) -> None:
    """Validate ``condition`` against the kernel's sample sites and the fixed sites.

    Raises:
        TypeError: If ``condition`` is not a mapping, as when it is meant for a kernel
            argument of that name.
        ValueError: If ``condition`` names a site that is not a sample site of a traced
            kernel.

    Warns:
        OutputWarning: If a conditioned site is fixed, such as one taken from the
            posterior, since it keeps those values.
    """
    if condition is not None and not isinstance(condition, Mapping):
        msg = (
            "`condition` maps sample site names to their values, got "
            f"{type(condition).__name__!r}. A kernel argument named `condition` "
            "cannot be passed by keyword to a method that takes that name itself; "
            "rename it."
        )
        raise TypeError(msg)
    _validate_intervention(condition, kernel_spec, argument="condition")
    if held := sorted((condition or {}).keys() & fixed):
        msg = (
            f"Conditioned site(s) {', '.join(map(repr, held))} keep their posterior "
            "draws, since the posterior holds them; intervene on them instead to set "
            "their values."
        )
        warn(msg, category=OutputWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)


def _warn_unreachable_intervention(
    intervention: dict | None,
    *,
    output: str,
    parents: Mapping[str, AbstractSet[str]],
    upstream: Mapping[str, AbstractSet[str]],
    fixed: AbstractSet[str],
) -> None:
    """Warn for the intervened sites whose values cannot reach the output.

    An intervened site is blocked if a walk up from the output through every site
    meets it, but a walk that stops at fixed and intervened sites does not. Intervened
    sites that are no site's latent parent, such as observed ones, also count as
    parents of the sites computed from them when ``upstream`` has the output.

    Warns:
        OutputWarning: If an intervened site reaches the output only through fixed or
            intervened sites.
    """
    if not intervention or not parents:
        return
    observed = (
        intervention.keys() - set().union(*parents.values())
        if output in upstream
        else set()
    )
    reached = []
    for stop in (frozenset(), fixed | intervention.keys()):
        seen = {output}
        frontier = [output]
        edges = set()
        while frontier:
            site = frontier.pop()
            for parent in parents.get(site, set()) | (
                upstream.get(site, set()) & observed
            ):
                edges.add(parent)
                if parent not in seen and parent not in stop:
                    seen.add(parent)
                    frontier.append(parent)
        reached.append(edges)
    if blocked := sorted(intervention.keys() & (reached[0] - reached[1])):
        msg = (
            f"Intervention site(s) {', '.join(map(repr, blocked))} reach the output "
            f"site {output!r} only through sites whose values are taken from the "
            "posterior, conditioned on, or intervened on, so the draws do not respond "
            "to them."
        )
        warn(msg, category=OutputWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)


def _coerce_return_sites(
    return_sites: str | Iterable[str] | None,
    intervention: Mapping[str, object] | None = None,
    spec: KernelSpec | None = None,
) -> tuple[str, ...]:
    """Return the requested site names as a tuple, or the default return sites.

    The defaults come from ``spec``: the call's spec, or else the model's.

    Warns:
        OutputWarning: If a returned site is intervened on, since it comes back with
            its own draws, not the set value.
    """
    requested = (
        cast("KernelSpec", spec).return_sites
        if return_sites is None
        else (return_sites,)
        if isinstance(return_sites, str)
        else tuple(str(s) for s in return_sites)
    )
    if intervened := [site for site in requested if site in (intervention or {})]:
        msg = (
            f"Return site(s) {', '.join(map(repr, intervened))} are intervened on, "
            "so they come back with their own draws, not the set values. Read the "
            "effect of the intervention from the sites downstream of them."
        )
        warn(msg, category=OutputWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)

    return requested


def _warn_missing_return_sites(
    return_sites: Iterable[str],
    returned: Container[str],
) -> None:
    """Warn for the requested return sites that the output lacks.

    Warns:
        OutputWarning: If a requested return site is missing from the output.
    """
    if missing := [site for site in return_sites if site not in returned]:
        msg = (
            f"Return site(s) {', '.join(map(repr, missing))} are missing from the "
            "output, since the call does not record them for its arguments."
        )
        warn(msg, category=OutputWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)


def _validate_shard_axis(
    shard_axis: str,
    X: ArrayLike | ArrayLoader | Iterable[Mapping[str, Array | np.ndarray]],
) -> None:
    """Validate ``shard_axis`` for the input ``X``.

    Raises:
        ValueError: If ``shard_axis`` is not ``"obs"`` or ``"draw"``.
        TypeError: If ``shard_axis="draw"`` is used with a data loader ``X``.
    """
    if shard_axis not in ("obs", "draw"):
        msg = f"`shard_axis` must be either 'obs' or 'draw', got {shard_axis!r}."
        raise ValueError(msg)
    if shard_axis == "draw" and not isinstance(X, ArrayLike):
        msg = (
            "`shard_axis='draw'` replicates the whole input across devices, "
            "so `X` must be an array, not a data loader."
        )
        raise TypeError(msg)


def _validate_store(store: str, output_dir: str | Path | None) -> None:
    """Validate ``store`` and ``output_dir``.

    Raises:
        ValueError: If ``store`` is not ``"persistent"`` or ``"memory"``, or
            ``output_dir`` is passed with ``store="memory"``.
    """
    if store not in ("persistent", "memory"):
        msg = f"`store` must be either 'persistent' or 'memory', got {store!r}."
        raise ValueError(msg)
    if store == "memory" and output_dir is not None:
        msg = "`output_dir` must be `None` when `store='memory'`."
        raise ValueError(msg)


def _validate_batch_size(
    batch_size: int | None,
    X: ArrayLike | ArrayLoader | Iterable[Mapping[str, Array | np.ndarray]],
) -> None:
    """Validate an explicit ``batch_size`` for an array input.

    Raises:
        ValueError: If ``batch_size`` is not a positive integer.
    """
    if not isinstance(X, ArrayLike) or batch_size is None:
        return
    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size <= 0
    ):
        msg = f"`batch_size` should be a positive integer, but got {batch_size!r}."
        raise ValueError(msg)


def _validate_aligned_inputs(
    X: ArrayLike | ArrayLoader | Iterable[Mapping[str, Array | np.ndarray]],
    y: ArrayLike | None,
) -> None:
    """Validate the dimensions and leading-axis sizes of an array ``X`` and ``y``.

    A data loader is skipped. Kernel keyword arguments are not checked, since an array
    whose leading axis differs is a constant of the call.

    Raises:
        ValueError: If ``X`` or ``y`` is 0-D, ``X`` is empty, or ``y`` does not share
            ``X``'s leading-axis size.
    """
    if not isinstance(X, ArrayLike):
        return
    inputs: dict[str, ArrayLike] = {"X": X}
    if y is not None:
        inputs["y"] = y

    sizes: dict[str, int] = {}
    for name, arr in inputs.items():
        if np.ndim(arr) == 0:
            msg = f"`{name}` must have at least 1 dimension."
            raise ValueError(msg)
        sizes[name] = np.shape(arr)[0]
    if sizes["X"] == 0:
        msg = "`X` must not be empty."
        raise ValueError(msg)
    if len(set(sizes.values())) > 1:
        detail = ", ".join(f"{name}={size}" for name, size in sizes.items())
        msg = f"All inputs must have the same leading-axis size; got {detail}."
        raise ValueError(msg)


def _validate_kernel_signature(
    kernel: Callable,
    param_input: str,
    param_output: str,
) -> None:
    """Raise for a kernel signature that aimz cannot call.

    Raises:
        KernelValidationError: If the kernel takes variable arguments or
            positional-only parameters, lacks the input or output parameter, gives the
            input a default, or gives the output a default other than ``None``.
    """
    params = signature(kernel).parameters
    if any(
        p.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
        for p in params.values()
    ):
        msg = "Kernel must not accept variable arguments (*args or **kwargs)."
        raise KernelValidationError(msg)
    if any(p.kind == Parameter.POSITIONAL_ONLY for p in params.values()):
        msg = (
            "Kernel must not have positional-only parameters, since aimz passes every "
            "argument by name."
        )
        raise KernelValidationError(msg)

    param_main = [arg for arg in (param_input, param_output) if arg not in params]
    if param_main:
        sub = ", ".join(map(repr, param_main))
        msg = (
            f"Kernel must accept {sub} as argument(s). Modify the kernel signature or "
            "set `param_input` and `param_output` accordingly."
        )
        raise KernelValidationError(msg)

    if params[param_input].default is not Parameter.empty:
        sub = param_input
        msg = f"{sub!r} must not have a default value."
        raise KernelValidationError(msg)
    if params[param_output].default is not None:
        sub = param_output
        msg = f"{sub!r} must have a default value of `None`."
        raise KernelValidationError(msg)


def _validate_kernel_body(
    *,
    param_output: str,
    model_trace: Mapping[str, dict],
    with_output: bool,
) -> None:
    """Validate the site names and the output site of a kernel trace.

    Raises:
        KernelValidationError: If a site name holds ``/``, a sample or deterministic
            site is named ``chain`` or ``draw``, or the output site is missing or is
            not a sample or deterministic site (with ``with_output``, an observed
            sample site).

    Warns:
        OutputWarning: If a plate is named ``chain`` or ``draw``, so the sites in it
            keep the default dimension names.
    """
    invalid_site = [site for site in model_trace if "/" in site]
    if invalid_site:
        msg = (
            f"Invalid site names containing '/': {invalid_site!r}. "
            "xarray.DataTree does not allow '/' in variable names. Pass `divider='.'` "
            "to `handlers.scope` or `scope_divider='.'` to `random_nnx_module`, or "
            "wrap the kernel in a handler that renames the sites."
        )
        raise KernelValidationError(msg)
    for name in ("chain", "draw"):
        kind = model_trace.get(name, {}).get("type")
        if kind in ("sample", "deterministic"):
            msg = (
                f"The site name {name!r} is reserved for a dimension of the output "
                "trees. Rename the site."
            )
            raise KernelValidationError(msg)
        if kind == "plate":
            msg = (
                f"The plate name {name!r} is reserved for a dimension of the output "
                "trees, so the sites in the plate keep the default dimension names."
            )
            warn(msg, category=OutputWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)

    if param_output not in model_trace:
        msg = (
            f"Kernel must include a sample or deterministic site named "
            f"{param_output!r}. Name the output site after the output argument, or "
            "rename the argument and pass its name as `param_output`."
        )
        raise KernelValidationError(msg)
    site = model_trace[param_output]
    if with_output:
        if site["type"] != "sample":
            msg = (
                f"Expected {param_output!r} to have type 'sample', got "
                f"{site['type']!r}."
            ) + (
                " `obs_mask` on the output site is not supported; mask its "
                "distribution instead, as in "
                f"`sample({param_output!r}, d.mask(mask), obs={param_output})`."
                if f"{param_output}_observed" in model_trace
                else ""
            )
            raise KernelValidationError(msg)
        if not site.get("is_observed", False):
            msg = (
                f"{param_output!r} must be observed (i.e., defined with `obs=` in the "
                "kernel)."
            )
            raise KernelValidationError(msg)
    elif site["type"] not in ("sample", "deterministic"):
        msg = (
            f"Expected {param_output!r} to have type 'sample' or 'deterministic', "
            f"got {site['type']!r}."
        )
        raise KernelValidationError(msg)


def _validate_X_y_to_jax(
    X: ArrayLike,
    y: ArrayLike | None = None,
) -> tuple[Array, Array] | Array:
    """Convert ``X`` and ``y`` to JAX arrays, checking dimensions and alignment.

    A committed JAX array stays on its device.

    Returns:
        ``X`` alone when ``y`` is ``None``, else ``(X, y)``.

    Raises:
        ValueError: If ``X`` or ``y`` is 0-D, or ``y`` does not share ``X``'s
            leading-axis size.
    """
    device_x = X.device if isinstance(X, Array) and X.committed else None
    X = jnp.asarray(X, device=device_x)
    if X.ndim == 0:
        msg = "`X` must have at least 1 dimension."
        raise ValueError(msg)

    if y is None:
        return X

    device_y = y.device if isinstance(y, Array) and y.committed else None
    y = jnp.asarray(y, device=device_y)
    if y.ndim == 0:
        msg = "`y` must have at least 1 dimension."
        raise ValueError(msg)
    if len(X) != len(y):
        msg = "`X` and `y` must have the same leading-axis size."
        raise ValueError(msg)

    return X, y
