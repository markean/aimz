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

"""Impact model."""

from __future__ import annotations

import copyreg
import logging
import pickle
from copy import copy
from datetime import UTC, datetime
from functools import partial
from inspect import signature, stack
from itertools import count
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory
from threading import RLock
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self, cast
from warnings import warn
from weakref import WeakSet

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import xarray as xr
from jax import (
    Array,
    ShapeDtypeStruct,
    default_backend,
    device_get,
    eval_shape,
    jit,
    lax,
    local_device_count,
    local_devices,
    make_jaxpr,
    make_mesh,
    random,
)
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from jax.typing import ArrayLike
from numpyro import validation_enabled
from numpyro.handlers import seed, substitute, trace
from numpyro.infer import MCMC, SVI, init_to_sample
from numpyro.infer.svi import SVIRunResult, SVIState
from tqdm.auto import tqdm

from aimz._exceptions import (
    _SKIP_FILE_PREFIXES,
    AimzWarning,
    FitWarning,
    KernelValidationError,
    NotFittedError,
    OutputWarning,
    PerformanceWarning,
)
from aimz.model._core import BaseModel
from aimz.model._planning import _output_nbytes, _plan_execution
from aimz.model._scenario import _build_scenario, _check_scenario
from aimz.model._streaming import (
    _OutputStreamer,
    _RuntimeContext,
    _WriteRequest,
)
from aimz.model._tracing import _trace_kernel
from aimz.model.kernel_spec import KernelSpec
from aimz.sampling._forward import _sample_forward
from aimz.utils._format import (
    _build_datatree,
    _dict_to_datatree,
    _draw_attrs,
)
from aimz.utils._kwargs import (
    _combine,
    _group_kwargs,
    _partition,
    _to_jax,
)
from aimz.utils._log_likelihood import _TRACE_LOCK
from aimz.utils._validation import (
    _check_is_fitted,
    _coerce_return_sites,
    _validate_aligned_inputs,
    _validate_batch_size,
    _validate_condition,
    _validate_group,
    _validate_intervention,
    _validate_shard_axis,
    _validate_store,
    _validate_X_y_to_jax,
    _warn_missing_return_sites,
    _warn_unreachable_intervention,
)
from aimz.utils.data import ArrayLoader
from aimz.utils.data._input_setup import _setup_inputs
from aimz.utils.data.array_loader import _slice_rows

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sized

    from dask.array import Array as DaskArray

    from aimz.model.causal_card import CausalCard

logger = logging.getLogger(__name__)
_TEMP_DIR_LOCK = RLock()
# Threads take turns at splitting a model's key, except in fit
_KEY_LOCK = RLock()


def _reduce_key(key: Array) -> str | tuple[Any, ...]:
    """Reduce a typed PRNG key for pickling.

    A key of a registered implementation pickles as its raw data and the
    implementation's name, since some samplers reject a pickled copy of the
    implementation in a new process.
    """
    impl = random.key_impl(key)
    if isinstance(impl, str):
        return partial(random.wrap_key_data, impl=impl), (random.key_data(key),)

    return key.__reduce_ex__(pickle.DEFAULT_PROTOCOL)


class ImpactModel(BaseModel):
    """Impact modeling interface: fit, sample, predict, and estimate effects.

    The kernel is a `NumPyro`_ model that the user writes.
    See :meth:`~aimz.ImpactModel.__init__` for the constructor's arguments.

    Examples:
        Fit with SVI and estimate the effect of the treatment ``trt`` on ``mu``;
        :func:`~aimz.testing.kernel` stands where your own kernel goes.

        >>> import jax
        >>> import numpy as np
        >>> from numpyro.infer import SVI, Trace_ELBO
        >>> from numpyro.infer.autoguide import AutoNormal
        >>> from numpyro.optim import Adam
        >>> from aimz import ImpactModel
        >>> from aimz.testing import kernel, make_data
        >>> X, y, trt = make_data()
        >>> svi = SVI(kernel, AutoNormal(kernel), Adam(0.05), Trace_ELBO())
        >>> im = ImpactModel(kernel, rng_key=jax.random.key(0), inference=svi)
        >>> im = im.fit_on_batch(X, y, trt=trt, num_steps=1000, progress=False)
        >>> options = {"return_sites": "mu", "store": "memory", "progress": False}
        >>> effect = im.estimate_effect(
        ...     args_baseline={"X": X, "trt": np.zeros_like(trt), **options},
        ...     args_intervention={"X": X, "trt": np.ones_like(trt), **options},
        ... )
        >>> effect.posterior_predictive["mu"].mean("obs").dims
        ('chain', 'draw')
    """

    _models: ClassVar[WeakSet[ImpactModel]] = WeakSet()

    def __init__(
        self,
        kernel: Callable,
        rng_key: Array,
        inference: SVI | MCMC | None = None,
        *,
        param_input: str = "X",
        param_output: str = "y",
        card: CausalCard | None = None,
    ) -> None:
        """Initialize an :class:`~aimz.ImpactModel` instance.

        Args:
            kernel: A probabilistic model with `NumPyro`_ primitives, called with
                every argument by name.
            rng_key: A typed key array from :external:func:`jax.random.key`.
            inference: An :external:class:`~numpyro.infer.svi.SVI` or
                :external:class:`~numpyro.infer.mcmc.MCMC` instance, or ``None`` for a
                model that runs no inference, as one whose posterior samples are set
                with :meth:`~aimz.ImpactModel.set_posterior_sample`.
            param_input: Name of the ``kernel`` parameter for the input data.
            param_output: Name of the ``kernel`` parameter for the output data.
            card: A :class:`~aimz.CausalCard` declaring the causal scope the modeler
                asserts for the model, or ``None``.

        Raises:
            KernelValidationError: If the kernel takes variable or positional-only
                arguments, lacks the input or output parameter, gives the input a
                default, or gives the output a default other than ``None``.
            TypeError: If ``inference`` is neither SVI, MCMC, nor ``None``.
            ValueError: If ``inference`` is SVI with static keyword arguments, which
                aimz does not pass outside training.

        Warns:
            AimzWarning: If ``rng_key`` is a legacy ``uint32`` key; it is converted to
                a typed key array.
        """
        super().__init__(kernel, param_input, param_output)
        self._kernel_spec: KernelSpec | None = None
        self._dims: dict[str, tuple[str, ...]] = {}
        self._site_sizes: dict[str, tuple[int, int]] = {}
        self._observed_sites: set[str] = set()
        self._fitted_sites: set[str] = set()
        self._coupled_sites: set[str] = set()
        self._site_parents: dict[str, set[str]] = {}
        self._site_upstream: dict[str, set[str]] = {}
        self._site_arguments: dict[str, set[str]] = {}
        self._site_dists: dict[str, str] = {}
        if isinstance(rng_key, Array) and rng_key.dtype == jnp.uint32:
            msg = "Legacy `uint32` PRNGKey detected; converting to a typed key array."
            warn(msg, category=AimzWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)
            rng_key = random.wrap_key_data(rng_key)
        self._rng_key = rng_key
        if inference is not None and not isinstance(inference, (SVI, MCMC)):
            msg = (
                f"Unsupported inference object: `{type(inference).__name__}`. "
                "Expected `SVI` or `MCMC` from `numpyro.infer`."
            )
            raise TypeError(msg)
        if isinstance(inference, SVI) and inference.static_kwargs:
            msg = (
                "`SVI` static keyword arguments "
                f"({', '.join(inference.static_kwargs)}) are not supported, since aimz "
                "draws from the guide and runs the kernel without them. Pass them as "
                "keyword arguments of the kernel instead."
            )
            raise ValueError(msg)
        self._inference = inference
        self._vi_result: SVIRunResult | None = None
        self._vi_state = None
        self._is_fitted = False
        self._posterior: dict[str, Array] | None = None
        self._num_samples = 0
        self._num_chains = 1
        self._init_runtime_attrs()
        self._card: CausalCard | None = None
        self.card = card

    def _init_runtime_attrs(self) -> None:
        """Initialize runtime attributes."""
        self._fn_vi_update: Callable | None = None
        self._fn_vi_run: Callable | None = None
        # Outcomes of a call's abstract traces, by its shapes and constants: the return
        # sites and shared drawn sites it cannot split, whether the kernel failed on
        # fewer rows, and the posterior sites whose size follows the rows. Also marks
        # the calls that failed the trace of `_call_spec`, or passed `log_likelihood`'s
        # check of keyword arrays as long as a device's rows.
        self._plan_cache: dict[
            tuple,
            tuple[frozenset[str], bool, dict[str, tuple[int, ...]]],
        ] = {}
        # The spec of each set of call arguments traced so far, by their static part
        self._specs: dict[tuple, KernelSpec] = {}
        # The site relations of each prediction trace, for the intervention check
        self._relations: dict[
            tuple,
            tuple[dict[str, set[str]], dict[str, set[str]]],
        ] = {}
        self._num_devices = local_device_count()
        if self._num_devices > 1:
            mesh = make_mesh(
                (self._num_devices,),
                axis_names=("obs",),
                axis_types=(AxisType.Explicit,),
                devices=local_devices(),
            )
            partitioned = NamedSharding(mesh, spec=PartitionSpec("obs"))
            replicated = NamedSharding(mesh, spec=PartitionSpec())
        else:
            mesh = partitioned = replicated = None
        self._streamer = _OutputStreamer(
            _RuntimeContext(
                self.param_input,
                param_output=self.param_output,
                mesh=mesh,
                num_devices=self._num_devices,
                replicated_sharding=replicated,
                partitioned_sharding=partitioned,
            ),
        )
        self._temp_dir: TemporaryDirectory | None = None
        ImpactModel._models.add(self)
        logger.info(
            "Backend: %s, Devices: %d",
            default_backend(),
            self._num_devices,
        )

    def __str__(self) -> str:
        """Return a summary of the :class:`~aimz.ImpactModel` instance."""
        inference = None if self.inference is None else type(self.inference).__name__
        out = [
            "<ImpactModel>\n",
            f"Kernel: {getattr(self.kernel, '__name__', type(self.kernel).__name__)}",
            f"Inference method: {inference}",
            f"Input parameter: '{self.param_input}'",
            f"Output parameter: '{self.param_output}'",
            f"Fitted: {self._is_fitted}",
        ]
        temp_dir = getattr(self, "temp_dir", None)
        if temp_dir:
            out.append(f"Temporary directory: {temp_dir}")

        return "\n".join(out)

    def __repr__(self) -> str:
        """Return a representation of the :class:`~aimz.ImpactModel` instance."""
        inference = None if self.inference is None else type(self.inference).__name__
        out = [
            "<ImpactModel",
            (
                f"kernel_name="
                f"{getattr(self.kernel, '__name__', type(self.kernel).__name__)};"
            ),
            f"rng_key_data={random.key_data(self._rng_key)};",
            f"inference_method={inference};",
            f"param_input={self.param_input!r};",
            f"param_output={self.param_output!r};",
            f"kernel_spec={self.kernel_spec!r};",
            f"fitted={self._is_fitted};",
            f"temp_dir={getattr(self, 'temp_dir', None)!r}>",
        ]

        return " ".join(out)

    def __del__(self) -> None:
        """Clean up the temporary directory when the instance is garbage-collected."""
        # Module globals may already be torn down at interpreter shutdown
        try:
            self.cleanup()
        except AttributeError:
            return

    def __getstate__(self) -> dict:
        """Return the state without the runtime attributes."""
        copyreg.pickle(type(random.key(0)), _reduce_key)
        return {
            k: v
            for k, v in self.__dict__.items()
            if not (
                k.startswith("_fn")
                or k
                in {
                    "_num_devices",
                    "_plan_cache",
                    "_relations",
                    "_specs",
                    "_temp_dir",
                    "_streamer",
                }
            )
        }

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore the state and reinitialize the runtime attributes."""
        self.__dict__.update(state)
        # Attributes that models pickled by earlier versions lack
        self.__dict__.setdefault("_is_fitted", False)
        self.__dict__.setdefault("_num_chains", 1)
        self.__dict__.setdefault("_dims", {})
        self.__dict__.setdefault("_site_sizes", {})
        self.__dict__.setdefault("_observed_sites", set())
        self.__dict__.setdefault("_card", None)
        # A model pickled by an earlier version traced only the arguments it was
        # first called or fitted with
        spec = self.__dict__.get("_kernel_spec")
        self.__dict__.setdefault(
            "_fitted_sites",
            set(spec.sample_sites) if spec is not None and spec.traced else set(),
        )
        self.__dict__.setdefault("_coupled_sites", set())
        self.__dict__.setdefault("_site_parents", {})
        self.__dict__.setdefault("_site_upstream", {})
        self.__dict__.setdefault("_site_arguments", {})
        self.__dict__.setdefault("_site_dists", {})
        self._init_runtime_attrs()
        inference = self._inference
        if (
            isinstance(inference, MCMC)
            and inference.chain_method == "parallel"
            and self._num_devices < inference.num_chains
        ):
            inference.chain_method = "sequential"
            msg = (
                "There are not enough devices to run parallel chains: expected "
                f"{inference.num_chains} but got {self._num_devices}. Chains will be "
                "drawn sequentially."
            )
            warn(
                msg, category=PerformanceWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES
            )

    @property
    def inference(self) -> SVI | MCMC | None:
        """The underlying `NumPyro`_ inference object, or ``None`` if not set."""
        return self._inference

    @property
    def kernel(self) -> Callable:
        """A probabilistic model with `NumPyro`_ primitives."""
        return self._kernel

    @property
    def kernel_spec(self) -> KernelSpec | None:
        """The cached :class:`~aimz.model.KernelSpec` or ``None`` if not yet built."""
        return self._kernel_spec

    @property
    def card(self) -> CausalCard | None:
        """The :class:`~aimz.CausalCard` declared for the model, or ``None``.

        :setter: Attaches a card (or clears it with ``None``). Once the kernel has been
            traced, checks that ``unit`` and each name ``treatments`` spans is a
            declared feature, ``X``, another kernel argument, or a sample site, raising
            a ``ValueError`` otherwise; a card set before the first trace is not
            checked.
        """
        return self._card

    @card.setter
    def card(self, card: CausalCard | None) -> None:
        """Attach a card, checking its names if the kernel has been traced.

        Raises:
            ValueError: If the kernel has been traced and the unit or a name a
                treatment spans is none of the names the property lists.
        """
        if card is not None and (spec := self._kernel_spec) is not None and spec.traced:
            known = {
                "X",
                *card.features,
                *(signature(self.kernel).parameters.keys() - {self.param_input}),
                *spec.sample_sites,
            }
            unknown = [
                name
                for name in (
                    *(name for names in card.treatments.values() for name in names),
                    *([card.unit] if card.unit else []),
                )
                if name not in known
            ]
            if unknown:
                msg = (
                    f"Card name(s) {', '.join(map(repr, unknown))} are none of the "
                    "declared features, the input `X`, the kernel's keyword "
                    "arguments, or its sample sites: "
                    f"{', '.join(map(repr, sorted(known)))}."
                )
                raise ValueError(msg)
        self._card = card

    @property
    def param_input(self) -> str:
        """Parameter name in :attr:`~aimz.ImpactModel.kernel` for the input data."""
        return self._param_input

    @property
    def param_output(self) -> str:
        """Parameter name in :attr:`~aimz.ImpactModel.kernel` for the output data."""
        return self._param_output

    @property
    def posterior(self) -> dict[str, Array] | None:
        """Posterior samples by site name, or ``None`` if not set.

        Replace them with :meth:`~aimz.ImpactModel.set_posterior_sample` or a refit; a
        change in place leaves stale copies on the devices.
        """
        return self._posterior

    @property
    def rng_key(self) -> Array:
        """Pseudo-random number generator key."""
        return self._rng_key

    @property
    def temp_dir(self) -> str | None:
        """Path of the model's temporary directory, or ``None`` if none exists."""
        return self._temp_dir.name if self._temp_dir else None

    @property
    def vi_result(self) -> SVIRunResult | None:
        """Variational inference result, or ``None`` if not set.

        :setter: Sets the :external:data:`~numpyro.infer.svi.SVIRunResult` without
            marking the model fitted or drawing samples (:meth:`~aimz.ImpactModel.fit`
            and :meth:`~aimz.ImpactModel.fit_on_batch` continue from its state),
            issuing a :class:`~aimz.FitWarning` if ``losses`` contains NaN or Inf.
        """
        return self._vi_result

    @vi_result.setter
    def vi_result(self, vi_result: SVIRunResult) -> None:
        """Set the variational inference result.

        Args:
            vi_result: The result of an SVI run, with ``params``, ``state``, and
                ``losses``.

        Warns:
            FitWarning: If the losses contain NaN or Inf.
        """
        if not np.all(np.isfinite(vi_result.losses)):
            msg = "Loss contains NaN or Inf, indicating numerical instability."
            warn(msg, category=FitWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)
        self._vi_result = vi_result
        self._vi_state = vi_result.state

    def _params(self) -> dict[str, Array]:
        """Return the ``param`` values and mutable state of the SVI result, if any."""
        if self.vi_result is None:
            return {}

        return {
            **self.vi_result.params,
            **(getattr(self.vi_result.state, "mutable_state", None) or {}),
        }

    def _bind_kernel_args(
        self,
        X: ArrayLike,
        kwargs: Mapping[str, object],
    ) -> dict[str, object]:
        """Bind the input and the extra arguments to the kernel signature.

        Raises:
            TypeError: If :attr:`~aimz.ImpactModel.param_input` or
                :attr:`~aimz.ImpactModel.param_output` is passed as an argument.
        """
        _group_kwargs(kwargs, forbid=(self.param_input, self.param_output))

        return signature(self.kernel).bind(**{self.param_input: X, **kwargs}).arguments

    def _build_kernel_spec(
        self,
        args_bound: Mapping[str, object],
        *,
        with_output: bool,
        rows_more: int | None = None,
        whole: Collection[str] = (),
    ) -> KernelSpec:
        """Trace the kernel with a call's arguments through :func:`_trace_kernel`.

        A new trace records into the model's containers and merges its sites into the
        model's spec.

        Returns:
            The spec of the trace with these arguments.
        """
        with _TRACE_LOCK:
            spec, self._kernel_spec = _trace_kernel(
                args_bound,
                with_output=with_output,
                rows_more=rows_more,
                whole=whole,
                kernel=self.kernel,
                rng_key=self.rng_key,
                param_input=self.param_input,
                param_output=self.param_output,
                kernel_spec=self._kernel_spec,
                specs=self._specs,
                relations=self._relations,
                dims=self._dims,
                site_sizes=self._site_sizes,
                observed_sites=self._observed_sites,
                fitted_sites=self._fitted_sites,
                coupled_sites=self._coupled_sites,
                site_parents=self._site_parents,
                site_upstream=self._site_upstream,
                site_arguments=self._site_arguments,
                site_dists=self._site_dists,
            )

        return spec

    def _call_spec(self, args_bound: Mapping[str, object]) -> KernelSpec | None:
        """Return the spec of a trace of the kernel with a call's arguments.

        If a traced kernel fails on them, as one whose subsampling plate is smaller than
        the input, the call uses the model's spec. The failure is remembered by the
        arguments' shapes and types, so arrays of other shapes or types trace again.
        """
        leaves, static = _partition(args_bound)
        failed = (static, *((np.shape(a), jnp.result_type(a)) for a in leaves))
        if static not in self._specs and failed not in self._plan_cache:
            try:
                return self._build_kernel_spec(args_bound, with_output=False)
            except AimzWarning:
                raise
            except Exception:
                # An untraced kernel has no spec to fall back on
                if not (self._kernel_spec and self._kernel_spec.traced):
                    raise
                self._plan_cache[failed] = (frozenset(), False, {})

        return self._specs.get(static, self._kernel_spec)

    def _recomputed_sites(self) -> set[str]:
        """Return posterior sites traced as per-observation deterministic sites.

        Because the kernel recomputes these sites during forward passes, device
        transfers omit them whenever the call's trace does not read their stored values.
        """
        spec = cast("KernelSpec", self._kernel_spec)

        return {
            k
            for k in set(spec.return_sites) - set(spec.sample_sites)
            if k in (self._posterior or {}) and self._site_sizes.get(k, (0, 0))[0]
        }

    def _create_artifact_path(
        self,
        output_dir: str | Path | None,
    ) -> Path:
        """Create a ``<UTC timestamp>_<caller>`` directory for one disk-backed call.

        Without an ``output_dir``, it goes under the model's temporary directory, which
        is created on first use. A name that another call took gets the suffix ``_1``,
        ``_2``, and so on.
        """
        if output_dir is None:
            with _TEMP_DIR_LOCK:
                if self._temp_dir is None:
                    self._temp_dir = TemporaryDirectory()
                    logger.info(
                        "Temporary directory created at: %s", self._temp_dir.name
                    )
                output_dir = self._temp_dir.name
            logger.info(
                "No output directory provided; using the model's temporary directory "
                "for storing output",
            )
        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        # Use the outermost method of this instance in the call stack as suffix
        caller = None
        for frame in stack(context=0):
            if frame.frame.f_locals.get("self") is not self:
                break
            caller = frame.function
        artifact_path = output_dir / f"{timestamp}_{caller}"
        for n in count(1):
            try:
                artifact_path.mkdir(parents=False, exist_ok=False)
                break
            except FileExistsError:
                artifact_path = output_dir / f"{timestamp}_{caller}_{n}"

        return artifact_path

    def _stream_to_datatree(
        self,
        write: Callable[[Path | None], dict[str, DaskArray] | None],
        *,
        store: str,
        output_dir: str | Path | None,
        group: str,
        attrs: Mapping[str, object] | None = None,
        requested: Iterable[str] = (),
    ) -> xr.DataTree:
        """Run one streamed write and assemble its output tree.

        ``write`` streams into the artifact path, or into host memory when given
        ``None``, and returns the in-memory site arrays, if any. Any failure, including
        a warning for a missing ``requested`` site raised as an error, removes the
        artifact path.
        """
        artifact_path = (
            self._create_artifact_path(output_dir) if store == "persistent" else None
        )
        try:
            result = write(artifact_path)
            dt = _build_datatree(
                (
                    artifact_path
                    if artifact_path is not None
                    else cast("dict[str, DaskArray]", result)
                ),
                group=group,
                posterior=self.posterior,
                num_chains=self._num_chains,
                dims=self._dims,
                attrs=attrs,
            )
            _warn_missing_return_sites(requested, returned=dt[group].data_vars)
        except BaseException:
            if artifact_path is not None:
                rmtree(artifact_path, ignore_errors=True)
            raise

        return dt

    def sample_prior_predictive_on_batch(
        self,
        X: ArrayLike,
        *,
        intervention: dict | None = None,
        num_samples: int = 1000,
        rng_key: Array | None = None,
        return_sites: str | Iterable[str] | None = None,
        return_datatree: bool = True,
        **kwargs: object,
    ) -> xr.DataTree | dict[str, npt.NDArray]:
        """Draw samples from the prior predictive distribution in one in-memory batch.

        The kernel's ``param`` sites keep their initial values, not those a fit learned.

        Args:
            X: Input array with observations on the leading axis.
            intervention: Replacement values by sample site name, applied while
                sampling.
            num_samples: The number of samples to draw.
            rng_key: A pseudo-random number generator key, split from an internal key by
                default.
            return_sites: Names of the sites to return; by default the output and the
                deterministic sites.
            return_datatree: Whether to return an :external:class:`~xarray.DataTree`
                instead of a :class:`dict`.
            **kwargs: Additional arguments passed to the model; must hold arrays or
                hashable values.

        Returns:
            Prior predictive samples. A tree also holds the posterior samples, if
            any; a dictionary holds only the returned sites.

        Raises:
            KernelValidationError: If a traced site name contains ``/``, a sample or
                deterministic site is named ``chain`` or ``draw``, or the output site
                is missing or neither a sample nor a deterministic site.
            TypeError: If :attr:`~aimz.ImpactModel.param_input` or
                :attr:`~aimz.ImpactModel.param_output` is passed as an argument.
            ValueError: If ``X`` is 0-D, or ``intervention`` names a site that is not a
                sample site of the kernel.
            NotImplementedError: If a site's prior cannot be sampled, such as an
                improper prior, even when the site is intervened on.

        Warns:
            AimzWarning: If the call is the first to trace the kernel and a posterior
                set before it holds a site the trace does not record.
            OutputWarning: If the draws may not be what the call asked for: a return
                site that is intervened on, a requested one that is missing, an output
                without one value per observation, or dimension names falling back to
                defaults.

        See Also:
            :meth:`~aimz.ImpactModel.sample_prior_predictive` for the streaming,
            sharded counterpart.

        Examples:
            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> draws = make_model().sample_prior_predictive_on_batch(
            ...     X, trt=trt, num_samples=10, return_sites=["tau", "y"],
            ...     return_datatree=False,
            ... )
            >>> {site: value.shape for site, value in draws.items()}
            {'tau': (10,), 'y': (10, 500)}
        """
        X = cast("Array", _validate_X_y_to_jax(X))

        args_bound = _to_jax(self._bind_kernel_args(X, kwargs=kwargs))
        spec = self._call_spec(args_bound)
        _validate_intervention(intervention, kernel_spec=spec)
        sites = _coerce_return_sites(
            return_sites,
            intervention=intervention,
            spec=spec or self._kernel_spec,
        )

        if rng_key is None:
            with _KEY_LOCK:
                self._rng_key, rng_key = random.split(self._rng_key)

        prior_predictive_samples = device_get(
            _sample_forward(
                self.kernel,
                rng_keys=random.split(rng_key, num=num_samples),
                return_sites=sites,
                samples=None,
                params=None,
                intervention=_to_jax(intervention or {}),
                model_kwargs=args_bound,
            ),
        )
        if return_sites is not None:
            _warn_missing_return_sites(sites, returned=prior_predictive_samples)
        out = prior_predictive_samples.get(self.param_output)
        if out is not None and np.shape(out)[1:2] != (len(X),):
            msg = (
                f"The output site {self.param_output!r} does not have one value per "
                "observation of the input."
            )
            warn(msg, category=OutputWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)

        if not return_datatree:
            return prior_predictive_samples

        return _build_datatree(
            prior_predictive_samples,
            group="prior_predictive",
            posterior=self.posterior,
            num_chains=self._num_chains,
            dims=self._dims,
            attrs=_draw_attrs(rng_key),
        )

    def sample_prior_predictive(
        self,
        X: ArrayLike | ArrayLoader | Iterable[Mapping[str, Array | np.ndarray]],
        *,
        intervention: dict | None = None,
        num_samples: int = 1000,
        rng_key: Array | None = None,
        return_sites: str | Iterable[str] | None = None,
        shard_axis: Literal["obs", "draw"] = "obs",
        batch_size: int | None = None,
        store: Literal["persistent", "memory"] = "persistent",
        output_dir: str | Path | None = None,
        progress: bool = True,
        **kwargs: object,
    ) -> xr.DataTree:
        """Draw samples from the prior predictive distribution.

        The kernel's ``param`` sites keep their initial values, not those a fit learned.

        Args:
            X: Input array with observations on the leading axis, or a data loader
                yielding batch mappings keyed by kernel parameter names.
            intervention: Replacement values by sample site name, applied while
                sampling.
            num_samples: The number of samples to draw.
            rng_key: A pseudo-random number generator key, split from an internal key by
                default.
            return_sites: Names of the sites to return; by default the output and the
                deterministic sites.
            shard_axis: ``"obs"`` shards the input across devices and replicates the
                draws; ``"draw"`` shards the draws and replicates the input, which must
                then be an array. A kernel that computes across observations with array
                operations, such as a lag, needs ``"draw"``.
            batch_size: Observations per batch under ``"obs"``, draws per batch under
                ``"draw"``, and the chunk size of the stored results. Chosen
                automatically if ``None``; ignored for a data loader.
            store: ``"persistent"`` streams the batches to a Zarr store under
                ``output_dir`` and returns a lazy tree recording its ``artifact_path``;
                ``"memory"`` keeps the batches in host memory.
            output_dir: Directory for the Zarr store, created if needed; each call
                writes its own subdirectory. By default a temporary directory of the
                model, removed by :meth:`~aimz.ImpactModel.cleanup`,
                :meth:`~aimz.ImpactModel.cleanup_models`, or garbage collection.
            progress: Whether to display a progress bar.
            **kwargs: Additional arguments passed to the model. Arrays aligned with
                ``X`` are batched with it; other values are passed whole, arrays
                traced and the rest static.

        Returns:
            Prior predictive samples, with the posterior samples, if any.

        Raises:
            KernelValidationError: If a traced site name contains ``/``, a sample or
                deterministic site is named ``chain`` or ``draw``, or the output site
                is missing or neither a sample nor a deterministic site.
            TypeError: If :attr:`~aimz.ImpactModel.param_input` or
                :attr:`~aimz.ImpactModel.param_output` is passed as an argument, or
                ``shard_axis="draw"`` is used with a data loader ``X``.
            ValueError: If ``shard_axis``, ``batch_size``, ``store``, or
                ``output_dir`` is invalid, ``X`` is 0-D or empty, or ``intervention``
                names a site that is not a sample site of the kernel.
            NotImplementedError: If a site's prior cannot be sampled, such as an
                improper prior, even when intervened on. Also if the input cannot rerun
                under ``shard_axis="draw"`` (a data loader, or an array larger than a
                subsampling plate) and a return site lacks a matching observation axis
                (unless a non-intervened global site's length matches the per-device
                batch on a fixed-size kernel).

        Warns:
            AimzWarning: If the call is the first to trace the kernel and a posterior
                set before it holds a site the trace does not record.
            OutputWarning: If the draws may not be what the call asked for: a return
                site that is intervened on, a requested one that is missing, an output
                without one value per observation of an array input (rerunning under
                ``shard_axis="draw"``), dimension names falling back to defaults, a
                shuffling multi-batch :class:`~aimz.utils.data.ArrayLoader`, or data
                loader batches that split a kernel computing across observations.
            PerformanceWarning: If ``shard_axis="obs"`` cannot split an array input
                (rerunning under ``shard_axis="draw"``), ``batch_size`` (or a
                multi-batch :class:`~aimz.utils.data.ArrayLoader`) is not divisible by
                the device count under ``shard_axis="obs"``, or ``store="memory"``
                exceeds available host memory.

        See Also:
            :meth:`~aimz.ImpactModel.sample_prior_predictive_on_batch` for a
            single-batch, in-memory alternative.

        Examples:
            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> prior = make_model().sample_prior_predictive(
            ...     X, trt=trt, num_samples=10, store="memory", progress=False
            ... )
            >>> dict(prior.prior_predictive.sizes)
            {'chain': 1, 'draw': 10, 'obs': 500}
        """
        _validate_shard_axis(shard_axis, X=X)
        _validate_batch_size(batch_size, X=X)
        _validate_store(store, output_dir=output_dir)
        _validate_aligned_inputs(X, y=None)

        stream = None
        if isinstance(X, ArrayLike):
            args_bound = self._bind_kernel_args(X, kwargs=kwargs)
            obs_names = {
                self.param_input,
                *_group_kwargs(kwargs, n_obs=np.shape(X)[0])[0],
            }
        else:
            stream = self._streamer.setup_stream(
                _WriteRequest(
                    shard_axis,
                    X=X,
                    return_sites=(),
                    num_samples=num_samples,
                    batch_size=batch_size,
                    artifact_path=None,
                    progress=progress,
                    kwargs=kwargs,
                ),
                y=None,
            )
            batch = dict(stream[2])
            batch.pop(self.param_output, None)
            args_bound = self._bind_kernel_args(
                batch.pop(self.param_input),
                kwargs={**kwargs, **batch},
            )
            obs_names = {self.param_input, *batch}

        # An untraced kernel that fails on all the rows, as one whose subsampling plate
        # is smaller than the input, is traced on one row. Only this call keeps that
        # trace, so a later call on all the rows traces them
        try:
            spec = self._call_spec(args_bound)
        except Exception:
            spec = self._call_spec(
                {
                    k: (cast("Any", v)[:1] if k in obs_names else v)
                    for k, v in args_bound.items()
                }
            )
            self._specs.pop(_partition(args_bound)[1], None)
        _validate_intervention(intervention, kernel_spec=spec)

        requested = return_sites is not None
        return_sites = _coerce_return_sites(
            return_sites,
            intervention=intervention,
            spec=spec or self._kernel_spec,
        )
        shard_axis, batch_size = _plan_execution(
            X,
            shard_axis=shard_axis,
            batch_size=batch_size,
            num_samples=num_samples,
            nbytes=_output_nbytes(self._site_sizes, return_sites),
            posterior=None,
            return_sites=return_sites,
            kwargs=kwargs,
            intervention=intervention,
            kernel=self.kernel,
            rng_key=self.rng_key,
            param_input=self.param_input,
            param_output=self.param_output,
            kernel_spec=self._kernel_spec,
            coupled_sites=self._coupled_sites,
            observed_sites=self._observed_sites,
            num_devices=self._num_devices,
            plan_cache=self._plan_cache,
        )

        if rng_key is None:
            with _KEY_LOCK:
                self._rng_key, rng_key = random.split(self._rng_key)

        return self._stream_to_datatree(
            lambda artifact_path: self._streamer.write_predictive(
                _WriteRequest(
                    shard_axis,
                    X=X,
                    return_sites=return_sites,
                    num_samples=num_samples,
                    batch_size=batch_size,
                    artifact_path=artifact_path,
                    progress=progress,
                    kwargs=kwargs,
                    dims=self._dims,
                ),
                kernel=self.kernel,
                rng_key=rng_key,
                group="prior_predictive",
                posterior=self.posterior,
                params=None,
                intervention=intervention,
                stream=stream,
            ),
            store=store,
            output_dir=output_dir,
            group="prior_predictive",
            attrs=_draw_attrs(
                rng_key,
                X=X,
                shard_axis=shard_axis,
                batch_size=batch_size,
                num_devices=self._num_devices,
            ),
            requested=return_sites if requested else (),
        )

    def sample(
        self,
        *,
        num_samples: int = 1000,
        rng_key: Array | None = None,
        return_sites: str | Iterable[str] | None = None,
        return_datatree: bool = True,
        **kwargs: object,
    ) -> xr.DataTree | dict[str, npt.NDArray]:
        """Draw posterior samples from the model's inference state.

        Under SVI, each draw is a call of the guide, so a point-estimate guide gives the
        same point in every draw; set draws made another way with
        :meth:`~aimz.ImpactModel.set_posterior_sample`.

        Args:
            num_samples: The number of posterior samples to draw. Under MCMC, it counts
                per chain and before thinning, as the sampler's ``num_samples`` does.
            rng_key: A pseudo-random number generator key, split from an internal key by
                default. Ignored for MCMC, which continues its chain.
            return_sites: Names of the sites to return; by default the kernel's latent
                sites, or every site the guide draws if no trace of the kernel has
                observed the output yet. Ignored for MCMC.
            return_datatree: Whether to return an :external:class:`~xarray.DataTree`
                instead of a :class:`dict`.
            **kwargs: Arguments passed to the model under MCMC, and to the guide under
                SVI.

        Returns:
            Posterior samples.

        Raises:
            NotFittedError: If there is no inference state to sample from: no completed
                MCMC run, or no ``vi_result`` under SVI.
            TypeError: If the model has no inference object. Also if a kernel argument
                without a default, or the output, is missing under MCMC, or under SVI
                before the guide has run, as with a ``vi_result`` from another SVI
                object.

        Warns:
            OutputWarning: If a requested return site is missing from the output, or
                dimension names fall back to defaults.

        Examples:
            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> im = make_model().fit_on_batch(
            ...     X, y, trt=trt, num_steps=1000, progress=False
            ... )
            >>> posterior = im.sample(num_samples=100)
            >>> sorted(posterior.posterior.data_vars)
            ['b', 'sigma', 'tau', 'w']
        """
        if self.inference is None:
            msg = "`.sample()` is not supported without an inference object."
            raise TypeError(msg)
        kwargs = _to_jax(kwargs)
        if isinstance(self.inference, MCMC):
            if self.inference.last_state is None:
                msg = (
                    "This ImpactModel instance has no MCMC state to sample from. "
                    "Call `.fit_on_batch()`, or run the MCMC directly, before using "
                    "`.sample()`."
                )
                raise NotFittedError(msg)
            args_bound = signature(self.kernel).bind(**kwargs).arguments
            if self.param_output not in args_bound:
                msg = f"{self.param_output!r} must be provided in `.sample()`."
                raise TypeError(msg)
            # Continue the chain for this call only; later fits keep their own settings
            saved = self.inference.post_warmup_state, self.inference.num_samples
            self.inference.post_warmup_state = self.inference.last_state
            self.inference.num_samples = num_samples
            try:
                self.inference.run(
                    self.inference.post_warmup_state.rng_key,
                    **args_bound,
                )
            finally:
                self.inference.post_warmup_state, self.inference.num_samples = saved
                # The collection bounds follow the restored number of samples
                self.inference._set_collection_params()
            self.inference.transfer_states_to_host()
            posterior_samples = dict(self.inference.get_samples())
        else:
            if self.vi_result is None:
                msg = (
                    "This ImpactModel instance has no inference result to sample from. "
                    "Call `.fit()` or `.fit_on_batch()`, or set `vi_result`, before "
                    "using `.sample()`."
                )
                raise NotFittedError(msg)
            if rng_key is None:
                with _KEY_LOCK:
                    self._rng_key, rng_key = random.split(self._rng_key)
            # A guide that has not run yet is set up before the draws, with the output
            # observed as in training.
            if self.inference.constrain_fn is None:
                args_bound = signature(self.kernel).bind(**kwargs).arguments
                if self.param_output not in args_bound:
                    msg = f"{self.param_output!r} must be provided in `.sample()`."
                    raise TypeError(msg)
                rng_key, rng_init = random.split(rng_key)
                with _TRACE_LOCK:
                    self.inference.init(rng_init, **args_bound)
            spec = self._kernel_spec
            requested = return_sites is not None
            if return_sites is None and spec is not None and spec.output_observed:
                return_sites = spec.sample_sites
            sites = (
                _coerce_return_sites(return_sites) if return_sites is not None else None
            )
            posterior_samples = device_get(
                _sample_forward(
                    self.inference.guide,
                    rng_keys=random.split(rng_key, num=num_samples),
                    return_sites=sites,
                    samples=None,
                    params=self._params(),
                    intervention=None,
                    model_kwargs=kwargs,
                ),
            )
            if requested:
                _warn_missing_return_sites(sites or (), returned=posterior_samples)

        if not return_datatree:
            return posterior_samples

        return _build_datatree(
            posterior_samples,
            group="posterior",
            num_chains=(
                self.inference.num_chains if isinstance(self.inference, MCMC) else 1
            ),
            dims=self._dims,
        )

    def sample_posterior_predictive_on_batch(
        self,
        X: ArrayLike,
        *,
        intervention: dict | None = None,
        condition: dict | None = None,
        rng_key: Array | None = None,
        return_sites: str | Iterable[str] | None = None,
        return_datatree: bool = True,
        **kwargs: object,
    ) -> xr.DataTree | dict[str, npt.NDArray]:
        """Draw samples from the posterior predictive distribution.

        An alias of :meth:`~aimz.ImpactModel.predict_on_batch` with ``in_sample=True``;
        see it for the arguments, errors, and warnings.
        """
        return self.predict_on_batch(
            X,
            intervention=intervention,
            condition=condition,
            rng_key=rng_key,
            in_sample=True,
            return_sites=return_sites,
            return_datatree=return_datatree,
            **kwargs,
        )

    def sample_posterior_predictive(
        self,
        X: ArrayLike | ArrayLoader | Iterable[Mapping[str, Array | np.ndarray]],
        *,
        intervention: dict | None = None,
        condition: dict | None = None,
        rng_key: Array | None = None,
        return_sites: str | Iterable[str] | None = None,
        shard_axis: Literal["obs", "draw"] = "obs",
        batch_size: int | None = None,
        store: Literal["persistent", "memory"] = "persistent",
        output_dir: str | Path | None = None,
        progress: bool = True,
        **kwargs: object,
    ) -> xr.DataTree:
        """Draw samples from the posterior predictive distribution.

        An alias of :meth:`~aimz.ImpactModel.predict` with ``in_sample=True``; see it
        for the arguments, errors, and warnings.
        """
        return self.predict(
            X,
            intervention=intervention,
            condition=condition,
            rng_key=rng_key,
            in_sample=True,
            return_sites=return_sites,
            batch_size=batch_size,
            shard_axis=shard_axis,
            store=store,
            output_dir=output_dir,
            progress=progress,
            **kwargs,
        )

    def train_on_batch(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        rng_key: Array | None = None,
        **kwargs: object,
    ) -> tuple[SVIState, Array]:
        """Run one SVI step on a batch, keeping the state internally.

        Each step continues from the model's SVI state. A latent site that a new
        keyword argument adds has no guide parameters there; fit it with a new model
        and a new guide.

        Args:
            X: Input array with observations on the leading axis.
            y: Output array with observations on the leading axis.
            rng_key: A pseudo-random number generator key, used only to initialize the
                SVI state when it is not set yet; by default an internal key is split.
            **kwargs: Additional arguments passed to the model; arrays are traced and
                the rest static.

        Returns:
            The updated SVI state and the loss.

        Raises:
            KernelValidationError: If a traced site name contains ``/``, a sample or
                deterministic site is named ``chain`` or ``draw``, or the output site
                is missing or not an observed sample site.
            TypeError: If the model has no inference object or its inference method is
                MCMC, or :attr:`~aimz.ImpactModel.param_input` or
                :attr:`~aimz.ImpactModel.param_output` is passed as an argument.

        Warns:
            OutputWarning: If a traced plate or ``event_dims`` name cannot apply and
                falls back to default dimension names.

        See Also:
            :meth:`~aimz.ImpactModel.fit` and :meth:`~aimz.ImpactModel.fit_on_batch`
            for full training loops that also draw posterior samples.

        Examples:
            >>> import numpy as np
            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> im = make_model()
            >>> for _ in range(10):
            ...     state, loss = im.train_on_batch(X, y, trt=trt)
            >>> bool(np.isfinite(loss))
            True
        """
        if self.inference is None:
            msg = "`.train_on_batch()` is not supported without an inference object."
            raise TypeError(msg)
        if isinstance(self.inference, MCMC):
            msg = (
                "`.train_on_batch()` is not supported for MCMC inference. Use "
                "`.fit_on_batch()` instead."
            )
            raise TypeError(msg)
        _group_kwargs(kwargs, forbid=(self.param_input, self.param_output))
        batch = {self.param_input: X, self.param_output: y, **kwargs}

        svi = cast("SVI", self.inference)
        # Setup runs the kernel outside the compiled step, on JAX arrays as the step
        # sees them, since `fit` may pass NumPy batches. The spec is traced apart from
        # `svi.init`, which a set `vi_result` can make unneeded, and is keyed by the
        # static part, so a step with known arguments neither binds nor converts them
        leaves, static = _partition(batch)
        if (
            static not in self._specs
            or self._vi_state is None
            or svi.constrain_fn is None
        ):
            batch = _to_jax(batch)
            leaves = _partition(batch)[0]
        if static not in self._specs:
            self._specs[static] = self._build_kernel_spec(
                signature(self.kernel).bind(**batch).arguments,
                with_output=True,
            )
        if self._vi_state is None or svi.constrain_fn is None:
            if rng_key is None:
                with _KEY_LOCK:
                    self._rng_key, rng_key = random.split(self._rng_key)
            state = svi.init(rng_key, **batch)
            self._vi_state = state if self._vi_state is None else self._vi_state
        # Array leaves are traced; every other value is static
        if self._fn_vi_update is None:
            svi = cast("SVI", self.inference)

            def update(
                state: SVIState,
                leaves: list,
                static: tuple,
            ) -> tuple[SVIState, Array]:
                return svi.update(state, **_combine(leaves, static))

            self._fn_vi_update = jit(update, static_argnums=2)
        self._vi_state, loss = self._fn_vi_update(self._vi_state, leaves, static)

        return self._vi_state, loss

    def fit_on_batch(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        num_steps: int = 10000,
        num_samples: int = 1000,
        rng_key: Array | None = None,
        progress: bool = True,
        **kwargs: object,
    ) -> Self:
        """Fit the model to one batch of data.

        With SVI, runs the optimization on the batch, continuing from any existing
        state, and draws posterior samples from the guide; with MCMC, runs the sampler.
        Create a new model to restart SVI. Under SVI, a latent site that a new keyword
        argument adds needs a new model with a new guide, or the posterior lacks it and
        the predictive methods draw it from its prior.

        Under SVI, each draw is a call of the guide, so a point-estimate guide gives the
        same point in every draw; set draws made another way with
        :meth:`~aimz.ImpactModel.set_posterior_sample`.

        Args:
            X: Input array with observations on the leading axis.
            y: Output array with observations on the leading axis.
            num_steps: Number of optimization steps. Ignored for MCMC.
            num_samples: The number of posterior samples to draw. Ignored for MCMC.
            rng_key: A pseudo-random number generator key, split from an internal key by
                default.
            progress: Whether to display a progress bar. Ignored for MCMC.
            **kwargs: Additional arguments passed to the model; with SVI, arrays are
                traced and the rest static.

        Returns:
            The fitted model instance.

        Raises:
            KernelValidationError: If a traced site name contains ``/``, a sample or
                deterministic site is named ``chain`` or ``draw``, or the output site
                is missing or not an observed sample site.
            TypeError: If the model has no inference object, or
                :attr:`~aimz.ImpactModel.param_input` or
                :attr:`~aimz.ImpactModel.param_output` is passed as an argument.
            ValueError: If ``X`` or ``y`` is 0-D, ``y`` does not share ``X``'s
                leading-axis size, or ``num_steps`` is less than one with SVI.

        Warns:
            FitWarning: If the losses contain NaN or Inf.
            OutputWarning: If a traced plate or ``event_dims`` name cannot apply and
                falls back to default dimension names.

        See Also:
            :meth:`~aimz.ImpactModel.fit` for minibatch SVI training, and
            :meth:`~aimz.ImpactModel.train_on_batch` for a single SVI step.

        Examples:
            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> im = make_model().fit_on_batch(
            ...     X, y, trt=trt, num_steps=1000, progress=False
            ... )
            >>> im.is_fitted()
            True
            >>> im.vi_result.losses.shape
            (1000,)
        """
        if self.inference is None:
            msg = "`.fit_on_batch()` is not supported without an inference object."
            raise TypeError(msg)
        X, y = _validate_X_y_to_jax(X, y=y)

        _group_kwargs(kwargs, forbid=(self.param_input, self.param_output))
        args_bound = (
            signature(self.kernel)
            .bind(**{self.param_input: X, self.param_output: y, **_to_jax(kwargs)})
            .arguments
        )
        self._build_kernel_spec(args_bound, with_output=True)
        if rng_key is None:
            with _KEY_LOCK:
                self._rng_key, rng_key = random.split(self._rng_key)
        rng_key, rng_subkey = random.split(rng_key)
        # Release the placement of the posterior this call replaces
        self._streamer.place_posterior(None, sharding=None)
        if isinstance(self.inference, SVI):
            svi = self.inference
            if self._vi_state is not None and svi.constrain_fn is None:
                rng_key, rng_init = random.split(rng_key)
                svi.init(rng_init, **args_bound)
            if num_steps < 1:
                msg = "num_steps must be a positive integer."
                raise ValueError(msg)
            logger.info("Performing variational inference optimization")
            state = (
                svi.init(rng_subkey, **args_bound)
                if self._vi_state is None
                else self._vi_state
            )
            # The steps run as a scan in up to 20 equal chunks, so the bar advances
            # between chunks; the arrays are traced, so later calls with the same
            # shapes reuse the program
            if self._fn_vi_run is None:

                def run(
                    state: SVIState,
                    leaves: list,
                    static: tuple,
                    length: int,
                ) -> tuple[SVIState, Array]:
                    def step(state: SVIState, _: None) -> tuple[SVIState, Array]:
                        return svi.update(state, **_combine(leaves, static))

                    return lax.scan(step, state, None, length=length)

                self._fn_vi_run = jit(run, static_argnums=(2, 3))
            leaves, static = _partition(args_bound)
            size = num_steps // max(d for d in range(1, 21) if num_steps % d == 0)
            losses: list = []
            with tqdm(
                total=num_steps, disable=not progress, dynamic_ncols=True
            ) as pbar:
                for start in range(0, num_steps + size, size):
                    if start < num_steps:
                        state, loss = self._fn_vi_run(state, leaves, static, size)
                        losses.append(loss)
                    # A chunk's losses are read while the next chunk runs, so the device
                    # never waits for the bar
                    if start:
                        i = start // size - 1
                        losses[i] = device_get(losses[i])
                        pbar.update(size)
                        pbar.set_postfix_str(
                            f"init loss: {losses[0][0]:.4f}, avg. loss "
                            f"[{start - size + 1}-{start}]: {losses[i].mean():.4f}",
                            refresh=False,
                        )
            self.vi_result: SVIRunResult = SVIRunResult(
                params=svi.get_params(state),
                state=state,
                losses=np.concatenate(losses),
            )

            # Clear the previous fit first: the draw below rejects diverged parameters
            self._is_fitted = False
            self._posterior = None
            logger.info("Drawing posterior samples (num_samples=%d)", num_samples)
            rng_key, rng_subkey = random.split(rng_key)
            self._posterior = _sample_forward(
                self.inference.guide,
                rng_keys=random.split(rng_subkey, num=num_samples),
                return_sites=cast("KernelSpec", self._kernel_spec).sample_sites,
                samples=None,
                params=self._params(),
                intervention=None,
                model_kwargs=args_bound,
            )
            self._num_chains = 1
            self._num_samples = num_samples
        elif isinstance(self.inference, MCMC):
            logger.info(
                "Drawing posterior samples (num_samples=%d)",
                self.inference.num_samples,
            )
            self.inference.run(rng_subkey, **args_bound)
            self.inference.transfer_states_to_host()
            self._posterior = dict(self.inference.get_samples())
            self._num_chains = self.inference.num_chains
            self._num_samples = (
                next(iter(self.posterior.values())).shape[0] if self.posterior else 0
            )
        self._is_fitted = True

        return self

    def fit(
        self,
        X: ArrayLike | ArrayLoader | Iterable[Mapping[str, Array | np.ndarray]],
        y: ArrayLike | None = None,
        *,
        num_samples: int = 1000,
        rng_key: Array | None = None,
        progress: bool = True,
        batch_size: int | None = None,
        epochs: int = 1,
        shuffle: bool = True,
        **kwargs: object,
    ) -> Self:
        """Fit the model with variational inference over minibatches.

        After the last epoch, posterior samples are drawn from the guide, called on the
        whole array input in its original order. Training continues from any existing
        SVI state; create a new model to restart. A latent site that a new keyword
        argument adds needs a new model with a new guide, or the posterior lacks it and
        the predictive methods draw it from its prior.

        Each draw is a call of the guide, so a point-estimate guide gives the same
        point in every draw; set draws made another way with
        :meth:`~aimz.ImpactModel.set_posterior_sample`.

        Args:
            X: Input array with observations on the leading axis, or a data loader
                yielding batch mappings keyed by kernel parameter names, including the
                observed output. A data loader is iterated once per epoch, and the
                posterior is drawn with its last batch, so a latent site per
                observation covers only that batch.
            y: Output array with observations on the leading axis. Must be ``None``
                if ``X`` is a data loader.
            num_samples: The number of posterior samples to draw.
            rng_key: A pseudo-random number generator key, split from an internal key by
                default.
            progress: Whether to display a progress bar and the average loss of each
                epoch.
            batch_size: Observations per optimization step; the whole data if ``None``.
                Ignored for a data loader, which batches itself.
            epochs: The number of passes over the data.
            shuffle: Whether to shuffle the data at each epoch when it is split into
                batches. Ignored for a data loader.
            **kwargs: Additional arguments passed to the model. Arrays aligned with
                ``X`` are batched with it; other values are passed whole, arrays
                traced and the rest static.

        Returns:
            The fitted model instance.

        Raises:
            KernelValidationError: If a traced site name contains ``/``, a sample or
                deterministic site is named ``chain`` or ``draw``, or the output site
                is missing or not an observed sample site.
            TypeError: If the model has no inference object or its inference method is
                MCMC, :attr:`~aimz.ImpactModel.param_input` or
                :attr:`~aimz.ImpactModel.param_output` is passed as an argument, or
                ``y`` is passed with a data loader ``X``.
            ValueError: If ``X`` or ``y`` is 0-D, ``X`` is empty, ``y`` is missing for
                an array ``X`` or does not share its leading-axis size, or a data
                loader lacks the input or output field or yields no batches in an
                epoch.

        Warns:
            FitWarning: If the losses contain NaN or Inf, or if batches smaller than
                the data may train the wrong objective: an output site not scaled to
                the whole data (as by a plate whose ``size`` is the number of
                observations) while a site outside its plate, such as a global latent
                or a ``factor`` term, weighs against it; a site computing across
                observations that the batches split; or a per-observation latent the
                guide does not compute from the batch. Only an array input or an
                :class:`~aimz.utils.data.ArrayLoader` is checked for batches, on its
                first ``batch_size`` observations. A per-observation scale other than
                one skips the scale check, and a site drawn as one event over the
                observations is caught only when the event is as long as the batch.
            OutputWarning: If a traced plate or ``event_dims`` name cannot apply and
                falls back to default dimension names.

        See Also:
            :meth:`~aimz.ImpactModel.fit_on_batch` for single-batch SVI or MCMC
            fitting, and :meth:`~aimz.ImpactModel.train_on_batch` for a single SVI
            step.

        Examples:
            ``n_obs`` lets :func:`~aimz.testing.kernel` scale each minibatch to
            the whole data.

            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> im = make_model().fit(
            ...     X, y, trt=trt, n_obs=len(X), batch_size=100, epochs=100,
            ...     progress=False,
            ... )
            >>> im.vi_result.losses.shape
            (500,)
        """
        if self.inference is None:
            msg = "`.fit()` is not supported without an inference object."
            raise TypeError(msg)
        _validate_aligned_inputs(X, y=y)
        if y is None and isinstance(X, ArrayLike):
            msg = (
                "`y` is required for `fit()` when `X` is array-like. "
                "Provide `y`, or give `X` as a data loader that carries it."
            )
            raise ValueError(msg)
        if isinstance(self.inference, MCMC):
            msg = (
                "`.fit()` is not supported for MCMC inference. Use `.fit_on_batch()` "
                "instead."
            )
            raise TypeError(msg)

        rng_key_model = self._rng_key
        if rng_key is None:
            rng_key_model, rng_key = random.split(self._rng_key)

        rng_key, rng_subkey = random.split(rng_key)
        dataloader, kwargs_extra = _setup_inputs(
            X=X,
            y=y,
            param_input=self.param_input,
            param_output=self.param_output,
            rng_key=rng_subkey,
            batch_size=batch_size,
            shuffle=shuffle,
            **kwargs,
        )
        # A loader's fields may supply the arguments `bind_partial` leaves open
        names = {self.param_input, self.param_output}
        if isinstance(X, ArrayLoader) and (missing := names - X.dataset.arrays.keys()):
            msg = f"The data loader has no field named {min(missing)!r}."
            raise ValueError(msg)
        if isinstance(X, ArrayLike):
            signature(self.kernel).bind(
                **{self.param_input: X, self.param_output: y, **kwargs},
            )
        else:
            signature(self.kernel).bind_partial(**kwargs)
        kwargs_extra = _to_jax(kwargs_extra)
        # A keyword array as long as a batch but not the data is passed whole to every
        # batch; fail now, as `fit_on_batch` would, if the kernel cannot run on all the
        # rows with it
        if (
            isinstance(dataloader, ArrayLoader)
            and dataloader.batch_size < len(dataloader.dataset)
            and any(
                np.shape(leaf)[:1] == (dataloader.batch_size,)
                for leaf in _partition(kwargs_extra)[0]
            )
        ):
            arrays, static = _partition({**dataloader.dataset.arrays, **kwargs_extra})

            def run(arrays: list) -> None:
                with validation_enabled(is_validate=False):
                    trace(
                        substitute(
                            seed(self.kernel, rng_seed=self.rng_key),
                            substitute_fn=init_to_sample,
                        ),
                    ).get_trace(**_combine(arrays, static))

            eval_shape(run, arrays)
            del arrays
        # Commit model state only once the inputs are accepted
        self._rng_key = rng_key_model
        # Release the placement of the posterior this call replaces
        self._streamer.place_posterior(None, sharding=None)

        rng_key, rng_subkey = random.split(rng_key)
        # The output's scale on the first batch shows whether the kernel scales it to
        # the whole data. It must when a site outside the output's plate, such as a
        # global latent or a `factor` penalty, weighs against it; otherwise all terms
        # follow the batch
        if isinstance(dataloader, ArrayLoader) and dataloader.batch_size < len(
            dataloader.dataset,
        ):
            n_obs = len(dataloader.dataset)
            batch = _to_jax(
                {
                    k: _slice_rows(v, 0, dataloader.batch_size)
                    if isinstance(v, Array)
                    else v[: dataloader.batch_size]
                    for k, v in dataloader.dataset.arrays.items()
                },
            )
            # An unobserved output skips this check; the spec build below rejects it
            with validation_enabled(is_validate=False):
                # A subsampled plate takes its leading indices, which the check does not
                # read, since drawing them compiles anew on every call on CPU.
                model_trace = trace(
                    substitute(
                        seed(self.kernel, rng_seed=self.rng_key),
                        substitute_fn=lambda msg: (
                            jnp.arange(msg["args"][1])
                            if msg["type"] == "plate"
                            and msg["value"] is None
                            and msg["args"][1] < msg["args"][0]
                            else init_to_sample(msg)
                        ),
                    ),
                ).get_trace(**{**batch, **kwargs_extra})
            site = model_trace.get(self.param_output, {})
            # The output's outermost plate is the one over the batch's rows
            frames = sorted(site.get("cond_indep_stack") or (), key=lambda f: f.dim)[:1]
            rows = {f.name for f in frames}
            # Per-row weights leave no single scale to compare unless all are one
            scale = site.get("scale")
            scale = 1.0 if scale is None or np.all(scale == 1) else scale
            expected = n_obs / dataloader.batch_size
            if (
                site.get("is_observed")
                # A plate whose size is all the observations scales a batch to them,
                # whatever weights the kernel adds
                and not any(
                    model_trace.get(f.name, {}).get("args", (None,))[0] == n_obs
                    for f in frames
                )
                and np.ndim(scale) == 0
                and not np.isclose(scale, expected)
                and (
                    outside := [
                        name
                        for name, v in model_trace.items()
                        if v["type"] == "sample"
                        and name != self.param_output
                        and not rows & {f.name for f in v.get("cond_indep_stack") or ()}
                    ]
                )
            ):
                msg = (
                    f"`fit` trains on batches of {dataloader.batch_size} of {n_obs} "
                    "observations, but the kernel scales the output site "
                    f"{self.param_output!r} by {scale:g} for a batch rather than "
                    f"by {n_obs}/{dataloader.batch_size} = {expected:g}, so a batch "
                    "does not weigh as the whole data against site(s) "
                    f"{', '.join(map(repr, outside))} outside the output's plate. "
                    "Scale it in the kernel, as a plate whose `size` is the number of "
                    "observations and whose `subsample_size` is the number in each "
                    "batch does, with any site per observation and any factor chosen "
                    "on purpose, as for tempering, inside that plate, or fit with "
                    "`fit_on_batch`."
                )
                warn(msg, category=FitWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)
            del model_trace, site
            # Batches split sites that compute across observations: those recorded by
            # control flow, or drawn as an event sized by the rows, told apart from a
            # global event by growing only the batch's fields to twice its rows, capped
            # at the data's
            self._build_kernel_spec(
                signature(self.kernel).bind(**{**batch, **kwargs_extra}).arguments,
                with_output=True,
                rows_more=min(2 * dataloader.batch_size, n_obs),
                whole=kwargs_extra.keys(),
            )
            if coupled := sorted(self._coupled_sites):
                msg = (
                    f"`fit` trains on batches of {dataloader.batch_size} of {n_obs} "
                    "observations, but the kernel computes across observations at "
                    f"site(s) {', '.join(map(repr, coupled))}, which the batches "
                    "split. Fit with `fit_on_batch`, or with a `batch_size` that "
                    "covers the data."
                )
                warn(msg, category=FitWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)
            # Batches also split a latent site in the output's plate whose guide value
            # reads no batch array or follows the plate's indices: kept per row position
            # or plate index, it trains on whichever rows a batch brings. The guide is
            # traced, not run, with the current parameters or a first step's; any setup
            # runs on a copy of the guide where possible, so a stateful guide is
            # untouched if the warning is raised as an error.
            plates = self._dims.get(self.param_output, ())[:1]
            latent = {
                k
                for k in cast("KernelSpec", self._kernel_spec).sample_sites
                if k not in self._observed_sites
                and set(plates) & set(self._dims.get(k, ()))
            }
            if latent:
                svi = cast("SVI", self.inference)
                state = self._vi_state
                if state is None or svi.constrain_fn is None:
                    try:
                        guide = copy(svi.guide)
                    except Exception:
                        guide = svi.guide
                    svi = SVI(
                        svi.model,
                        guide,
                        svi.optim,
                        svi.loss,
                        **svi.static_kwargs,
                    )
                    init = svi.init(rng_subkey, **{**batch, **kwargs_extra})
                    state = init if state is None else state
                    del guide, init
                params = {
                    **svi.get_params(state),
                    **(getattr(state, "mutable_state", None) or {}),
                }
                closed, values = make_jaxpr(
                    lambda rows, idx: {
                        k: v["value"]
                        for k, v in trace(
                            seed(
                                substitute(
                                    substitute(svi.guide, data=params),
                                    # Indices the guide sets itself, as from a batched
                                    # kwarg, are kept
                                    substitute_fn=lambda msg: (
                                        idx
                                        if msg["type"] == "plate"
                                        and msg["name"] == plates[0]
                                        and msg["value"] is None
                                        else None
                                    ),
                                ),
                                self.rng_key,
                            ),
                        )
                        .get_trace(**rows, **kwargs_extra)
                        .items()
                        if k in latent and v["type"] == "sample"
                    },
                    return_shape=True,
                )(batch, jnp.arange(dataloader.batch_size))
                reads = {id(v) for v in closed.jaxpr.invars[:-1]}
                follows = {id(closed.jaxpr.invars[-1])}
                for eqn in closed.jaxpr.eqns:
                    for seen in (reads, follows):
                        if any(id(v) in seen for v in eqn.invars):
                            seen.update(map(id, eqn.outvars))
                latent = {
                    k
                    for k, v in zip(sorted(values), closed.jaxpr.outvars, strict=True)
                    if id(v) not in reads or id(v) in follows
                }
                del svi, state, params, closed
            if latent:
                msg = (
                    f"`fit` trains on batches of {dataloader.batch_size} of {n_obs} "
                    "observations, but the guide keeps a value per observation for "
                    f"site(s) {', '.join(map(repr, sorted(latent)))} that it does not "
                    "compute from the batch, so the batches pair those values with "
                    "other observations. Fit with `fit_on_batch`, with a `batch_size` "
                    "that covers the data, or with a guide that computes such a site "
                    "from each observation's inputs."
                )
                warn(msg, category=FitWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)
        # One batch covers the data, so it moves to the device once for every epoch
        if type(dataloader) is ArrayLoader and len(dataloader) == 1 and epochs > 0:
            dataloader = [_to_jax(dataloader.dataset.arrays)]
        n_batches = (
            len(cast("Sized", dataloader))
            if isinstance(X, (ArrayLike, ArrayLoader))
            else None
        )

        logger.info("Performing variational inference optimization")
        losses: list[npt.NDArray] = []
        for epoch in range(epochs):
            losses_epoch: list[npt.NDArray] = []
            pbar = tqdm(
                (item for item in dataloader),
                desc=f"Epoch {epoch + 1}/{epochs}",
                total=n_batches,
                disable=not progress,
                dynamic_ncols=True,
            )
            pending: Array | None = None
            for batch in pbar:
                fields = dict(batch)
                if missing := names - fields.keys():
                    msg = f"The data loader has no field named {min(missing)!r}."
                    raise ValueError(msg)
                _, loss = self.train_on_batch(
                    fields.pop(self.param_input),
                    fields.pop(self.param_output),
                    **fields,
                    **kwargs_extra,
                    rng_key=rng_subkey,
                )
                if pending is not None:
                    loss_batch = device_get(pending)
                    losses_epoch.append(loss_batch)
                    pbar.set_postfix(loss=f"{float(loss_batch):.4f}", refresh=False)
                pending = loss
            if pending is not None:
                losses_epoch.append(device_get(pending))
            if not losses_epoch:
                msg = (
                    f"The data loader yielded no batches in epoch {epoch + 1}; pass a "
                    "loader that can be iterated once per epoch."
                )
                raise ValueError(msg)
            losses.extend(losses_epoch)
            if progress:
                tqdm.write(
                    f"Epoch {epoch + 1}/{epochs} - "
                    f"Average loss: {float(np.mean(losses_epoch)):.4f}",
                )
        model_kwargs = (
            {self.param_input: X, self.param_output: y, **kwargs}
            if isinstance(X, ArrayLike)
            else _to_jax({**batch, **kwargs_extra})
        )
        self.vi_result = SVIRunResult(
            params=self.inference.get_params(self._vi_state),
            state=self._vi_state,
            losses=np.asarray(losses),
        )

        # Clear the previous fit first: the draw below rejects diverged parameters
        self._is_fitted = False
        self._posterior = None
        logger.info("Drawing posterior samples (num_samples=%d)", num_samples)
        rng_key, rng_subkey = random.split(rng_key)
        # Release the training copy before the draw; assign, not `del`, since
        # `epochs=0` binds none of these
        dataloader = pbar = batch = fields = None
        kwargs_extra = {}
        self._posterior = _sample_forward(
            self.inference.guide,
            rng_keys=random.split(rng_subkey, num=num_samples),
            return_sites=cast("KernelSpec", self._kernel_spec).sample_sites,
            samples=None,
            params=self._params(),
            intervention=None,
            model_kwargs=model_kwargs,
        )
        self._num_chains = 1
        self._num_samples = num_samples
        self._is_fitted = True

        return self

    def is_fitted(self) -> bool:
        """Return whether the model holds posterior samples."""
        return self._is_fitted

    def describe(self) -> dict[str, object]:
        """Describe the kernel and the posterior the model holds.

        ``param`` sites are not listed; their values after an SVI fit are in
        :attr:`~aimz.ImpactModel.vi_result`.

        Returns:
            A dict of plain Python values with the keys ``kernel`` (the kernel's name),
            ``arguments`` (its parameter names), ``param_input``, ``param_output``,
            ``inference`` (the class name, or ``None``), ``fitted``, ``num_chains``,
            ``num_samples``, ``card`` (the :class:`~aimz.CausalCard` as plain values,
            or ``None``), and ``sites``, which maps each site known from a trace or the
            posterior to:

            - ``kind``: ``"latent"``, ``"observed"`` (``factor`` terms included), or
              ``"deterministic"``.
            - ``distribution``: the name of the distribution it samples, or ``None``
              for a deterministic site or one no trace has recorded.
            - ``dims``: its dimension names after ``chain`` and ``draw``, or ``None``
              for the default ``<site>_dim_<i>`` names.
            - ``upstream`` and ``arguments``: the sample sites and the kernel's array
              arguments that its distribution, or a deterministic site's value, is
              computed from, through any deterministic sites, or ``None`` where no
              trace derived them. They follow the kernel's computation and name the
              input by its parameter, not by feature. Past a site that ``scan`` or
              ``cond`` records, they can list in its place everything that enters
              that ``scan`` or ``cond``, whether or not it feeds the site.
              ``arguments`` accumulate over the calls traced so far.
            - ``draw_shape``: the shape of one draw, for a site in the posterior.

        Examples:
            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> im = make_model().fit_on_batch(
            ...     X, y, trt=trt, num_steps=1000, progress=False
            ... )
            >>> sites = im.describe()["sites"]
            >>> sorted(sites)
            ['b', 'mu', 'sigma', 'tau', 'w', 'y']
            >>> sites["mu"]["kind"], sites["mu"]["upstream"], sites["mu"]["arguments"]
            ('deterministic', ['b', 'tau', 'w'], ['X', 'trt'])
        """
        spec = self._kernel_spec
        sample_sites = spec.sample_sites if spec else ()
        return_sites = spec.return_sites if spec else ()
        sites: dict[str, dict[str, object]] = {}
        for name in (*sample_sites, *return_sites):
            if name in sites:
                continue
            if name == self.param_output or name in self._observed_sites:
                kind = "observed"
            elif name in sample_sites:
                kind = "latent"
            else:
                kind = "deterministic"
            dims = self._dims.get(name)
            upstream = self._site_upstream.get(name)
            arguments = self._site_arguments.get(name)
            sites[name] = {
                "kind": kind,
                "distribution": self._site_dists.get(name),
                "dims": None if dims is None else list(dims),
                "upstream": None if upstream is None else sorted(upstream),
                "arguments": None if arguments is None else sorted(arguments),
            }
            if self._posterior is not None and name in self._posterior:
                sites[name]["draw_shape"] = [
                    int(n) for n in np.shape(self._posterior[name])[1:]
                ]

        return {
            "kernel": getattr(self.kernel, "__name__", type(self.kernel).__name__),
            "arguments": list(signature(self.kernel).parameters),
            "param_input": self.param_input,
            "param_output": self.param_output,
            "inference": None
            if self.inference is None
            else type(self.inference).__name__,
            "fitted": self._is_fitted,
            "num_chains": self._num_chains,
            "num_samples": self._num_samples,
            "sites": sites,
            "card": None if self._card is None else self._card.to_dict(),
        }

    def set_posterior_sample(
        self,
        posterior_sample: dict[str, Array],
        *,
        num_chains: int = 1,
    ) -> Self:
        """Set posterior samples drawn elsewhere, in place of a fit.

        The kernel is not traced here: until prior predictive sampling or a call with an
        array input traces it, a call with a data loader returns deterministic sites
        only if ``return_sites`` names them. If the kernel has ``param`` sites, also set
        :attr:`~aimz.ImpactModel.vi_result`, or the predictive methods use their initial
        values.

        Args:
            posterior_sample: Posterior samples by site name, with the draws along the
                leading axis of each array. A deterministic site is kept, but the
                kernel recomputes its values. An observed site other than the output is
                kept, and a call that omits its data takes the site's values from here
                instead of drawing them.
            num_chains: Number of chains the draws are stacked from, chain after
                chain; output trees split them along their ``chain`` dimension.

        Returns:
            The model instance, treated as fitted.

        Raises:
            ValueError: If ``posterior_sample`` is empty, has a 0-D value, values
                with different numbers of draws, or a ``chain`` or ``draw`` key.

        Warns:
            AimzWarning: If ``posterior_sample`` holds the output site, which is
                removed. Also if the kernel has been traced and ``posterior_sample``
                holds a site no trace records, such as a guide's ``_auto_latent``; on
                an untraced kernel, a predictive call that is the first to trace it
                warns instead.
            OutputWarning: If the kernel has been traced and one of its latent sites
                has no draws; the predictive methods draw it from its prior.

        Examples:
            >>> import numpy as np
            >>> from aimz.testing import make_model
            >>> rng = np.random.default_rng(0)
            >>> draws = {
            ...     "b": rng.normal(size=100),
            ...     "w": rng.normal(size=(100, 2)),
            ...     "tau": rng.normal(1.0, 0.1, size=100),
            ...     "sigma": np.ones(100),
            ... }
            >>> im = make_model().set_posterior_sample(draws)
            >>> im.is_fitted(), im.describe()["num_samples"]
            (True, 100)
        """
        if self.param_output in posterior_sample:
            posterior_sample = {
                k: v for k, v in posterior_sample.items() if k != self.param_output
            }
            msg = f"The output site {self.param_output!r} is removed."
            warn(msg, category=AimzWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)
        if reserved := sorted({"chain", "draw"}.intersection(posterior_sample)):
            msg = (
                f"The site name(s) {', '.join(map(repr, reserved))} are reserved for a "
                "dimension of the output trees. Rename the site(s)."
            )
            raise ValueError(msg)
        batch_ndims = 1
        posterior_sample = {
            name: sample
            if isinstance(sample, (Array, np.ndarray))
            else np.asarray(sample)
            for name, sample in posterior_sample.items()
        }
        for name, sample in posterior_sample.items():
            if sample.ndim < batch_ndims:
                msg = f"`posterior_sample[{name!r}]` must have at least 1 dimension."
                raise ValueError(msg)
        batch_shapes = {
            sample.shape[:batch_ndims] for sample in posterior_sample.values()
        }
        if not batch_shapes:
            msg = "`posterior_sample` cannot be empty."
            raise ValueError(msg)
        if len(batch_shapes) > 1:
            msg = (
                f"Inconsistent batch shapes found in `posterior_sample`: {batch_shapes}"
            )
            raise ValueError(msg)
        (num_samples,) = batch_shapes.pop()
        spec = self._kernel_spec
        if spec is not None and spec.traced:
            latent = self._fitted_sites - {*self._observed_sites, self.param_output}
            if missing := sorted(latent - posterior_sample.keys()):
                msg = (
                    "`posterior_sample` has no draws for the latent site(s) "
                    f"{', '.join(map(repr, missing))}; the predictive methods draw "
                    "them from the prior."
                )
                warn(
                    msg,
                    category=OutputWarning,
                    skip_file_prefixes=_SKIP_FILE_PREFIXES,
                )
            if foreign := sorted(
                posterior_sample.keys() - {*spec.sample_sites, *spec.return_sites},
            ):
                msg = (
                    f"`posterior_sample` holds site(s) {', '.join(map(repr, foreign))} "
                    "that no trace of the kernel records so far; leave out any it "
                    "never samples, since one as long as the number of observations "
                    "can still make a call rerun under `shard_axis='draw'`."
                )
                warn(msg, category=AimzWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)
        # Release the placement of the posterior this call replaces
        self._streamer.place_posterior(None, sharding=None)
        self._posterior = posterior_sample
        self._num_samples = num_samples
        self._num_chains = num_chains
        if self._kernel_spec is None or not self._kernel_spec.traced:
            self._kernel_spec = KernelSpec(
                traced=False,
                sample_sites=tuple(self._posterior.keys()),
                return_sites=(self.param_output,),
                output_observed=False,
            )
        self._is_fitted = True

        return self

    def predict_on_batch(
        self,
        X: ArrayLike,
        *,
        intervention: dict | None = None,
        condition: dict | None = None,
        rng_key: Array | None = None,
        in_sample: bool = True,
        return_sites: str | Iterable[str] | None = None,
        return_datatree: bool = True,
        **kwargs: object,
    ) -> xr.DataTree | dict[str, npt.NDArray]:
        """Predict the output from the fitted model in one in-memory batch.

        Suited to small inputs, to posterior samples that cannot stream, and to calls
        that should write no files.

        Args:
            X: Input array with observations on the leading axis.
            intervention: Replacement values by sample site name, applied while
                sampling.
            condition: Values by sample site name that the sites take, and return,
                while sampling, such as the observed history an autoregressive kernel
                reads. A site the posterior holds keeps its posterior draws.
            rng_key: A pseudo-random number generator key, split from an internal key by
                default.
            in_sample: Whether to store the samples in the ``posterior_predictive``
                group instead of ``predictions``.
            return_sites: Names of the sites to return; by default the output and the
                deterministic sites.
            return_datatree: Whether to return an :external:class:`~xarray.DataTree`
                instead of a :class:`dict`.
            **kwargs: Additional arguments passed to the model; must hold arrays or
                hashable values.

        Returns:
            Posterior predictive samples. A tree also holds the posterior samples, if
            any; a dictionary holds only the returned sites.

        Raises:
            NotFittedError: If the model is not fitted.
            KernelValidationError: If a traced site name contains ``/``, a sample or
                deterministic site is named ``chain`` or ``draw``, or the output site
                is missing or neither a sample nor a deterministic site.
            TypeError: If :attr:`~aimz.ImpactModel.param_input` or
                :attr:`~aimz.ImpactModel.param_output` is passed as an argument, or
                ``condition`` is not a mapping.
            ValueError: If ``X`` is 0-D, ``intervention`` or ``condition`` names a site
                that is not a sample site of the kernel, or a posterior site not
                intervened on does not fit the observations evaluated.

        Warns:
            AimzWarning: If the call is the first to trace the kernel and the posterior
                holds a site the trace does not record.
            OutputWarning: If the draws may not be what the call asked for: an
                intervention that cannot reach the output, a return site that is
                intervened on, a requested one that is missing, a conditioned site
                the posterior already holds, an output without one value per
                observation, or dimension names falling back to defaults.

        See Also:
            :meth:`~aimz.ImpactModel.predict` for the streaming, sharded counterpart.

        Examples:
            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> im = make_model().fit_on_batch(
            ...     X, y, trt=trt, num_steps=1000, progress=False
            ... )
            >>> dt = im.predict_on_batch(X, trt=trt)
            >>> sorted(dt.posterior_predictive.data_vars)
            ['mu', 'y']
            >>> dict(dt.posterior_predictive.sizes)
            {'chain': 1, 'draw': 1000, 'obs': 500}
        """
        _check_is_fitted(self)
        X = cast("Array", _validate_X_y_to_jax(X))

        args_bound = _to_jax(self._bind_kernel_args(X, kwargs=kwargs))
        # The checks and the output's sites and names follow a trace with the call's
        # own arguments
        spec = self._call_spec(args_bound)
        _validate_intervention(intervention, kernel_spec=spec)
        _validate_condition(
            condition,
            kernel_spec=spec,
            fixed=(self._posterior or {}).keys(),
        )
        parents, upstream = self._relations.get(
            _partition(args_bound)[1],
            (self._site_parents, self._site_upstream),
        )
        _warn_unreachable_intervention(
            intervention,
            output=self.param_output,
            parents=parents,
            upstream=upstream,
            fixed=(self._posterior or {}).keys() | (condition or {}).keys(),
        )

        if rng_key is None:
            with _KEY_LOCK:
                self._rng_key, rng_key = random.split(self._rng_key)

        sites = _coerce_return_sites(
            return_sites,
            intervention=intervention,
            spec=spec or self._kernel_spec,
        )
        samples = device_get(
            _sample_forward(
                self.kernel,
                rng_keys=random.split(rng_key, num=self._num_samples),
                return_sites=sites,
                samples=self._streamer.place_posterior(
                    self.posterior,
                    sharding=None,
                    # Recomputed sites go without their rows, unless the call's own
                    # trace failed
                    unread=self._recomputed_sites()
                    if self._specs.get(_partition(args_bound)[1])
                    else frozenset(),
                ),
                params={**self._params(), **_to_jax(condition or {})},
                intervention=_to_jax(intervention or {}),
                model_kwargs=args_bound,
            ),
        )
        if return_sites is not None:
            _warn_missing_return_sites(sites, returned=samples)
        out = samples.get(self.param_output)
        if out is not None and np.shape(out)[1:2] != (len(X),):
            msg = (
                f"The output site {self.param_output!r} does not have one value per "
                "observation of the input."
            )
            warn(msg, category=OutputWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)

        if not return_datatree:
            return samples

        return _build_datatree(
            samples,
            group="posterior_predictive" if in_sample else "predictions",
            posterior=self.posterior,
            num_chains=self._num_chains,
            dims=self._dims,
            attrs=_draw_attrs(rng_key),
        )

    def predict(
        self,
        X: ArrayLike | ArrayLoader | Iterable[Mapping[str, Array | np.ndarray]],
        *,
        intervention: dict | None = None,
        condition: dict | None = None,
        rng_key: Array | None = None,
        in_sample: bool = True,
        return_sites: str | Iterable[str] | None = None,
        shard_axis: Literal["obs", "draw"] = "obs",
        batch_size: int | None = None,
        store: Literal["persistent", "memory"] = "persistent",
        output_dir: str | Path | None = None,
        progress: bool = True,
        **kwargs: object,
    ) -> xr.DataTree:
        """Predict the output from the fitted model.

        Args:
            X: Input array with observations on the leading axis, or a data loader
                yielding batch mappings keyed by kernel parameter names.
            intervention: Replacement values by sample site name, applied while
                sampling.
            condition: Values by sample site name that the sites take, and return,
                while sampling, such as the observed history an autoregressive kernel
                reads. A site the posterior holds keeps its posterior draws. Values are
                passed whole to every batch, not split with the observations.
            rng_key: A pseudo-random number generator key, split from an internal key by
                default.
            in_sample: Whether to store the samples in the ``posterior_predictive``
                group instead of ``predictions``.
            return_sites: Names of the sites to return; by default the output and the
                deterministic sites.
            shard_axis: ``"obs"`` shards the input across devices and replicates the
                posterior; ``"draw"`` shards the posterior and replicates the input,
                which must then be an array. A kernel that computes across observations
                with array operations, such as a lag, needs ``"draw"``.
            batch_size: Observations per batch under ``"obs"``, draws per batch under
                ``"draw"``, and the chunk size of the stored results. Chosen
                automatically if ``None``; ignored for a data loader.
            store: ``"persistent"`` streams the batches to a Zarr store under
                ``output_dir`` and returns a lazy tree recording its ``artifact_path``;
                ``"memory"`` keeps the batches in host memory.
            output_dir: Directory for the Zarr store, created if needed; each call
                writes its own subdirectory. By default a temporary directory of the
                model, removed by :meth:`~aimz.ImpactModel.cleanup`,
                :meth:`~aimz.ImpactModel.cleanup_models`, or garbage collection.
            progress: Whether to display a progress bar.
            **kwargs: Additional arguments passed to the model. Arrays aligned with
                ``X`` are batched with it; other values are passed whole, arrays
                traced and the rest static.

        Returns:
            Posterior predictive samples, with the posterior samples, if any.

        Raises:
            NotFittedError: If the model is not fitted.
            KernelValidationError: If a traced site name contains ``/``, a sample or
                deterministic site is named ``chain`` or ``draw``, or the output site
                is missing or neither a sample nor a deterministic site.
            TypeError: If :attr:`~aimz.ImpactModel.param_input` or
                :attr:`~aimz.ImpactModel.param_output` is passed as an argument,
                ``shard_axis="draw"`` is used with a data loader ``X``, or
                ``condition`` is not a mapping.
            ValueError: If ``shard_axis``, ``batch_size``, ``store``, or
                ``output_dir`` is invalid, ``X`` is 0-D or empty, ``intervention`` or
                ``condition`` names a site that is not a sample site of the kernel, or
                a posterior site not intervened on does not fit the observations
                evaluated.
            NotImplementedError: If the input cannot rerun under ``shard_axis="draw"``
                (a data loader, or an array larger than a subsampling plate) and a
                return site lacks a matching observation axis (unless an intervened or
                fixed-size-kernel global site happens to match the per-device batch).

        Warns:
            AimzWarning: If the call is the first to trace the kernel and the posterior
                holds a site the trace does not record.
            OutputWarning: If the draws may not be what the call asked for: an
                intervention that cannot reach the output, a return site that is
                intervened on, a requested one that is missing, a conditioned site
                the posterior already holds, an output without one value per
                observation of an array input (rerunning under ``shard_axis="draw"``),
                dimension names falling back to defaults, a shuffling multi-batch
                :class:`~aimz.utils.data.ArrayLoader`, or, once traced, data loader
                batches that split a kernel computing across observations.
            PerformanceWarning: If ``shard_axis="obs"`` cannot split an array input
                (as for cross-observation sites, global return sites or drawn global
                sites missing from the posterior, observation-sized posterior sites,
                or per-observation ``condition`` values; rerunning under
                ``shard_axis="draw"``), ``batch_size`` (or a multi-batch
                :class:`~aimz.utils.data.ArrayLoader`) is not divisible by the device
                count under ``shard_axis="obs"``, or ``store="memory"`` exceeds
                available host memory.

        See Also:
            :meth:`~aimz.ImpactModel.predict_on_batch` for a single-batch, in-memory
            alternative.

        Examples:
            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> im = make_model().fit_on_batch(
            ...     X, y, trt=trt, num_steps=1000, progress=False
            ... )
            >>> dt = im.predict(X, trt=trt, store="memory", progress=False)
            >>> sorted(dt.posterior_predictive.data_vars)
            ['mu', 'y']
            >>> dict(dt.posterior_predictive.sizes)
            {'chain': 1, 'draw': 1000, 'obs': 500}
        """
        _check_is_fitted(self)
        _validate_shard_axis(shard_axis, X=X)
        _validate_batch_size(batch_size, X=X)
        _validate_store(store, output_dir=output_dir)
        _validate_aligned_inputs(X, y=None)

        # Checks and planning use a trace with the call's own arguments; a data loader
        # has none before its batches, so it uses the sites of every trace so far
        spec = self._kernel_spec
        parents, upstream = self._site_parents, self._site_upstream
        if isinstance(X, ArrayLike):
            args_bound = self._bind_kernel_args(X, kwargs=kwargs)
            spec = self._call_spec(args_bound)
            parents, upstream = self._relations.get(
                _partition(args_bound)[1],
                (parents, upstream),
            )
        _validate_intervention(intervention, kernel_spec=spec)
        _validate_condition(
            condition,
            kernel_spec=spec,
            fixed=(self._posterior or {}).keys(),
        )
        _warn_unreachable_intervention(
            intervention,
            output=self.param_output,
            parents=parents,
            upstream=upstream,
            fixed=(self._posterior or {}).keys() | (condition or {}).keys(),
        )

        requested = return_sites is not None
        return_sites = _coerce_return_sites(
            return_sites,
            intervention=intervention,
            spec=spec or self._kernel_spec,
        )
        # The sites that prediction may draw, as neither the posterior nor the call sets
        # them
        drawn_sites = {*cast("KernelSpec", spec).sample_sites} - {
            self.param_output,
            *(self._posterior or {}),
            *(condition or {}),
            *(intervention or {}),
        }
        shard_axis, batch_size = _plan_execution(
            X,
            shard_axis=shard_axis,
            batch_size=batch_size,
            num_samples=self._num_samples,
            nbytes=_output_nbytes(self._site_sizes, return_sites),
            posterior=self.posterior,
            return_sites=return_sites,
            kwargs=kwargs,
            intervention=intervention,
            condition=condition,
            kernel=self.kernel,
            rng_key=self.rng_key,
            param_input=self.param_input,
            param_output=self.param_output,
            kernel_spec=self._kernel_spec,
            coupled_sites=self._coupled_sites,
            observed_sites=self._observed_sites,
            num_devices=self._num_devices,
            plan_cache=self._plan_cache,
            drawn_sites=drawn_sites,
        )

        if rng_key is None:
            with _KEY_LOCK:
                self._rng_key, rng_key = random.split(self._rng_key)

        group = "posterior_predictive" if in_sample else "predictions"

        return self._stream_to_datatree(
            lambda artifact_path: self._streamer.write_predictive(
                _WriteRequest(
                    shard_axis,
                    X=X,
                    return_sites=return_sites,
                    num_samples=self._num_samples,
                    batch_size=batch_size,
                    artifact_path=artifact_path,
                    progress=progress,
                    kwargs=kwargs,
                    dims=self._dims,
                ),
                kernel=self.kernel,
                rng_key=rng_key,
                group=group,
                posterior=self.posterior,
                params={**self._params(), **_to_jax(condition or {})},
                intervention=intervention,
                unread=self._recomputed_sites(),
            ),
            store=store,
            output_dir=output_dir,
            group=group,
            attrs=_draw_attrs(
                rng_key,
                X=X,
                shard_axis=shard_axis,
                batch_size=batch_size,
                num_devices=self._num_devices,
            ),
            requested=return_sites if requested else (),
        )

    def estimate_effect(
        self,
        output_baseline: xr.DataTree | None = None,
        output_intervention: xr.DataTree | None = None,
        args_baseline: dict | None = None,
        args_intervention: dict | None = None,
        *,
        on_batch: bool = False,
    ) -> xr.DataTree:
        """Estimate the effect of an intervention.

        The effect is intervention minus baseline, draw by draw, for every site of the
        predictive group the scenarios share. Scenarios computed here share one key
        unless either sets ``rng_key``. For a precomputed output, pass the same
        ``rng_key``, sharding, and batching to both calls: unpaired draws make the
        effect's intervals too wide. Outputs of
        :meth:`~aimz.ImpactModel.sample_prior_predictive` give the effect under the
        prior, also for an unfitted model. Scenarios computed from ``args_baseline``
        or ``args_intervention`` run :meth:`~aimz.ImpactModel.predict` (or
        :meth:`~aimz.ImpactModel.predict_on_batch` when ``on_batch=True``) and may
        raise any error or emit any warning documented there.

        Args:
            output_baseline: Precomputed output of the baseline scenario.
            output_intervention: Precomputed output of the intervention scenario.
            args_baseline: Arguments of the prediction method for the baseline, used
                when ``output_baseline`` is not given. The input goes under ``X``,
                whatever the kernel calls it.
            args_intervention: Arguments of the prediction method for the
                intervention, as for the baseline, used when ``output_intervention``
                is not given.
            on_batch: Whether to compute the scenarios with
                :meth:`~aimz.ImpactModel.predict_on_batch` instead of
                :meth:`~aimz.ImpactModel.predict`.

        Returns:
            The effect, with the posterior samples unless it is under the prior. The
            ``artifact_path_baseline`` and ``artifact_path_intervention`` attributes
            record the stores of scenarios streamed to disk.

        Raises:
            NotFittedError: If the model is not fitted and an output is not given.
            KernelValidationError: If a traced scenario site name contains ``/``, a
                sample or deterministic site is named ``chain`` or ``draw``, or the
                output site is missing or neither a sample nor a deterministic site.
            TypeError: If a ``condition`` in ``args_baseline`` or
                ``args_intervention`` is not a mapping.
            ValueError: If a scenario has neither an output nor arguments, an
                ``intervention`` or ``condition`` in its arguments names a site that is
                not a sample site of the kernel, a posterior site not intervened on
                does not fit the observations a scenario evaluates, or the scenarios
                share no predictive group or no site in it.

        Warns:
            OutputWarning: If the scenarios differ in dimension sizes, coordinate
                labels, a site's dimension names, or posterior samples, or if the
                output, or any site under the prior, was not drawn in both with the
                same key, sharding, and batching. Under the posterior, a deterministic
                site computed from a site drawn anew, such as an observed site whose
                data are not passed, is then unpaired too, but is not checked.

        Examples:
            >>> import numpy as np
            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> im = make_model().fit_on_batch(
            ...     X, y, trt=trt, num_steps=1000, progress=False
            ... )
            >>> options = {"return_sites": "mu", "store": "memory", "progress": False}
            >>> effect = im.estimate_effect(
            ...     args_baseline={"X": X, "trt": np.zeros_like(trt), **options},
            ...     args_intervention={"X": X, "trt": np.ones_like(trt), **options},
            ... )
            >>> ate = effect.posterior_predictive["mu"].mean("obs")
            >>> ate.dims
            ('chain', 'draw')
            >>> bool(abs(ate.mean() - 1.0) < 0.3)  # the true effect is 1
            True
        """
        if output_baseline is None or output_intervention is None:
            _check_is_fitted(self)
        _predict = cast(
            "Callable[..., xr.DataTree]",
            self.predict_on_batch if on_batch else self.predict,
        )
        named = {
            name
            for name, p in signature(_predict).parameters.items()
            if p.kind is not p.VAR_KEYWORD
        }
        for output, args in (
            (output_baseline, args_baseline),
            (output_intervention, args_intervention),
        ):
            if output is None and args is not None:
                # As in its own call, a scenario with an array input is checked
                # against a trace with its arguments
                spec = (
                    self._call_spec(
                        self._bind_kernel_args(
                            args["X"],
                            kwargs={k: v for k, v in args.items() if k not in named},
                        ),
                    )
                    if isinstance(args.get("X"), ArrayLike)
                    else self._kernel_spec
                )
                _validate_intervention(args.get("intervention"), kernel_spec=spec)
                # Its own call warns for conditioned sites the posterior holds
                _validate_condition(
                    args.get("condition"),
                    kernel_spec=spec,
                    fixed=frozenset(),
                )

        if output_baseline is None and args_baseline is None:
            msg = "Either `output_baseline` or `args_baseline` must be provided."
            raise ValueError(msg)
        if output_intervention is None and args_intervention is None:
            msg = (
                "Either `output_intervention` or `args_intervention` must be provided."
            )
            raise ValueError(msg)

        overrides = {"return_datatree": True} if on_batch else {}

        # Scenarios computed here share one key, so their draws are paired
        if (
            output_baseline is None
            and output_intervention is None
            and args_baseline is not None
            and args_intervention is not None
            and args_baseline.get("rng_key") is None
            and args_intervention.get("rng_key") is None
        ):
            with _KEY_LOCK:
                self._rng_key, rng_key = random.split(self._rng_key)
            args_baseline = {**args_baseline, "rng_key": rng_key}
            args_intervention = {**args_intervention, "rng_key": rng_key}

        dt_baseline = (
            output_baseline
            if output_baseline is not None
            else _predict(**{**cast("dict", args_baseline), **overrides})
        )
        dt_intervention = (
            output_intervention
            if output_intervention is not None
            else _predict(**{**cast("dict", args_intervention), **overrides})
        )

        try:
            group = _validate_group(dt_baseline, dt_intervention=dt_intervention)
        except BaseException:
            for output, tree in (
                (output_baseline, dt_baseline),
                (output_intervention, dt_intervention),
            ):
                if output is None and "artifact_path" in tree.attrs:
                    rmtree(tree.attrs["artifact_path"], ignore_errors=True)
            raise
        # A scenario whose sites `obs` cannot split reruns under `draw`. The other, if
        # computed here with the same key and an array input, follows it to keep the
        # draws paired, and its first output is removed.
        axes = (
            dt_baseline[group].attrs.get("shard_axis"),
            dt_intervention[group].attrs.get("shard_axis"),
        )
        same_key = np.array_equal(
            np.asarray(dt_baseline[group].attrs.get("rng_key")),
            np.asarray(dt_intervention[group].attrs.get("rng_key")),
        )
        rerun = {"shard_axis": "draw", "batch_size": None}
        stale = None
        if (
            same_key
            and axes == ("obs", "draw")
            and output_baseline is None
            and isinstance(cast("dict", args_baseline)["X"], ArrayLike)
        ):
            stale = dt_baseline
            dt_baseline = _predict(**{**cast("dict", args_baseline), **rerun})
        elif (
            same_key
            and axes == ("draw", "obs")
            and output_intervention is None
            and isinstance(cast("dict", args_intervention)["X"], ArrayLike)
        ):
            stale = dt_intervention
            dt_intervention = _predict(**{**cast("dict", args_intervention), **rerun})
        if stale is not None and "artifact_path" in stale.attrs:
            rmtree(stale.attrs["artifact_path"], ignore_errors=True)

        # A site with other dimension names in each scenario (as when a default name
        # skips a site only one returns) takes the intervention's names, or new
        # defaults where the baseline uses them, so its effect aligns, not broadcasts
        baseline = dt_baseline[group].to_dataset()
        intervention = dt_intervention[group].to_dataset()
        if renamed := sorted(
            str(site)
            for site in baseline.data_vars.keys() & intervention.data_vars.keys()
            if baseline[site].ndim == intervention[site].ndim
            and set(baseline[site].dims) != set(intervention[site].dims)
        ):
            taken = {
                str(name)
                for ds in (baseline, intervention)
                for name in (*ds.variables, *ds.dims)
            }
            used = {str(name) for name in (*baseline.variables, *baseline.dims)}
            arrays_baseline, arrays_intervention = {}, {}
            for site in renamed:
                names_baseline, names_intervention = {}, {}
                for old, new in zip(
                    [d for d in baseline[site].dims if d not in {"chain", "draw"}],
                    [d for d in intervention[site].dims if d not in {"chain", "draw"}],
                    strict=True,
                ):
                    if old == new:
                        continue
                    if new in used:
                        names_intervention[new] = next(
                            name
                            for i in count()
                            if (name := f"{site}_dim_{i}") not in taken
                        )
                        taken.add(names_intervention[new])
                    names_baseline[old] = names_intervention.get(new, new)
                    used.add(names_baseline[old])
                arrays_baseline[site] = baseline[site].rename(names_baseline)
                arrays_intervention[site] = intervention[site].rename(
                    names_intervention
                )
            baseline = baseline.drop_vars(list(arrays_baseline)).assign(arrays_baseline)
            intervention = intervention.drop_vars(list(arrays_intervention)).assign(
                arrays_intervention,
            )
            # A coordinate on a dimension no site uses any more would clash with a site
            # of its name
            baseline, intervention = (
                ds.drop_vars(
                    [
                        name
                        for name in ds.coords
                        if not set(ds.variables[name].dims) <= dims
                    ],
                )
                for ds, dims in (
                    (
                        ds,
                        {d for name in ds.data_vars for d in ds.variables[name].dims},
                    )
                    for ds in (baseline, intervention)
                )
            )
            msg = (
                f"The site(s) {', '.join(map(repr, renamed))} have different dimension "
                "names in the two scenarios, so their effects take the names of the "
                "intervention, or new default names where the baseline uses those."
            )
            warn(msg, category=OutputWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)
        out = xr.DataTree(name="root")
        out[group] = intervention - baseline
        # The key and the batching decide the draws of sites sampled anew; the check
        # covers every site under the prior, else the output
        attrs_baseline = dt_baseline[group].attrs
        attrs_intervention = dt_intervention[group].attrs
        unmatched = [
            name
            for name in ("rng_key", "shard_axis", "num_devices", "batch_size")
            if not np.array_equal(
                np.asarray(attrs_baseline.get(name)),
                np.asarray(attrs_intervention.get(name)),
            )
        ]
        unpaired = [
            site
            for site in out[group].data_vars
            if group == "prior_predictive" or site == self.param_output
        ]
        if (
            "rng_key" in attrs_baseline
            and "rng_key" in attrs_intervention
            and unmatched
            and unpaired
        ):
            msg = (
                f"Baseline and intervention differ in "
                f"{', '.join(map(repr, unmatched))}; their draws of "
                f"{', '.join(map(repr, unpaired))} in group {group!r} are not paired."
            )
            warn(msg, category=OutputWarning, skip_file_prefixes=_SKIP_FILE_PREFIXES)
        if self.posterior and group != "prior_predictive":
            out["posterior"] = _dict_to_datatree(
                self.posterior,
                num_chains=self._num_chains,
                dims=self._dims,
            )
        out.attrs.update(
            {
                f"artifact_path_{suffix}": path
                for suffix, tree in (
                    ("baseline", dt_baseline),
                    ("intervention", dt_intervention),
                )
                if (path := tree.attrs.get("artifact_path")) is not None
            },
        )

        return out

    def build_scenario(
        self,
        args: Mapping[str, object],
        changes: Mapping[str, object],
        *,
        observations: ArrayLike | None = None,
    ) -> dict[str, object]:
        """Build a scenario from another by editing its inputs by name.

        A scenario is an argument dictionary of
        :meth:`~aimz.ImpactModel.estimate_effect`: the input under ``X``, the kernel's
        keyword arguments, and any ``intervention`` and ``condition``. Names follow the
        card, so a treatment recorded in several features changes in all of them.
        Edited inputs come back as copies and every other entry as given. Nothing is
        predicted, and a change need not be a treatment;
        :meth:`~aimz.ImpactModel.check_scenario` compares the two scenarios.

        Args:
            args: Arguments of the baseline scenario, with an array under ``X``.
            changes: The new values by name: a treatment of the card, which edits
                every input it spans, a feature by its declared name (``X[i]`` if none
                are declared), ``X`` itself, or a keyword array. A value is cast to the
                input's data type and broadcast to its shape; a callable receives the
                current values and returns the new ones.
            observations: The observations to change, as a boolean mask or integer
                indices along the leading axis; the others keep their baseline values.
                By default all.

        Returns:
            The intervention scenario, with the keys of ``args``.

        Raises:
            TypeError: If ``args`` holds no array under ``X``, as with a data loader,
                or a callable in ``changes`` returns ``None``.
            ValueError: If the card's feature count differs from the input's; a name
                in ``changes`` is neither a treatment nor an editable input, or a
                treatment spans a name that is not one (such as a sample site, which
                ``intervention`` sets); a value does not broadcast to the input's
                shape; or ``observations`` does not fit the observations or is given
                for an input without one value per observation.

        Examples:
            >>> from aimz import CausalCard
            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> im = make_model(card=CausalCard(treatments=["trt"]))
            >>> baseline = {"X": X, "trt": trt}
            >>> treated = im.build_scenario(baseline, {"trt": 1.0})
            >>> bool((treated["trt"] == 1).all()), bool((baseline["trt"] == 0).any())
            (True, True)
            >>> treated["X"] is X
            True
        """
        own = {
            name
            for method in (self.predict, self.predict_on_batch)
            for name, p in signature(method).parameters.items()
            if p.kind is not p.VAR_KEYWORD
        }

        return _build_scenario(
            args,
            changes,
            observations=observations,
            card=self._card,
            kernel_spec=self._kernel_spec,
            own=own,
        )

    def check_scenario(
        self,
        args_baseline: Mapping[str, object],
        args_intervention: Mapping[str, object],
        *,
        by: Mapping[str, ArrayLike] | None = None,
        pattern: Iterable[str] | Mapping[str, Iterable[str]] | None = None,
        absent: Mapping[str, object] | None = None,
    ) -> dict[str, object]:
        """Compare two scenarios against the declared causal scope and the data.

        Scenarios are argument dictionaries of
        :meth:`~aimz.ImpactModel.estimate_effect`, as
        :meth:`~aimz.ImpactModel.build_scenario` makes them. Nothing is predicted: the
        inputs are compared observation by observation, and the changed observations
        against the baseline's. The values returned are facts, not verdicts; nothing
        here establishes that a contrast is causal.

        Args:
            args_baseline: Arguments of the baseline scenario, with an array under
                ``X``.
            args_intervention: Arguments of the intervention scenario, over the same
                observations.
            by: Label arrays an effect will be grouped by, keyed by name. Only the
                names are read.
            pattern: The inputs whose presence pattern ``support`` is computed over:
                names (each forming its own group) or a mapping from group names to
                the input names each combines. Defaults to one group per card
                treatment over the per-observation scalar inputs it spans (``X``
                standing for its features), or, if no card treatments apply, one group
                per changed per-observation scalar input. Combine related inputs (such
                as multi-column treatment features) into one group, since a wide
                pattern makes ``support`` small.
            absent: The value that counts as absent, by input name, for inputs whose
                zero moved in preprocessing; zero for the others. Values compare
                exactly (a Python float or a float64 in the input's precision), so
                give each as the input holds it.

        Returns:
            A dictionary with the keys below.

            - ``n_obs``: the number of observations compared.
            - ``changed``: for each input that differs, the share of observations
              whose value differs. Inputs are ``X`` or its features (by declared name
              or ``X[i]``), keyword arguments, and ``intervention`` or ``condition``
              sites. An entry given in one scenario only has share one (set it in
              both to compare it by observation), as does a differing entry without
              one value per observation; either marks every observation changed.
            - ``obs_changed``: the share of observations where anything differs.
            - ``undeclared``: the changed names no treatment of the card spans; empty
              when the card declares none.
            - ``extrapolation``: for each changed numeric input with one value per
              observation, the share of its changed observations whose new value lies
              outside the baseline's range.
            - ``pattern``: the groups of the presence pattern.
            - ``support``: the share of changed observations whose new presence
              pattern occurs among the baseline's observations; ``None`` when nothing
              changed or no pattern applies. A changed input without one value per
              observation is in no group, so ``support`` says nothing about it.
            - ``post_treatment``: the names in ``by`` the card declares
              post-treatment.

            When multiple scenario entries share a name (for example, a keyword
            argument and a sample site), the name counts as changed wherever any of
            them differs. For ``extrapolation``, ``pattern``, and ``support``, a
            single per-observation entry represents that name, chosen by highest
            precedence in the order ``feature < keyword argument < condition <
            intervention`` (preferring entries that differ over unchanged ones, with
            ``extrapolation`` evaluated on the observations where that representative
            differs). A higher-precedence entry that changes as a whole (such as a
            scalar ``intervention``) supersedes lower-precedence keyword or site
            entries (though not a feature), leaving the name without per-observation
            values if none remain.

        Raises:
            TypeError: If a scenario holds no array under ``X``, as with a data loader.
            ValueError: If the two inputs differ in shape, the card's feature count
                differs from the input's, or ``pattern`` or ``absent`` names an input
                without one value per observation in both scenarios.

        Warns:
            ScopeWarning: If the card declares treatments and an undeclared input
                changed, or ``by`` names a variable the card declares post-treatment.

        Examples:
            >>> from aimz import CausalCard
            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> im = make_model(card=CausalCard(treatments=["trt"]))
            >>> baseline = {"X": X, "trt": trt}
            >>> treated = im.build_scenario(baseline, {"trt": 1.0})
            >>> report = im.check_scenario(baseline, treated)
            >>> sorted(report)
            ['changed', 'extrapolation', 'n_obs', 'obs_changed', 'pattern',
             'post_treatment', 'support', 'undeclared']
            >>> list(report["changed"]), report["undeclared"], report["pattern"]
            (['trt'], [], {'trt': ['trt']})
            >>> report["extrapolation"], report["support"]
            ({'trt': 0.0}, 1.0)
        """
        own = {
            name
            for method in (self.predict, self.predict_on_batch)
            for name, p in signature(method).parameters.items()
            if p.kind is not p.VAR_KEYWORD
        }

        return _check_scenario(
            args_baseline,
            args_intervention,
            by=by,
            pattern=pattern,
            absent=absent,
            card=self._card,
            own=own,
        )

    def log_likelihood(
        self,
        X: ArrayLike | ArrayLoader | Iterable[Mapping[str, Array | np.ndarray]],
        y: ArrayLike | None = None,
        *,
        shard_axis: Literal["obs", "draw"] = "obs",
        batch_size: int | None = None,
        store: Literal["persistent", "memory"] = "persistent",
        output_dir: str | Path | None = None,
        progress: bool = True,
        **kwargs: object,
    ) -> xr.DataTree:
        """Compute the log-likelihood of the output site under the fitted model.

        Other observed sites and ``factor`` terms of the kernel are not scored.

        Args:
            X: Input array with observations on the leading axis, or a data loader
                yielding batch mappings keyed by kernel parameter names, including the
                observed output.
            y: Output array with observations on the leading axis. Must be ``None``
                if ``X`` is a data loader.
            shard_axis: ``"obs"`` shards the input across devices and replicates the
                posterior; ``"draw"`` shards the posterior and replicates the input,
                which must then be an array. A kernel that computes across observations
                with array operations, such as a lag, needs ``"draw"``. Without
                posterior samples, ``"obs"`` is used.
            batch_size: Observations per batch under ``"obs"``, draws per batch under
                ``"draw"``, and the chunk size of the stored results. Chosen
                automatically if ``None``; ignored for a data loader.
            store: ``"persistent"`` streams the batches to a Zarr store under
                ``output_dir`` and returns a lazy tree recording its ``artifact_path``;
                ``"memory"`` keeps the batches in host memory.
            output_dir: Directory for the Zarr store, created if needed; each call
                writes its own subdirectory. By default a temporary directory of the
                model, removed by :meth:`~aimz.ImpactModel.cleanup`,
                :meth:`~aimz.ImpactModel.cleanup_models`, or garbage collection.
            progress: Whether to display a progress bar.
            **kwargs: Additional arguments passed to the model. Arrays aligned with
                ``X`` are batched with it; other values are passed whole, arrays
                traced and the rest static.

        Returns:
            The log-likelihood in the ``log_likelihood`` group, one value per draw and
            observation, or per draw for an output drawn as one event over the
            observations; with the posterior samples, if any.

        Raises:
            NotFittedError: If the model is not fitted.
            KernelValidationError: If, on an untraced model with an array ``X``, a
                traced site name contains ``/``, a sample or deterministic site is
                named ``chain`` or ``draw``, or the output site is missing or not an
                observed sample site.
            TypeError: If :attr:`~aimz.ImpactModel.param_input` or
                :attr:`~aimz.ImpactModel.param_output` is passed as an argument, or
                ``shard_axis="draw"`` or ``y`` is passed with a data loader ``X``.
            ValueError: If ``shard_axis``, ``batch_size``, ``store``, or
                ``output_dir`` is invalid, ``X`` is 0-D or empty, ``y`` is missing for
                an array ``X`` or does not share its leading-axis size, a data loader's
                batches lack the output field, or a posterior site does not fit the
                observations evaluated.
            NotImplementedError: If, under ``shard_axis="obs"``, the axis-1 size of the
                output's log-likelihood differs from a device's batch.

        Warns:
            OutputWarning: If a shuffling multi-batch
                :class:`~aimz.utils.data.ArrayLoader` is passed, dimension names fall
                back to defaults, or, once traced, data loader batches split a kernel
                computing across observations.
            PerformanceWarning: If ``shard_axis="obs"`` cannot split an array input
                (as for cross-observation sites or observation-sized posterior sites;
                rerunning under ``shard_axis="draw"``), ``batch_size`` (or a
                multi-batch :class:`~aimz.utils.data.ArrayLoader`) is not divisible by
                the device count under ``shard_axis="obs"``, or ``store="memory"``
                exceeds available host memory.

        Examples:
            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> im = make_model().fit_on_batch(
            ...     X, y, trt=trt, num_steps=1000, progress=False
            ... )
            >>> ll = im.log_likelihood(X, y, trt=trt, store="memory", progress=False)
            >>> ll.log_likelihood["y"].dims
            ('chain', 'draw', 'obs')
        """
        _check_is_fitted(self)
        _validate_shard_axis(shard_axis, X=X)
        _validate_batch_size(batch_size, X=X)
        _validate_store(store, output_dir=output_dir)
        _group_kwargs(kwargs, forbid=(self.param_input, self.param_output))
        _validate_aligned_inputs(X, y=y)
        if y is None and isinstance(X, ArrayLike):
            msg = (
                "`y` is required for `log_likelihood()` when `X` is array-like. "
                "Provide `y`, or give `X` as a data loader that carries it."
            )
            raise ValueError(msg)
        # Planning needs the sites of a traced kernel; a posterior set on a new model
        # leaves it untraced. A kernel that fails on all the rows at once but runs on
        # its batches (a subsampling plate smaller than the input) plans untraced.
        if isinstance(X, ArrayLike) and not (
            self._kernel_spec and self._kernel_spec.traced
        ):
            try:
                self._build_kernel_spec(
                    signature(self.kernel)
                    .bind(**{self.param_input: X, self.param_output: y, **kwargs})
                    .arguments,
                    with_output=True,
                )
            except Exception as e:
                # A rule the kernel breaks, or a warning raised as an error, surfaces
                if isinstance(e, (KernelValidationError, AimzWarning)):
                    raise

        # Without a posterior there is nothing to shard by draw
        if not self.posterior:
            shard_axis = "obs"
        # One default-float value per observation, whatever the output's shape and type
        shard_axis, batch_size = _plan_execution(
            X,
            shard_axis=shard_axis,
            batch_size=batch_size,
            num_samples=self._num_samples,
            nbytes=(jnp.result_type(float).itemsize, 0),
            posterior=self.posterior,
            kwargs={**kwargs, self.param_output: y},
            kernel=self.kernel,
            rng_key=self.rng_key,
            param_input=self.param_input,
            param_output=self.param_output,
            kernel_spec=self._kernel_spec,
            coupled_sites=self._coupled_sites,
            observed_sites=self._observed_sites,
            num_devices=self._num_devices,
            plan_cache=self._plan_cache,
        )
        # Planning keeps `obs` for an output computed across the rows when one batch on
        # one device holds them all, but the log-likelihood of one drawn as an event
        # over the rows has no row axis to stream; `draw` keeps the rows whole too
        if (
            shard_axis == "obs"
            and self.posterior
            and isinstance(X, ArrayLike)
            and self.param_output in self._coupled_sites
        ):
            shard_axis, batch_size = _plan_execution(
                X,
                shard_axis="draw",
                batch_size=None,
                num_samples=self._num_samples,
                nbytes=(jnp.result_type(float).itemsize, 0),
                posterior=self.posterior,
                kernel=self.kernel,
                rng_key=self.rng_key,
                param_input=self.param_input,
                param_output=self.param_output,
                kernel_spec=self._kernel_spec,
                coupled_sites=self._coupled_sites,
                observed_sites=self._observed_sites,
                num_devices=self._num_devices,
                plan_cache=self._plan_cache,
            )
        # A keyword array as long as a device's rows, but not the input, is passed
        # whole, so every device would score its rows with the same values. As in
        # `predict`, fail if the kernel rejects it on all the rows but runs once the
        # array is as long as them.
        if shard_axis == "obs" and isinstance(X, ArrayLike):
            n_obs = len(cast("Sized", X))
            rows = -(-cast("int", batch_size) // self._num_devices)
            if rows != n_obs and any(
                np.shape(leaf)[:1] == (rows,)
                for leaf in _partition(_group_kwargs(kwargs, n_obs=n_obs)[1])[0]
            ):
                arrays, static = _partition(
                    {self.param_input: X, self.param_output: y, **kwargs},
                )
                # The outcome depends only on the shapes, constants, and rows per
                # device, so a call that passed is not checked again
                check = (
                    "rows",
                    rows,
                    tuple((np.shape(a), jnp.result_type(a)) for a in arrays),
                    static,
                )
                if check not in self._plan_cache:

                    def run(arrays: list) -> None:
                        with _TRACE_LOCK, validation_enabled(is_validate=False):
                            trace(
                                substitute(
                                    seed(self.kernel, rng_seed=self.rng_key),
                                    substitute_fn=init_to_sample,
                                ),
                            ).get_trace(**_combine(arrays, static))

                    try:
                        eval_shape(run, arrays)
                    # A kernel that fails on all the rows anyway (a subsampling plate
                    # smaller than the input) keeps its batches
                    except Exception:
                        try:
                            eval_shape(
                                run,
                                [
                                    ShapeDtypeStruct(
                                        (n_obs, *np.shape(leaf)[1:]),
                                        jnp.result_type(leaf),
                                    )
                                    if np.shape(leaf)[:1] == (rows,)
                                    else leaf
                                    for leaf in arrays
                                ],
                            )
                            misused = True
                        except Exception:
                            misused = False
                        if misused:
                            raise
                    self._plan_cache[check] = (frozenset(), False, {})

        return self._stream_to_datatree(
            lambda artifact_path: self._streamer.write_log_likelihood(
                _WriteRequest(
                    shard_axis,
                    X=X,
                    return_sites=(self.param_output,),
                    num_samples=self._num_samples,
                    batch_size=batch_size,
                    artifact_path=artifact_path,
                    progress=progress,
                    kwargs=kwargs,
                    dims=self._dims,
                ),
                kernel=self.kernel,
                posterior=self.posterior,
                params=self._params(),
                y=y,
                unread=self._recomputed_sites(),
            ),
            store=store,
            output_dir=output_dir,
            group="log_likelihood",
        )

    def cleanup(self) -> None:
        """Remove the model's temporary directory, if it exists.

        Stores under an explicit ``output_dir`` are kept. Garbage collection also
        removes the directory, at no guaranteed time.

        See Also:
            :meth:`~aimz.ImpactModel.cleanup_models` to clean up all live model
            instances.

        Examples:
            >>> from aimz.testing import make_data, make_model
            >>> X, y, trt = make_data()
            >>> im = make_model()
            >>> prior = im.sample_prior_predictive(
            ...     X, trt=trt, num_samples=10, progress=False
            ... )
            >>> im.temp_dir is not None, "artifact_path" in prior.attrs
            (True, True)
            >>> im.cleanup()
            >>> im.temp_dir is None
            True
        """
        if hasattr(self, "_temp_dir") and self._temp_dir is not None:
            temp_dir = self._temp_dir.name
            self._temp_dir.cleanup()
            self._temp_dir = None
            logger.info("Temporary directory cleaned up at: %s", temp_dir)

    @classmethod
    def cleanup_models(cls) -> None:
        """Remove the temporary directories of all :class:`~aimz.ImpactModel` instances.

        An ``OSError`` while removing one is logged as a warning, not raised.

        See Also:
            :meth:`~aimz.ImpactModel.cleanup` to clean up a single model instance.
        """
        for model in cls._models:
            try:
                model.cleanup()
            except OSError:
                logger.warning(
                    "Failed to clean up the temporary directory at: %s",
                    model.temp_dir,
                    exc_info=True,
                )
