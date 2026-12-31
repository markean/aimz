Streaming vs. On-Batch Methods
==============================

.. meta::
   :description: The streaming methods compared with their on-batch counterparts, the result stores, and when to use each.

This page explains and compares the two complementary execution styles provided by :class:`~aimz.ImpactModel`:

* **Streaming** (default) methods iterate over the input in chunks, materialize results incrementally, and can distribute the computation across devices.
  Where the streamed results accumulate is a separate choice called the *result store*: a persisted Zarr_ artifact (default) or host memory; see :ref:`result-store`.
* **On-batch** (``*_on_batch`` suffix) methods execute a single, fully in-memory pass and can optionally return a plain :class:`dict` instead of a :external:class:`xarray.DataTree`.
  The naming mirrors the Keras convention to signal an immediate, single-batch, memory-resident operation.


Why Streaming by Default
------------------------
The non-``*_on_batch`` methods default to a streaming (chunked) execution model for several reasons:

* Posterior predictive and prior predictive tensors can scale as ``(num_samples x n_obs x ...)``.
  Even moderate increases in any axis (observations, event dimensions, posterior draws) can exceed host or accelerator RAM.
* Using ``batch_size`` with chunked iteration limits peak memory and prevents out-of-memory errors.
* The persistent store creates an artifact you can reopen without rerunning inference.
  The dimension names and the group's attributes are stored with the arrays; coordinates are re-derived when the tree is rebuilt (see :ref:`reopening-persisted-outputs`).
* The :external:class:`xarray.DataTree` + Zarr_ format integrates with scientific Python tools such as Dask_ and ArviZ_.
* Summaries (means, HDIs, residual PPC stats) can be computed lazily, chunk by chunk, without first materializing dense arrays.
* One API works for both small experiments and large-scale use cases.


Comparison
----------
Streaming variants target larger datasets, enable chunked processing, multi-device parallelism, and, with the persistent store, stable artifact generation.
These methods iterate over the input in chunks, whether it is an array or a data loader you supply (see :doc:`dataloader`), and decouple sampling from result handling, enabling concurrent execution.
Outputs consolidate into a single lazy, Dask_-backed :external:class:`xarray.DataTree` whose chunks live in a Zarr_ store or directly in host memory, depending on the result store.
On-batch variants, in contrast, favor minimal overhead, immediate return, and single-pass execution without streaming constraints.

.. seealso::

   :doc:`sharding` explains how multi-device sharding works and how to choose the ``shard_axis`` strategy referenced throughout this page.

Feature Summary
^^^^^^^^^^^^^^^
.. list-table::
   :header-rows: 1
   :widths: 22 27 27 24

   * - Feature
     - Streaming, persistent store (default)
     - Streaming, memory store
     - On-batch (``*_on_batch``)
   * - Typical dataset size
     - Medium to large
     - Medium to large (result fits host RAM)
     - Small to moderate
   * - Supported models
     - Fixed site shapes (array inputs rerun under ``draw`` when needed)
     - Fixed site shapes (array inputs rerun under ``draw`` when needed)
     - Single-batch models, including non-streamable outputs
   * - Peak memory usage
     - Chunk-bounded
     - Full result resident
     - Full batch resident
   * - Writes to disk
     - Yes
     - No
     - No
   * - Result survives the process
     - Yes, with an explicit ``output_dir`` (reopenable Zarr_ artifact)
     - No
     - No
   * - Return type
     - Lazy :external:class:`xarray.DataTree` (Dask_ over Zarr_ chunks)
     - Lazy :external:class:`xarray.DataTree` (Dask_ over resident chunks)
     - Eager :external:class:`xarray.DataTree`, or :class:`dict` via ``return_datatree=False``
   * - Custom batch sizing
     - Yes (``batch_size``)
     - Yes (``batch_size``)
     - No (single pass)
   * - Data loader input
     - Yes (see :doc:`dataloader`)
     - Yes (see :doc:`dataloader`)
     - No (arrays only)
   * - Device parallelism (sharding)
     - Yes
     - Yes
     - No
   * - Automatic rerun
     - Yes (reruns as ``draw``)
     - Yes (reruns as ``draw``)
     - No (final mode)
   * - Latency (small data)
     - Higher (I/O + orchestration)
     - Moderate (orchestration)
     - Minimal

Capability Matrix
^^^^^^^^^^^^^^^^^
=============================== ===================================================== ================================================================
Capability                      Streaming (default)                                   On-batch / single-pass
=============================== ===================================================== ================================================================
Full dataset training           :meth:`~aimz.ImpactModel.fit`                         :meth:`~aimz.ImpactModel.fit_on_batch`
Single training step            N/A                                                   :meth:`~aimz.ImpactModel.train_on_batch`
Prior predictive sampling       :meth:`~aimz.ImpactModel.sample_prior_predictive`     :meth:`~aimz.ImpactModel.sample_prior_predictive_on_batch`
Posterior sampling              N/A                                                   :meth:`~aimz.ImpactModel.sample`
Posterior predictive sampling   :meth:`~aimz.ImpactModel.predict` or                  :meth:`~aimz.ImpactModel.predict_on_batch` or
                                :meth:`~aimz.ImpactModel.sample_posterior_predictive` :meth:`~aimz.ImpactModel.sample_posterior_predictive_on_batch`
Log-likelihood computation      :meth:`~aimz.ImpactModel.log_likelihood`              N/A
Effect estimation               :meth:`~aimz.ImpactModel.estimate_effect`             :meth:`~aimz.ImpactModel.estimate_effect` (``on_batch=True``)
=============================== ===================================================== ================================================================


.. _result-store:

Choosing a Result Store
-----------------------
The streaming predictive and log-likelihood methods (:meth:`~aimz.ImpactModel.predict`, :meth:`~aimz.ImpactModel.sample_posterior_predictive`, :meth:`~aimz.ImpactModel.sample_prior_predictive`, and :meth:`~aimz.ImpactModel.log_likelihood`) accept a ``store`` argument selecting where the streamed batches accumulate; the batched (and sharded) execution is identical either way.

Persistent (default)
^^^^^^^^^^^^^^^^^^^^
``store="persistent"`` streams batches into a Zarr_ store under ``output_dir`` (a model-owned temporary directory by default) and returns a lazy, Dask_-backed :external:class:`xarray.DataTree` recording the artifact's location in its ``artifact_path`` attribute.
The artifact outlives the call: it can be reopened without rerunning inference (see :ref:`reopening-persisted-outputs`), and the temporary directory is managed through :meth:`~aimz.ImpactModel.cleanup` (see :doc:`cleanup`).

.. _in-memory-results:

Memory
^^^^^^
``store="memory"`` retains the streamed batches in host memory instead of writing them:

.. code-block:: python

    dt = im.predict(X, store="memory")

The returned :external:class:`xarray.DataTree` has the same groups, dimensions, coordinates, and chunk structure as the persistent result (a lazy, Dask_-backed tree), except that its chunks *are* the resident batch arrays.
Downstream summaries, group-bys, quantiles, and :meth:`~aimz.ImpactModel.estimate_effect` contrasts still parallelize across chunks exactly as they do for the persistent tree, but read directly from memory with no file I/O or chunk decoding.
Call :external:meth:`~xarray.DataTree.load` on the result (or :external:meth:`~xarray.DataArray.load` on a variable) to materialize plain eager NumPy arrays, for example when iterating on many small selections, where per-operation Dask_ scheduling overhead dominates.

Use it when the complete result comfortably fits in host memory.
A result you no longer reference keeps its arrays until Python's garbage collector runs, so in a loop over large results call ``gc.collect()`` in each iteration.
``output_dir`` does not apply and must be left ``None``.
Unlike the on-batch methods, ``store="memory"`` still batches (and, on multiple devices, shards) the computation, so it handles inputs that a single unbatched pass cannot.


.. _streaming-keyword-arguments:

Passing Keyword Arguments
-------------------------
The streaming methods and :meth:`~aimz.ImpactModel.fit` give each keyword argument one of two roles:

* **Per-observation:** an array whose leading axis matches ``X`` is split into batches and sharded together with ``X``.
  A list or tuple with one entry per observation is stacked into a NumPy array and batched the same way.
  If its entries have ragged shapes that NumPy cannot stack, the call raises a ``ValueError`` (pad them into an array, or wrap a sequence that matches ``len(X)`` by chance in a dictionary).
  With a data loader, the loader's fields play this role.
* **Constant:** every other value is passed whole to every batch:

  - **Arrays** (including 0-D arrays and NumPy scalars) are traced, so their values can change between calls without recompiling, though the kernel cannot read concrete values from them (for example, to set a shape).
  - **Non-array values** (such as Python integers, floats, booleans, and strings) are passed as static Python values, so they can set shapes or drive control flow in the kernel.
  - **Dictionaries and non-aligned sequences** (lists or tuples whose length differs from ``len(X)``) are passed whole without splitting, with their leaves traced or static by the rules above.
    Give each per-observation array its own top-level keyword argument rather than nesting it inside a dictionary: a nested array is not split across batches or devices, which raises an error in multi-device :meth:`~aimz.ImpactModel.log_likelihood` or minibatch :meth:`~aimz.ImpactModel.fit` (and silently produces wrong results in :meth:`~aimz.ImpactModel.fit` when ``batch_size=1``).

.. code-block:: python

    im.predict(
        X,
        treatment=treatment,  # one value per observation: batched with X
        prior_scales=prior_scales,  # one value per feature: passed whole
        n_groups=5,  # static: can set a shape
        link="logit",  # static: can drive control flow
        temperature=jnp.asarray(0.5),  # traced: new values do not recompile
    )

Each new static value compiles the kernel again, so pass a number that changes from call to call, such as a swept hyperparameter, as a JAX or NumPy array.
An array whose leading axis happens to equal the number of observations is treated as per-observation.
To pass such an array whole, bind it to the kernel with :external:func:`functools.partial`, wrap it in a dictionary, or give the input as a data loader, alongside which every keyword argument is a constant.
Pass the bound kernel wherever the kernel goes: to the :class:`~aimz.ImpactModel`, to its inference object, and to any autoguide.


Quick Recommendations
---------------------
* Moderate or large data: use the streaming methods (e.g., :meth:`~aimz.ImpactModel.fit`, :meth:`~aimz.ImpactModel.predict`).
* Need results beyond the model's lifetime: keep the default persistent store and pass an explicit ``output_dir``.
* Results fit in RAM and you iterate on summaries, group-bys, or plots: pass ``store="memory"`` to skip the Zarr_ layer (same lazy Dask_ tree, chunks resident in memory) while keeping batched (and sharded) execution; see :ref:`in-memory-results`.
* Small data, rapid iteration, CI, or read-only / ephemeral filesystem: use on-batch (``*_on_batch``), or streaming with ``store="memory"``, which also writes nothing.
* If :meth:`~aimz.ImpactModel.predict` warns that posterior sites are as long as the number of observations, it automatically reruns under ``shard_axis="draw"``.
  Pass ``shard_axis="draw"`` explicitly to silence the warning.
  For a small input or an output that cannot stream (such as an empty ``factor`` site under the persistent store), call :meth:`~aimz.ImpactModel.predict_on_batch` directly.
* The kernel computes across observations with array operations, such as a cumulative sum, a lag, or a position from ``jnp.arange(X.shape[0])``: pass ``shard_axis="draw"`` or use on-batch, since batches and devices otherwise split the observations without a warning; see :ref:`faq-cross-observation`.
* Custom training loop: iterate with :meth:`~aimz.ImpactModel.train_on_batch`.
* Need multi-device (sharding) execution: streaming; see :doc:`sharding` for choosing ``shard_axis``.
* Need raw NumPy/dict outputs (no :external:class:`xarray.DataTree`): on-batch with ``return_datatree=False``.

.. note::

   For MCMC inference, only :meth:`~aimz.ImpactModel.fit_on_batch` or :meth:`~aimz.ImpactModel.sample` is supported for training and posterior sampling, as MCMC is incompatible with epoch-based or chunked batch processing.
   See :doc:`mcmc` for more details.


Example: :meth:`~aimz.ImpactModel.predict` with an Automatic Rerun
-------------------------------------------------------------------

A common scenario for the rerun warning occurs when the model contains **local latent variables**, which make posterior sample shapes incompatible with data-parallel (observation-sharded) execution.
:meth:`~aimz.ImpactModel.predict` then warns and reruns under ``shard_axis="draw"`` whenever the observations are split into batches or across devices; a single device processing the whole input as one batch needs no rerun.
The example below requests two batches to illustrate this case.

.. jupyter-execute::
    :hide-output:

    import logging

    import jax.numpy as jnp
    import numpyro.distributions as dist
    from jax import random
    from jax.typing import ArrayLike
    from numpyro import optim, plate, sample
    from numpyro.infer import SVI, Trace_ELBO
    from numpyro.infer.autoguide import AutoNormal

    from aimz import ImpactModel

    logging.basicConfig(level=logging.INFO, force=True)


    def model(X: ArrayLike, y: ArrayLike | None = None) -> None:
        # Model includes a local latent variable
        sigma = sample("sigma", dist.Exponential().expand((X.shape[0],)))
        with plate("obs", size=X.shape[0]):
            sample("y", dist.Normal(0.0, sigma), obs=y)


    rng_key = random.key(42)
    rng_key, rng_key_X, rng_key_y = random.split(rng_key, 3)
    X = random.normal(rng_key_X, (100, 2))
    y = random.normal(rng_key_y, (100,))


    im = ImpactModel(
        model,
        rng_key=rng_key,
        inference=SVI(
            model,
            guide=AutoNormal(model),
            optim=optim.Adam(step_size=1e-3),
            loss=Trace_ELBO(),
        ),
    # This runs the SVI optimization on the whole batch
    ).fit_on_batch(X, y)

.. jupyter-execute::
    :stderr:

    # Splitting the observations into batches warns and reruns under shard_axis="draw"
    im.predict(X, batch_size=50)


.. _output-attributes:

Output Attributes
-----------------
A predictive group of the returned :external:class:`xarray.DataTree` records in its attributes how its samples were drawn.
:meth:`~aimz.ImpactModel.estimate_effect` compares them between two scenarios to tell whether their draws are paired.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Attribute
     - Meaning
   * - ``rng_key``
     - The sampling key of the call, stored as a list of integers.
       To use the key again, rebuild it with ``jax.random.wrap_key_data(np.uint32(group.attrs["rng_key"]))`` and pass the result as the ``rng_key`` argument of another call.
   * - ``shard_axis``
     - Sharding strategy of a streaming method.
   * - ``num_devices``, ``batch_size``
     - Number of devices and batch size under ``shard_axis="obs"``, where the draws depend on them.
       For an array, the batch size is the one the call used, given or chosen automatically; for an :class:`~aimz.utils.data.ArrayLoader`, it is the loader's own, or its number of observations if smaller; any other data loader has none recorded.

With ``store="persistent"``, the attributes are also written to the Zarr_ store as the group's attributes, together with the number of chains the draws are stacked from, which the tree shows as the ``chain`` dimension instead.
An effect from :meth:`~aimz.ImpactModel.estimate_effect` keeps the attributes of its two scenarios that do not conflict.


.. _reopening-persisted-outputs:

Reopening Persisted Outputs
---------------------------
When you pass an explicit ``output_dir``, each persistent-store call writes one subdirectory containing a Zarr_ group with one array per return site.
Its path is recorded in the returned tree's ``artifact_path`` attribute (the attribute is recorded for temporary-root outputs as well).
The sampled arrays are persisted with their dimension names, and the group with its attributes (see :ref:`output-attributes`).
Coordinates are not stored on disk.

To reconstruct the same :external:class:`xarray.DataTree` from the files alone, mirror that read-time step:

.. code-block:: python

    import numpy as np
    import xarray as xr

    # The per-call directory written under `output_dir` (the tree's `artifact_path`)
    store = ...

    # Sort the sites by name, split the stacked draws into `chain` and `draw` by the stored chain count, and add coordinates, as aimz does on read
    ds = xr.open_zarr(store, consolidated=False)
    num_chains = ds.attrs.pop("num_chains", 1)
    ds = ds[sorted(ds.data_vars, key=str)]
    ds = (
        ds.coarsen(draw=ds.sizes["draw"] // num_chains).construct(
            draw=("chain", "draw"),
        )
        if num_chains > 1 and "draw" in ds.sizes
        else ds.expand_dims(dim="chain", axis=0)
    )
    ds = ds.assign_coords({dim: np.arange(ds.sizes[dim]) for dim in ds.sizes})

    dt = xr.DataTree(name="root")
    # Pick a group name for downstream use
    dt["posterior_predictive"] = xr.DataTree(ds)

The attributes the tree carries, such as the sampling key, make a reopened scenario comparable in :meth:`~aimz.ImpactModel.estimate_effect` like a fresh one.

The ``posterior`` subtree is likewise not stored in a predictive output: aimz attaches it from the in-memory model when it builds the tree.
Persist the model itself (see :doc:`model_persistence`) or keep :meth:`~aimz.ImpactModel.sample`'s return value if you need the posterior alongside the files.


Performance Tips
----------------
* Tune ``batch_size`` appropriately; it also determines the chunk size for Zarr_-backed arrays.
* Monitor disk usage, as chunk sizes scale with ``batch_size`` and ``num_samples``.
* Reduce ``num_samples`` first for faster iteration.
* Use on-batch methods in tests to minimize I/O overhead.
