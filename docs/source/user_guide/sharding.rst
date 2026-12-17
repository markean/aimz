.. _user-guide-sharding:

Multi-Device Execution and Sharding
===================================

The streaming predictive methods of :class:`~aimz.ImpactModel` can distribute work across multiple devices (CPUs, GPUs, or TPUs) by *sharding*, which splits one of the computation's axes across the available devices and runs the pieces in parallel.
aimz shards over whatever devices JAX already exposes and does not select or configure them itself.
These methods accept a ``shard_axis`` argument that selects the strategy.
The on-batch (``*_on_batch``) variants run a single in-memory pass and do not shard; see :doc:`streaming_and_on_batch` for the broader streaming vs. on-batch comparison.

.. note::

   ``shard_axis`` also chooses which axis the batches split, so it affects both performance and how sample sites are drawn even on a single device.
   The ``shard_axis="obs"`` to ``shard_axis="draw"`` rerun described below triggers for an array input whenever aimz detects that splitting it across batches or devices would break a site or input that requires the observations whole, so it can happen even on a single device.


The Two Strategies
------------------

A predictive pass has two axes worth sharding: the **observation axis** of the input (axis 0) and the **draw axis** of the posterior.
``shard_axis`` picks between them.

Data parallelism (``shard_axis="obs"``, default)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
The input is sharded across devices along axis 0 (the observation axis), while the posterior samples are **replicated** on every device, apart from deterministic sites with a value per observation, which the kernel recomputes, once a call has traced it.
This is the standard `data-parallel <https://jax.readthedocs.io/en/latest/distributed_data_loading.html#data-parallelism>`__ pattern: each device holds the posterior and processes a slice of the observations.
Because it streams the input (an array or a data loader, see :doc:`dataloader`), it scales to inputs larger than device memory.
It does require a **replicable** posterior: every latent posterior site must have a static shape that does not depend on the number of observations, which holds when all latents are global.

Draw parallelism (``shard_axis="draw"``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
The drawn samples are sharded across devices in chunks of ``batch_size`` draws, while the whole input is held **resident** on every device, so it must be an in-memory array rather than a data loader.
The chunks leave out deterministic sites with a value per observation, which the kernel recomputes, once a call has traced it.
Because the observation axis is never split, a posterior whose shape grows with the observations (a local latent of shape ``(num_samples, n_obs)`` or higher rank) always matches the full input it was fitted on, however it is written.


Choosing a Strategy
-------------------

``shard_axis="obs"`` (the default) suits models with global latents and inputs that are large or supplied through a data loader.
Prefer ``shard_axis="draw"`` when the model has local latents, when the kernel computes across observations (see :ref:`faq-cross-observation`), or when the input is small relative to the number of draws so replicating it on every device stays cheap.
Under ``shard_axis="obs"`` every batch loops over all the draws, while under ``"draw"`` each device loops once over its share of the draws, each draw covering all the observations.

Choosing a ``batch_size`` that is a multiple of :external:func:`jax.local_device_count` keeps the shards even, so only a shorter final batch needs padding; the same applies to the batch sizes a data loader yields.
Under ``shard_axis="obs"``, passing an explicit ``batch_size`` or a multi-batch :class:`~aimz.utils.data.ArrayLoader` that is not a multiple of the device count emits a :class:`~aimz.PerformanceWarning`.


Automatic Rerun Under Draw Parallelism
--------------------------------------

When an array input cannot be split across batches or devices under ``shard_axis="obs"``, the streaming methods emit a :class:`~aimz.PerformanceWarning` and automatically rerun under ``shard_axis="draw"``, keeping results streamed and memory-bounded.
The rerun chooses its own draw chunk size, since a ``batch_size`` supplied for ``shard_axis="obs"`` counts observations rather than draws.
Pass ``shard_axis="draw"`` explicitly to silence the :class:`~aimz.PerformanceWarning`.

An automatic rerun triggers for an array input in five cases (see :ref:`faq-model-compatibility`, :ref:`faq-cross-observation`, and :ref:`faq-forecasting`):

* **Observation-sized posterior sites:** In :meth:`~aimz.ImpactModel.predict` and :meth:`~aimz.ImpactModel.log_likelihood`, any non-deterministic posterior site whose shape grows with the observation count (such as a local latent, or increments of length ``n_obs - 1``) cannot be replicated across observation shards.
  Because detection inspects draw shapes, a global latent whose length happens to equal ``n_obs``—or an extra guide site such as ``_auto_latent``, which is better omitted from the posterior—also triggers the rerun with unchanged results.
* **Cross-observation or control-flow sites:** All streaming methods rerun when the kernel records a site via :external:func:`~numpyro.contrib.control_flow.scan` or :external:func:`~numpyro.contrib.control_flow.cond`, or draws a single event across all observations (see :ref:`faq-cross-observation`).
* **Unsplittable return sites or fixed-size kernels:** :meth:`~aimz.ImpactModel.predict` and :meth:`~aimz.ImpactModel.sample_prior_predictive` rerun when a return site lacks an observation axis (such as a global deterministic site from a reparameterization) or when the kernel cannot evaluate a smaller slice of observations (such as a fixed-count plate).
  When the output site itself lacks one value per observation, the call emits an :class:`~aimz.OutputWarning` instead of a :class:`~aimz.PerformanceWarning`.
* **Shared sites without posterior draws:** :meth:`~aimz.ImpactModel.predict` reruns when it draws a site without an observation axis that the posterior lacks, and the input would be split into several batches or across devices.
  Every batch and device would otherwise draw its own values, and averages over observations would vary too little.
  A site that the call sets with ``intervention`` or ``condition``, or whose data it passes, is not drawn.
* **Per-observation condition values:** :meth:`~aimz.ImpactModel.predict` passes ``condition`` values whole, so an entry whose leading axis matches ``len(X)`` switches the call to ``shard_axis="draw"``.

.. note::

   Data loaders (and array inputs larger than a subsampling plate's ``size``) cannot rerun under ``shard_axis="draw"``:

   * For a kernel coupled across observations, streaming a data loader emits an :class:`~aimz.OutputWarning` once the kernel has been traced.
   * Every batch and device draws its own values for a site without an observation axis that the posterior lacks, without a warning.
     To let all observations share the values, add draws of the site to the posterior with :meth:`~aimz.ImpactModel.set_posterior_sample`.
   * Return sites without an observation axis raise a ``NotImplementedError`` unless omitted from ``return_sites``.
     When a site is intervened on—or when the kernel cannot trace on a reduced batch size, such as a fixed-count plate—only length mismatches against the per-device batch size are caught.
     If a global site happens to match that per-device batch length, :meth:`~aimz.ImpactModel.predict` tiles it across batches, whereas :meth:`~aimz.ImpactModel.sample_prior_predictive` with a data loader draws it anew for each device and batch.
     In :meth:`~aimz.ImpactModel.sample_prior_predictive` with a data loader, a kernel that cannot run on a single observation fails with its own error.

The kernels below contrast a compatible model with one that triggers the rerun; a runnable version is in :doc:`streaming_and_on_batch`.

.. code-block:: python

    import numpyro.distributions as dist
    from numpyro import plate, sample

    X, y = ...


    # Compatible with shard_axis="obs": all latents are global.
    def kernel(X, y=None):
        ...
        alpha = sample("alpha", dist.Normal())
        beta = sample("beta", dist.Normal().expand([X.shape[1]]))
        with plate("obs", X.shape[0]):
            mu = alpha + X @ beta
            sample("y", dist.Normal(mu), obs=y)


    # `mu` is a local latent with posterior shape (num_samples, X.shape[0]),
    # so the default shard_axis="obs" reruns under shard_axis="draw".
    def kernel(X, y=None):
        ...
        with plate("obs", X.shape[0]):
            mu = sample("mu", dist.Normal())
            sample("y", dist.Normal(mu), obs=y)


When There Is No Posterior to Shard
-----------------------------------

* For :meth:`~aimz.ImpactModel.log_likelihood`, a model with no posterior samples has nothing to shard along the draw axis, so the data-parallel path runs regardless of ``shard_axis``.
* :meth:`~aimz.ImpactModel.sample_prior_predictive` has no posterior to shard.
  Under ``shard_axis="draw"``, it shards the prior draws instead, drawing a fresh prior sample per chunk against the whole input (request latent sites via ``return_sites``).
  Under ``shard_axis="obs"``, it streams over observations and draws global sites once from a single observation, so a kernel that cannot run on one observation (such as one whose plate needs several) reruns an array input under ``shard_axis="draw"`` with a warning.


Constraints
-----------

Draw-parallel sharding does **not** lift the core static-shape requirement: every traced site must have a shape that is fixed across draws.
In particular, a site whose shape depends on a drawn value, such as a vector whose length is a sampled count, raises an error under either strategy, as it does in NumPyro.
