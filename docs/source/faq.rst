Frequently Asked Questions
==========================


What is a kernel?
-----------------
A kernel in aimz is a user-defined `NumPyro`_ model (a stochastic function or :class:`~collections.abc.Callable`) built with primitives like :external:func:`~numpyro.primitives.sample` and :external:func:`~numpyro.primitives.deterministic`.
Its signature and body define the inputs and output (e.g., ``X``, ``y``, ...), encoding the probabilistic structure: priors, likelihood, and latent variables.


How do I use different argument names than ``X`` and ``y``?
-----------------------------------------------------------
By default, aimz expects your kernel signature to include parameters named ``X`` (input) and ``y`` (output).
If you use different names (e.g. ``features`` / ``target`` or ``covariates`` / ``outcome``), declare them when instantiating :class:`~aimz.ImpactModel`:

.. code-block:: python

    def kernel(features, extra, target=None):
        ...

    im = ImpactModel(
        kernel,
        ...,
        param_input="features",
        param_output="target",
    )

If you see an error like:

``Kernel must accept 'X', 'y' as argument(s). Modify the kernel signature or set `param_input` and `param_output` accordingly.``

it means you neither matched the defaults nor overrode them.
Fix it by renaming your arguments to ``X`` / ``y`` or supplying ``param_input`` / ``param_output`` as shown above.

The methods that take an input keep their own ``X`` and ``y`` parameters regardless of what the kernel calls them.
Pass the input as ``X`` and the output as ``y``, including in the argument dictionaries of :meth:`~aimz.ImpactModel.estimate_effect` (for example, ``{"X": X}``); passing the kernel's own names, such as ``features=X``, raises a ``TypeError``.
Method parameters such as ``intervention``, ``condition``, ``store``, and ``rng_key`` never reach the kernel either, so rename any kernel argument that shares one of those names; passing a non-mapping ``condition`` raises a ``TypeError`` saying so.
Data loader batches, in contrast, are keyed by the kernel's parameter names (see :doc:`user_guide/dataloader`), and so are the keyword arguments of :meth:`~aimz.ImpactModel.sample`, which forwards them to the kernel under MCMC and to the guide under SVI.


.. _faq-kernel-contract:

What does aimz require of a kernel's signature and sites?
---------------------------------------------------------
aimz calls the kernel directly and checks the following rules with a :class:`~aimz.KernelValidationError` at initialization or on the first kernel trace (checking that the output is an observed sample site once the kernel is first traced with output data, as in :meth:`~aimz.ImpactModel.fit`):

* The input argument (``X``, or ``param_input``) has no default, since every call supplies it and batches split along its leading axis.
* The output argument (``y``, or ``param_output``) defaults to ``None``, since predictive methods call the kernel without it.
* The output is a sample site named after the output argument and observed through it, as in ``sample("y", ..., obs=y)``; a likelihood site with another name, such as ``sample("obs", ..., obs=y)``, must be renamed.
* The signature takes no ``*args``, ``**kwargs``, or positional-only parameters, since aimz passes every argument by name.
* No site name contains ``/``, which :external:class:`~xarray.DataTree` disallows in variable names, and no sample or deterministic site is named ``chain`` or ``draw``.

Additional modeling notes:

* **Missing outputs:** Mask the output's distribution, as in ``sample("y", d.mask(mask), obs=y)``, to exclude masked observations from the likelihood; ``obs_mask`` instead records the output as a deterministic site, which validation rejects.
* **Custom likelihoods:** NumPyro records a :external:func:`~numpyro.primitives.factor` term named after the output as an observed sample site, so it passes validation during fitting, but ``factor`` has nothing to draw when ``y`` is ``None``.
  Keeping it at prediction makes ``*_on_batch`` methods return an empty trailing axis (like NumPyro's ``Predictive``) and makes streaming methods with the default persistent store raise an error; switch to a generative form when ``y is None``, as the spend model in :doc:`examples/hillstrom` does.
* **Custom guides:** A custom SVI guide must accept the kernel's arguments under the same parameter names without positional-only parameters, because aimz calls the guide by keyword just like the kernel.

A kernel without covariates, such as the eight schools model, takes another array with one value per observation as its input:

.. code-block:: python

    def eight_schools(sigma, y=None):  # sigma: the standard error of each school
        ...

    im = ImpactModel(eight_schools, ..., param_input="sigma")

Names with a ``/`` come from :external:class:`~numpyro.handlers.scope` with its default divider and from NumPyro's module helpers built on it.
Pass ``divider="."`` to ``scope``, or ``scope_divider="."`` to :external:func:`~numpyro.contrib.module.random_nnx_module` or :external:func:`~numpyro.contrib.module.random_eqx_module`; :external:func:`~numpyro.contrib.module.random_flax_module` takes no divider, so wrap the kernel in a handler that renames its sites.


Do I need to know NumPyro_ to use aimz?
---------------------------------------
Yes.
The aimz package builds on `NumPyro`_'s primitives and effect handlers.
You should be comfortable writing a model function, defining a guide (for SVI) or configuring MCMC, and reading model traces.
The library focuses on orchestration, not abstracting away core probabilistic modeling concepts.


.. _faq-model-compatibility:

Can I use aimz with any `NumPyro`_ model?
-----------------------------------------
No.
Most conventional models with global latents and a plate-based structure work out of the box.
Every traced site must have a **fixed shape across draws** within a call, so a site's shape cannot depend on a sampled value or on a count read from a traced array.
If a latent site's size depends on a count in the training data, such as the number of groups, pass that count as a static keyword argument (for example, a Python integer) with its fitted value.
Deriving it from new data with a different count makes prediction raise the ``ValueError`` described below.

In addition, the default observation-sharded execution (``shard_axis="obs"``) splits observations across batches and devices, which requires every latent posterior site to be **replicable** (its shape cannot depend on the number of observations).
A **local latent variable**—an unobserved :external:func:`~numpyro.primitives.sample` call inside an observation :external:class:`~numpyro.primitives.plate`—produces a posterior whose shape grows with the observation count (for example, ``(num_samples, n_obs)`` or ``(num_samples, n_obs, k)``), so it cannot be replicated across observation shards.

aimz handles **local latent variables** as follows (see :ref:`user-guide-sharding` for how the two sharding strategies compare and a worked example):

* **Streaming prediction and log-likelihood:** For an array input, :meth:`~aimz.ImpactModel.predict` and :meth:`~aimz.ImpactModel.log_likelihood` detect posterior sites whose shape follows the observation count (including nested plates where observations lie on another axis), emit a :class:`~aimz.PerformanceWarning`, and rerun under ``shard_axis="draw"``.
  Passing ``shard_axis="draw"`` explicitly skips the warning, whereas a data loader cannot rerun under ``shard_axis="draw"`` and raises a ``ValueError`` whenever batches or devices split the fitted observations.
* **Prior predictive sampling:** :meth:`~aimz.ImpactModel.sample_prior_predictive` has no posterior to replicate and needs no rerun; under ``shard_axis="obs"`` it draws local latents per batch and shares only global latents across batches.
* **Minibatch training:** :meth:`~aimz.ImpactModel.fit` with a ``batch_size`` smaller than the dataset emits a :class:`~aimz.FitWarning` when the guide stores parameters per position or plate index (like :external:class:`~numpyro.infer.autoguide.AutoNormal`) rather than computing them from each batch's inputs (like an amortized encoder).
* **Evaluating new observations:** A local latent's posterior applies only to the fitted observations.
  Passing an array with a different observation count raises a ``ValueError`` naming the site (unless it is named in ``intervention``), while an input of the fitted size—or a device batch that happens to match the fitted count—reuses the fitted values without notice.
  To predict new observations, draw the site from its prior by setting a posterior without it, or call :meth:`~aimz.ImpactModel.sample_prior_predictive` if it is the only latent site and the kernel has no learned ``param`` sites.
  When the kernel has learned ``param`` sites (such as a neural network) and no other latents, pass prior draws—or amortized guide draws from :meth:`~aimz.ImpactModel.sample` on the new inputs—to :meth:`~aimz.ImpactModel.set_posterior_sample` so the learned ``param`` values stay in use.
  Inside :external:func:`~numpyro.contrib.control_flow.scan`, NumPyro's ``scan`` governs instead regardless of ``intervention``: fewer observations than fitted raise a ``RuntimeError``, while extra trailing observations are drawn after the fitted prefix.

Models with nested plates remain compatible under ``shard_axis="obs"`` when all :external:func:`~numpyro.primitives.sample` sites inside them are observed (``obs=``) or have fixed latent shapes.

A kernel must also compute each observation from its own inputs (see :ref:`faq-cross-observation`).

If you encounter an unsupported pattern (ideally with a minimal reproducible example), please `open an issue <https://github.com/markean/aimz/issues/new>`_ or submit a PR.
We plan to broaden coverage based on user needs.


Does aimz ship built-in model templates?
----------------------------------------
No.
This is intentional to keep the library lightweight and avoid prescribing a specific modeling style.
Future recipes or example galleries may be provided separately, but the library itself does not include canonical model classes.


What kinds of data can aimz handle?
-----------------------------------
aimz accepts NumPy or JAX arrays of any shape with at least one dimension; the leading axis is treated as the observation axis.
This covers tabular inputs (``(n, d)``), 1D inputs (``(n,)``), and higher-rank inputs such as sequences (``(n, seq_len, d)``) or images (``(n, h, w, c)``).
Additional named arrays whose leading axis matches the input are treated as per-observation data, and other arrays, such as a vector of prior scales, are passed whole (see :ref:`streaming-keyword-arguments`).
The output variable has the same flexibility: it can be 1D for scalar targets, 2D for multi-output regression, or higher-rank as the model requires, provided its leading axis matches the input.
Ragged or nested structures are not currently supported as the input or the output.
A keyword argument holding one is passed whole, except a list or tuple with one entry per observation, which is batched with the input when NumPy can stack it into an array and otherwise raises a ``ValueError``.
If native support for a specific structure is important for your use case, opening an issue helps prioritize it, and contributions are welcome.


.. _faq-cross-observation:

Can my kernel compute across observations?
------------------------------------------
Only when the observation axis stays whole and in order.
aimz treats the leading axis as the observation axis and assumes observations are conditionally independent given the model parameters.
:meth:`~aimz.ImpactModel.fit` shuffles minibatches by default whenever ``batch_size`` splits the data, and the streaming methods batch the input and split each batch across devices under ``shard_axis="obs"``.
A kernel that computes across observations with array operations—such as a cumulative sum, a lag, a moving average, a mean that another site reads, or a position from ``jnp.arange(X.shape[0])``—then silently sees partial or reordered data.
It can appear to work on a small input on one device yet produce wrong numbers on larger inputs or multiple devices.

aimz detects cross-observation dependence only when the kernel trace reveals it:

* **Detected sites:** Sites recorded by :external:func:`~numpyro.contrib.control_flow.scan` or :external:func:`~numpyro.contrib.control_flow.cond`, and sites drawn as a single event across all traced observations (such as a :external:class:`~numpyro.distributions.continuous.MultivariateNormal`), are flagged as coupled across observations (even when ``cond`` computes per observation).
  For an array input, the streaming methods emit a :class:`~aimz.PerformanceWarning` and rerun under ``shard_axis="draw"``; a data loader instead splits the observations with an :class:`~aimz.OutputWarning`, and :meth:`~aimz.ImpactModel.fit` on minibatches warns with a :class:`~aimz.FitWarning`.
* **Event-length matching:** Only an event whose length equals the traced observation count (the batch size for :meth:`~aimz.ImpactModel.fit`) is detected.
  An event padded beyond the observations (for example, to a multiple of eight) or offset from them (for example, by an anchor point) receives neither the ``fit`` warning nor the streaming rerun.
  Conversely, a global event vector that merely matches the traced observation count by chance does not count either when the kernel also runs on more observations, since a second trace shows that its length stays fixed.
* **Untraced imported posteriors:** Detection requires a kernel trace (run by prior predictive sampling or the first array-input call), so passing a data loader directly after :meth:`~aimz.ImpactModel.set_posterior_sample` on a fresh model splits the batches without warning.
* **Subsampling plates in scan:** If a plate inside :external:func:`~numpyro.contrib.control_flow.scan` has a ``subsample_size`` larger than the slice of observations it receives when the input is split, it draws observations in a random order that varies across draws; omit ``subsample_size`` at prediction or pass ``shard_axis="draw"``.

There are two ways to make such a kernel safe:

* **Make each observation self-contained**

  Pass what each observation needs from the rest of the input as part of its own inputs, for example a precomputed statistic repeated for every observation, or ``L`` related observations gathered along an extra axis to give shape ``(n, L, d)``.
  Observations are then independent, so every method and execution mode gives the same result.

* **Keep the observation axis whole and in order**

  Train with :meth:`~aimz.ImpactModel.fit_on_batch`, or with :meth:`~aimz.ImpactModel.fit` and a ``batch_size`` that covers the whole input, as the default does, and ``epochs`` set to the number of optimization steps.
  For the other methods, use the ``*_on_batch`` variants or pass ``shard_axis="draw"`` to the streaming methods, which then split the draws instead of the observations and require an array input.


.. _faq-forecasting:

How do I forecast from the observed history?
--------------------------------------------
Predictive methods call the kernel with ``y=None``, so a recursive kernel that reads the output (such as an autoregressive :external:func:`~numpyro.contrib.control_flow.scan`) runs free by default, feeding each step its own simulated draws rather than the observed history.
You cannot pass ``y`` directly because it is reserved, and ``intervention`` does not condition the recursion.
Instead, pass the observed history via ``condition`` to :meth:`~aimz.ImpactModel.predict` or :meth:`~aimz.ImpactModel.predict_on_batch` (or inside :meth:`~aimz.ImpactModel.estimate_effect` scenario dictionaries), as in ``im.predict(X, condition={"y": y_observed})``.
The output site takes those values during sampling—including inside ``scan``—and returns them in the output tree.

Keep these details in mind when conditioning:

* **Forecasting past the history:** Inside ``scan``, a history shorter than ``X`` conditions the leading steps and draws the remaining steps autoregressively to forecast forward, whereas a history longer than ``X`` raises NumPyro's ``RuntimeError``.
* **Latent and discrete sites:** Conditioning a site already present in the posterior leaves its posterior draws in place with an :class:`~aimz.OutputWarning` (use ``intervention`` to override latent sites).
  Conditioning the output also does not infer posterior draws for an enumerated discrete site missing from the posterior (such as a mixture assignment); it is drawn from its prior as in NumPyro's :external:class:`~numpyro.infer.util.Predictive` without ``infer_discrete``, so pass draws from ``Predictive(..., infer_discrete=True)`` to :meth:`~aimz.ImpactModel.set_posterior_sample` if needed.
* **Sharding and alternatives:** ``condition`` values are passed whole, so an array with one entry per observation of ``X`` switches array inputs to ``shard_axis="draw"`` (with a :class:`~aimz.PerformanceWarning` whenever ``"obs"`` would split the observations) and does not fit a data loader's batches.
  Alternatively, supply history as data—either as a separate keyword argument read by the recursion or as lag columns in ``X``.


Can I use my own data loader?
-----------------------------
Yes.
The streaming methods accept any finite iterable that yields batches as mappings from kernel parameter names to NumPy or JAX arrays, such as a generator wrapping a PyTorch ``DataLoader``.
Batches may differ in size, no length is required, and padding for sharding and device placement are handled by aimz.
:meth:`~aimz.ImpactModel.fit` accepts such a loader too and iterates it once per epoch, so a loader for several epochs has to start a new pass each time it is iterated.
See :doc:`user_guide/dataloader` for the batch contract and examples.


Can I use aimz for general-purpose Bayesian inference?
------------------------------------------------------
Yes.
aimz is a flexible, object-oriented interface to `NumPyro`_ and supports a wide range of Bayesian modeling tasks (regression, classification, uncertainty quantification, and predictive simulation), even if your application doesn't involve interventions or causal analysis.


Can I use posterior samples generated elsewhere?
------------------------------------------------
Yes, you do not need to train a model from scratch and sample posteriors.
After initializing an :class:`~aimz.ImpactModel` with your model, call :meth:`~aimz.ImpactModel.set_posterior_sample` with a dictionary mapping site names to arrays.
The ``inference`` argument can be left out for such a model.
Each array must share the same leading dimension (number of draws), and the dictionary must not be empty.
For draws from several chains, pass ``num_chains`` as well, so the output trees keep the chains.
Once injected, the model is treated as fitted, and the prediction, log-likelihood, and posterior predictive methods will use the supplied samples.
For :meth:`~aimz.ImpactModel.log_likelihood`, the samples must cover every latent site of the kernel (a partial posterior raises an error), whereas the predictive methods draw any missing sites fresh, which :meth:`~aimz.ImpactModel.set_posterior_sample` warns about once the kernel has been traced.


When should I use the ``*_on_batch`` variants?
----------------------------------------------
Use the batch-specific variants only when you need explicit, single-batch control (e.g., custom training loops, micro-benchmarking, or integrating with external schedulers).
The higher-level methods handle internal batching, iteration, shuffling, streaming, and aggregation automatically and are preferred for typical workflows.
See :doc:`user_guide/streaming_and_on_batch` for a detailed comparison of both approaches and guidance on when to use each.


How do I control which variables (sites) are sampled?
-----------------------------------------------------
By default, a call returns the output and the deterministic sites that a trace of the kernel with the call's arguments records; :meth:`~aimz.ImpactModel.predict` with a data loader, which has nothing to trace before its batches, returns those of every trace so far, :attr:`~aimz.model.KernelSpec.return_sites`.
To override this, pass ``return_sites=(...)``; a requested site missing from the output warns with an :class:`~aimz.OutputWarning`.


How to ensure reproducible results?
-----------------------------------
:class:`~aimz.ImpactModel` requires an explicit JAX pseudo-random number generator key for initialization.
Using the same initial key ensures that all subsequent stochastic operations are reproducible.
Stochastic methods accept an optional ``rng_key`` for per-call determinism.
If provided, it affects only that call and does not modify the model's internal key.
If omitted, a new subkey is derived internally, so repeated calls may produce different results.
A shuffling :class:`~aimz.utils.data.ArrayLoader` that you create keeps its own key, which each pass advances and which a method's ``rng_key`` does not reset (see :doc:`user_guide/dataloader`).
Under the default ``shard_axis="obs"``, the streaming methods draw each batch with its own key, so their results also depend on ``batch_size`` and the number of devices; under ``shard_axis="draw"`` they depend on neither.
When ``batch_size`` is not given, the automatic choice can also depend on the machine's CPU count, so pass ``batch_size`` explicitly to reproduce results across machines.
A predictive output records the key and the batching that its draws depend on in the attributes of its group (see :ref:`output-attributes`).
To fully reproduce results, log the initial seed along with other artifacts.


.. _faq-dimension-names:

Why do some methods return :external:class:`~xarray.DataTree`?
--------------------------------------------------------------
A :external:class:`~xarray.DataTree` organizes heterogeneous groups (``posterior``, ``prior_predictive``, ``posterior_predictive``, ``predictions``, ``log_likelihood``) with labeled dimensions and coordinates for I/O, slicing, downstream analysis, and `ArviZ`_ integration.
Trees from the streaming methods are lazy, whereas ArviZ functions operate on in-memory arrays, so call :external:meth:`~xarray.DataTree.load` on the tree (or on a reduced summary when the full tree does not fit in memory) first.
To get a plain dictionary instead, pass ``return_datatree=False`` to on-batch methods such as :meth:`~aimz.ImpactModel.predict_on_batch` or to :meth:`~aimz.ImpactModel.sample`.

Site dimensions after ``chain`` and ``draw`` are named from a kernel trace as follows:

* **Plates and event dimensions:** Dimensions enclosed by a :external:class:`~numpyro.primitives.plate` take the plate's name (for example, ``obs``), and remaining dimensions default to ``<site>_dim_<i>`` numbered from zero (so a site of shape ``(obs, 3)`` has dimensions ``obs`` and ``<site>_dim_0``).
  Sample sites can name their event dimensions via ``infer={"event_dims": [...]}``; deterministic sites do not take ``infer`` and keep the default names for non-plate axes.
* **Name conflicts:** Invalid or conflicting names—a plate named ``chain`` or ``draw``, a dimension sharing a site's name, more ``event_dims`` than available axes, or one dimension name with two different lengths in the same group—fall back to ``<site>_dim_<i>`` with an :class:`~aimz.OutputWarning`.
  If a default ``<site>_dim_<i>`` name itself collides with another site in the group, it skips to the next free index with an :class:`~aimz.OutputWarning`.
* **Control flow:** Sample sites inside :external:func:`~numpyro.contrib.control_flow.scan` always use default dimension names (ignoring ``infer={"event_dims": ...}`` with an :class:`~aimz.OutputWarning`).
  When a kernel has a sample site inside ``scan``, deterministic sites inside ``scan`` or :external:func:`~numpyro.contrib.control_flow.cond` also keep default names.
  When ``scan`` records deterministic sites only, enclosing plate names shift onto the leading time axis if the step count matches every enclosing plate size, and otherwise fall back to defaults.
* **When plate names are traced:** Fitting, prior predictive sampling, and each array-input predictive call with a new combination of argument names and static values trace the kernel to record plate names.
  On a fresh model populated via :meth:`~aimz.ImpactModel.set_posterior_sample`, only data-loader calls made before any array-input trace fall back to default dimension names.


Why do I not see a ``posterior`` group in the output?
-----------------------------------------------------
It appears in the returned :external:class:`~xarray.DataTree` only if posterior samples are available (fitted or injected).


Where is the persistent output written?
---------------------------------------
Persistent-store outputs (the streaming methods' default) are written under the directory passed via ``output_dir``.
If ``output_dir=None``, a temporary directory is created (accessible via :attr:`~aimz.ImpactModel.temp_dir`) and removed when the model is cleaned up (either explicitly with :meth:`~aimz.ImpactModel.cleanup` or when the instance is garbage collected).
The returned :external:class:`~xarray.DataTree` records the call's artifact path in an ``artifact_path`` attribute on both the root tree and the group node; its parent is the ``output_dir`` (or temporary root) it was written under.
Calls made with ``store="memory"`` write nothing and return a Dask-backed tree whose chunks live in host memory, with no ``artifact_path`` attribute, and leave :attr:`~aimz.ImpactModel.temp_dir` untouched.


Does serialization persist the posterior samples?
-------------------------------------------------
Yes.
Pickling (or MLflow integration via :mod:`aimz.mlflow`) preserves the posterior samples (if set) and the cached :class:`~aimz.model.KernelSpec`, so re-fitting is unnecessary upon load.
See :doc:`user_guide/model_persistence` or :doc:`user_guide/mlflow` for more details.
