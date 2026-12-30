Interventions & Effect Estimation
=================================
Interventions let you explore how a model's predictions change when specified variables are set to chosen values.
You can use them with prior predictive sampling to explore the implications of your assumptions, or with posterior predictive sampling to incorporate what the model has learned from data.
For prior or posterior predictive scenarios, :meth:`~aimz.ImpactModel.estimate_effect` computes the difference between a baseline and an intervention scenario while preserving the individual draws.


Interventions
-------------
The ``intervention`` argument maps sample site names to replacement values, for example ``{"z": 0.0}``.
The predictive methods apply this mapping through NumPyro_'s :external:class:`~numpyro.handlers.do` effect handler, so downstream computations—including deterministic sites—use the specified values without requiring changes to the kernel.
You can intervene on multiple sites in the same call.

Keep three :external:class:`~numpyro.handlers.do` behaviors in mind:

* **Intervened return sites:** A site named in ``intervention`` that is also returned (such as the output site by default) comes back with its own draws rather than the replacement value, as :external:class:`~numpyro.handlers.do` records it—its posterior draws if the posterior holds the site, or the observed data or fresh draws otherwise.
  The call emits an :class:`~aimz.OutputWarning`, and its contrast in :meth:`~aimz.ImpactModel.estimate_effect` is zero or noise; omit the intervened site from ``return_sites`` and read the effect from downstream sites instead.
* **Sites inside scan:** NumPyro's ``do`` handler does not reach sample sites inside a :external:func:`~numpyro.contrib.control_flow.scan` body, so intervening on one changes no draw and emits no warning.
  Pass such a treatment as a keyword argument of the kernel and route it to the output through deterministic computations in the body (feeding it only into the distribution of a latent site inside ``scan`` changes nothing either).
* **Sites already wrapped in do:** Naming a site that the kernel itself sets with :external:class:`~numpyro.handlers.do` causes two ``do`` handlers on the same site to recurse in NumPyro_ and raise a ``RecursionError``; remove the kernel's ``do`` or pass the value as a keyword argument.

Replacement values must broadcast to the shape expected by downstream computations.
A scalar sets a site to the same value for every observation, whereas an array whose leading axis matches ``len(X)`` sets one value per observation (for example, shape ``(N,)`` for a length-``N`` site) and is batched and sharded alongside an array ``X``.
Any other value—and every value when ``X`` is a data loader—is applied whole to each batch; if a global site's leading axis happens to equal ``len(X)``, pass ``shard_axis="draw"`` or use an ``*_on_batch`` method so it is applied whole.
Because an intervention value is shared across draws, passing one entry per draw usually raises a shape error (or is misread as per-observation when ``num_samples == len(X)``).
To modify a single component of a vector site while keeping posterior draws for the rest, pass the adjustment as a keyword argument applied inside the kernel or update the posterior via :meth:`~aimz.ImpactModel.set_posterior_sample`.

The choice of predictive method determines how the remaining sites are sampled and where results appear in the returned :class:`~xarray.DataTree`:

* **Prior predictive:** :meth:`~aimz.ImpactModel.sample_prior_predictive` and :meth:`~aimz.ImpactModel.sample_prior_predictive_on_batch` sample from the model's priors without requiring a fitted model.
  Results are stored in ``prior_predictive``.
* **Posterior predictive:** :meth:`~aimz.ImpactModel.predict` and :meth:`~aimz.ImpactModel.predict_on_batch` use the stored posterior samples, as do their :meth:`~aimz.ImpactModel.sample_posterior_predictive` and :meth:`~aimz.ImpactModel.sample_posterior_predictive_on_batch` counterparts.
  Results are stored in ``posterior_predictive`` when ``in_sample=True`` and in ``predictions`` when ``in_sample=False``.

Suppose the kernel defines a sample site named ``z`` that influences the outcome.
Before fitting, you can explore the model's prior predictions with ``z`` fixed at zero:

.. code-block:: python

    im = ImpactModel(model, ...)  # Supply the inference configuration.
    prior = im.sample_prior_predictive_on_batch(X, intervention={"z": 0.0})

After fitting, the same mapping applies the intervention while using posterior samples for the remaining latent sites.
Here, the baseline holds ``z`` at one and the modified scenario holds it at zero, both drawn with the same key:

.. code-block:: python

    im.fit_on_batch(X, y)

    key = random.key(1)
    baseline = im.predict_on_batch(
        X,
        intervention={"z": 1.0},
        in_sample=False,
        rng_key=key,
    )
    modified = im.predict_on_batch(
        X,
        intervention={"z": 0.0},
        in_sample=False,
        rng_key=key,
    )

.. note::

   Keep these blocking behaviors in mind (see :doc:`estimands` for routing effects through deterministic computations):

   * **Blocked interventions:** A downstream latent site keeps its posterior draws, and a site named in ``condition`` between the intervened site and the output keeps its conditioned value, blocking the intervention and emitting an :class:`~aimz.OutputWarning`.
     The warning does not fire when the intervention is blocked inside a :external:func:`~numpyro.contrib.control_flow.scan` body, or, for an intervened site whose data are supplied, when the output is inside one.
   * **Unwarned zero effects:** A change to ``X`` or a keyword argument that reaches the output only through posterior-fixed or conditioned sites—or an intervention whose only path runs through a non-intervened observed site whose data are supplied—produces an effect of zero without a warning.
   * **Partial paths:** If such a change, or an intervention that a latent or conditioned site blocks, also reaches the output by another path, the effect comes from that path alone, again without a warning.
   * **Data loaders:** A data loader cannot trace its own arguments ahead of time and relies on the site graph merged from earlier traces, so batches that take a different trace than an earlier call can miss the warning or emit it wrongly.
     On a model whose posterior was set with :meth:`~aimz.ImpactModel.set_posterior_sample` rather than fitted, a data loader therefore misses the blocked-intervention warning before any call traces the kernel, and can still miss it afterward if every trace so far records the output as a deterministic site.


Effect Estimation
-----------------
The :meth:`~aimz.ImpactModel.estimate_effect` method compares two predictive scenarios by computing their elementwise difference (``intervention - baseline``).
It accepts scenarios in ``posterior_predictive``, ``predictions``, or ``prior_predictive``, and requires a fitted model only to generate a scenario from an argument dictionary.
The returned :class:`~xarray.DataTree` contains the differences in the shared predictive group, preserving the ``chain`` and ``draw`` dimensions, and includes the stored posterior samples when available, except for prior predictive scenarios.

One baseline and one intervention scenario must be provided, either eagerly (``output_baseline`` / ``output_intervention``) or lazily through argument dictionaries (``args_baseline`` / ``args_intervention``).
Mixing is allowed; for example, a precomputed baseline can be supplied with ``output_baseline`` while the intervention is generated lazily with ``args_intervention`` (or the reverse).
Use the same predictive group, variable sets, and shapes for both scenarios so their draws can be compared.
Scenarios with no predictive group or no site in common raise a ``ValueError``.
Scenarios drawn by the same method with the same ``rng_key`` are paired: they use the same random numbers, so their draws differ only through the intervention.
Pass the data of an observed site in both scenarios or in neither.
A site that only one of them draws shifts the random numbers of every site after it, so the output, and under the prior every later latent site, is unpaired without a warning.
Two lazily generated scenarios share a key automatically; for precomputed or mixed scenarios, pass the same ``rng_key`` to each, as in the examples below.
The method warns if the ``posterior`` groups of the two scenarios hold different samples, as when one scenario was computed before a refit.
It also warns if the output, or any site under the prior, was not drawn in both scenarios with the same key, sharding strategy, and batching, which it reads from the attributes of the scenarios (see :ref:`output-attributes`).
Under the posterior, a deterministic site computed from a site that prediction draws anew, such as an observed site whose data are not passed, the output itself, or a latent site the posterior lacks, is then unpaired too, but is not checked.
A scenario without the group or the attributes, such as a tree built by hand, is not checked.

Eager (precomputed scenarios)::

    effect = im.estimate_effect(
        output_baseline=baseline,
        output_intervention=modified,
    )

Lazy (defer prediction)::

    effect = im.estimate_effect(
        args_baseline={
            "X": X,
            "intervention": {"z": 1.0},
            "in_sample": False,
        },
        args_intervention={
            "X": X,
            "intervention": {"z": 0.0},
            "in_sample": False,
        },
    )

Mixed (precomputed baseline, lazy intervention)::

    effect = im.estimate_effect(
        output_baseline=baseline,
        args_intervention={
            "X": X,
            "intervention": {"z": 0.0},
            "in_sample": False,
            "rng_key": key,
        },
        on_batch=True,
    )

Prior predictive (precomputed scenarios, no fitted model needed)::

    key = random.key(0)
    prior_baseline = im.sample_prior_predictive_on_batch(
        X,
        intervention={"z": 1.0},
        rng_key=key,
    )
    prior_modified = im.sample_prior_predictive_on_batch(
        X,
        intervention={"z": 0.0},
        rng_key=key,
    )
    effect = im.estimate_effect(
        output_baseline=prior_baseline,
        output_intervention=prior_modified,
    )

This gives the effect the model implies before seeing any data.
Pass the same ``rng_key`` to both calls so the two scenarios share their prior draws and differ only by the intervention.

.. note::

   A lazily generated scenario (``args_baseline`` / ``args_intervention``) runs the streaming :meth:`~aimz.ImpactModel.predict` internally with its default persistent store, writing artifacts under the model's temporary directory (unless an ``output_dir`` or ``store`` entry is included in the argument dictionary).
   Because the intermediate trees are not returned, the effect tree's ``artifact_path_baseline`` / ``artifact_path_intervention`` attributes are the only handle to those artifacts; see :doc:`cleanup` for managing them.
   Pass ``on_batch=True`` to compute both scenarios in memory without writing to disk.

The returned :class:`~xarray.DataTree` captures the elementwise difference for every variable present in the predictive group.
Any subsequent summary (e.g. mean, intervals) can be computed using Xarray, ArviZ, or standard NumPy / JAX utilities.
See :doc:`estimands` for common summaries, such as the ATE, ATT, CATE, and relative effect.

.. note::

   :meth:`~aimz.ImpactModel.estimate_effect` computes the predictive contrast between two scenarios under structural interventions, propagating the full posterior (or prior) uncertainty through the difference.
   Whether this contrast admits a causal interpretation depends on the structural assumptions encoded in the model (the kernel): causal identification is a property of the model specification, not the estimation procedure.
   When the user-defined model encodes appropriate causal assumptions, such as conditioning on confounders and specifying correct functional relationships, this contrast corresponds to a causal effect estimate.

See :doc:`../examples/lalonde` for a worked example in which the treatment is a sample site, observed through a keyword argument during fitting and set through ``intervention`` in both scenarios.


Declaring the Causal Scope
--------------------------
aimz derives nothing about identification from a kernel: which inputs are treatments, which variables are downstream of them, and which covariates adjust for confounding are the modeler's assertions.
A :class:`~aimz.CausalCard` records them, so that they travel with the fitted model and a scenario can be compared against them.
Attach it through the ``card`` argument of :class:`~aimz.ImpactModel` or the :attr:`~aimz.ImpactModel.card` property; :meth:`~aimz.ImpactModel.describe` returns it as plain values, and :func:`~aimz.mlflow.save_model` records it under the ``aimz`` flavor of the ``MLmodel`` file, where it can be read without unpickling the model.
The card declares what the kernel cannot state, such as what a feature of an input means; what the kernel does state, the distribution of each site and the sample sites and arguments it is computed from, :meth:`~aimz.ImpactModel.describe` derives from a trace and reports beside the card.
A treatment maps its name to the inputs it spans, for a treatment recorded in several features, so that a scenario over them is one scenario; a sequence of names declares each as a treatment of its own.
When a card is set on a model whose kernel has been traced, the names the treatments span and the unit name are checked against the declared features, the input ``X``, the kernel's keyword arguments and its sample sites; a card given before the first trace is not checked.
In a card, a feature of the input is named through ``features``, not as ``X[i]``.
The other fields are free, since a label an effect is grouped by need not reach the kernel.
Suppose the input holds four features, of which the first two record one treatment:

.. code-block:: python

    from aimz import CausalCard, ImpactModel

    card = CausalCard(
        features=["t_1", "t_2", "w", "z"],
        treatments={"t": ["t_1", "t_2"], "w": ["w"]},
        post_treatment=["g"],
        adjustment=["z"],
        extra={"design": "within-unit"},
    )
    im = ImpactModel(model, ..., card=card)  # Supply the inference configuration.

:meth:`~aimz.ImpactModel.build_scenario` constructs an intervention scenario from a baseline argument dictionary by editing named inputs in copies of the arrays (leaving the baseline untouched and preserving each input's dtype):

* Address a card treatment (which updates every input it spans), a declared feature name (or ``X[i]`` when no features are declared), ``X`` itself, or a keyword array.
* Pass either a replacement value (cast to the input's dtype) or a callable mapping current values to new values, and optionally pass ``observations`` (a boolean mask or integer indices) to restrict edits along the leading axis.

:meth:`~aimz.ImpactModel.check_scenario` compares the baseline and intervention argument dictionaries against the card and the baseline data without running predictions (call it before :meth:`~aimz.ImpactModel.estimate_effect`, which does not run the check automatically):

* **Changes and scope:** Reports which inputs differ and the share of observations changed (``changed``), plus any changed inputs not covered by declared treatments (``undeclared``) and any grouping variables in ``by`` declared post-treatment (``post_treatment``).
  Undeclared changes (when the card declares treatments) or post-treatment grouping variables emit a :class:`~aimz.ScopeWarning`.
* **Extrapolation and support:** Reports the share of changed observations outside the baseline scenario's observed range (``extrapolation``) and the share whose treatment presence pattern appears in the baseline scenario (``support``).
  Both metrics compare against the supplied baseline scenario rather than the training data, and presence means any value other than zero (or other than the value specified in ``absent`` when preprocessing shifted zero).
* **Presence-pattern grouping:** By default, ``pattern`` forms one group per card treatment across the per-observation scalar inputs it spans (with ``X`` expanding to its features), counting a group as present when any of its inputs is present; if no card treatments apply, each changed per-observation scalar input forms its own group.
  Pass ``pattern`` explicitly to combine related inputs into a single group, since splitting a multi-column treatment across separate groups makes ``support`` artificially small.
* **Site overrides:** Setting a site via ``intervention`` or ``condition`` in only one scenario—or to differing values that are not both per-observation arrays—marks every observation as changed and supersedes any keyword array of the same name; supply per-observation arrays in both scenarios to compare observation by observation.

Every returned metric is a descriptive fact about the scenarios and baseline data; deciding whether a share is acceptable remains the caller's judgment, and passing these checks does not establish causal identification.

.. code-block:: python

    args = {"X": X}
    scenario = im.build_scenario(args, {"t": 0.0})  # t absent, in both of its features
    report = im.check_scenario(args, scenario)
    report["changed"], report["extrapolation"], report["support"]
    effect = im.estimate_effect(args_baseline=args, args_intervention=scenario)
