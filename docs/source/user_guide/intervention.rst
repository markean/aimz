Interventions & Effect Estimation
=================================
Interventions let you explore how a model's predictions change when specified variables are set to chosen values.
You can use them with prior predictive sampling to explore the implications of your assumptions, or with posterior predictive sampling to incorporate what the model has learned from data.
For prior or posterior predictive scenarios, :meth:`~aimz.ImpactModel.estimate_effect` computes the difference between a baseline and an intervention scenario while preserving the individual draws.


Interventions
-------------
The ``intervention`` argument maps sample site names to replacement values, for example ``{"z": 0.0}``.
The predictive methods apply this mapping through NumPyro_'s :external:class:`~numpyro.handlers.do` effect handler, so downstream computations use the specified values without requiring changes to the kernel.
This includes deterministic downstream sites.
You can intervene on multiple sites in the same call.
A site named in ``intervention`` that is also a return site, as the output is by default, comes back with its own draws, as :external:class:`~numpyro.handlers.do` records them, not with the set value: under the posterior predictive, for a site the posterior holds, its posterior draws, with the fitted number of observations for a site with one value per observation, and otherwise the data passed for the site or fresh draws from its distribution.
The call warns about it with an :class:`~aimz.OutputWarning`, and its effect in :meth:`~aimz.ImpactModel.estimate_effect` is zero or noise, so leave it out of ``return_sites`` and read the effect from the sites downstream of it.
A sample site inside the body of :external:func:`~numpyro.contrib.control_flow.scan` is the exception: NumPyro's :external:class:`~numpyro.handlers.do` does not reach it, so an intervention on it changes no draw, and no warning says so.
To vary such a treatment, pass it as a keyword argument of the kernel and add it to the output through deterministic computations in the body; read only into the distribution of a latent site there, it changes nothing either.
A site that the kernel already intervenes on, with a :external:class:`~numpyro.handlers.do` inside or around it, cannot be named in ``intervention``: two ``do`` handlers on one site recurse in NumPyro_, so the call raises a ``RecursionError``.
To vary such a value, remove the kernel's own ``do`` or pass its value as a keyword argument of the kernel.

Values must broadcast to the shape expected by downstream computations.
A scalar sets a site to the same value for every observation, and an array whose leading axis matches the number of observations sets a different value for each observation.
For example, a length-``N`` site can take a replacement array of shape ``(N,)``.
The streaming methods batch and shard such arrays together with an array ``X``, so per-observation interventions also work on inputs processed in several batches.
Any other value is applied whole to every batch, as is every value when ``X`` is a data loader.
The rule goes by shape alone, so a global site whose length happens to equal the number of observations is also treated as per-observation; pass ``shard_axis="draw"`` or use an ``_on_batch`` method to apply it whole.
An intervention value is shared by every draw, so it cannot set a site per draw.
A value with one entry per draw usually fails with a shape error that names no site, but it can also run without one, as when the number of draws equals the number of observations and the value is read as one value per observation.
To change one component of a vector site and keep the posterior draws of the others, pass the change as a keyword argument that the kernel applies to that component, such as a factor on one coefficient, or set edited posterior draws with :meth:`~aimz.ImpactModel.set_posterior_sample`, which replace the fitted ones until set again.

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

After fitting, the same mapping applies the intervention while using posterior samples for the other latent sites.
A latent site downstream of the intervened one keeps its posterior draws and does not pass the intervention on, which :meth:`~aimz.ImpactModel.predict` warns about with :class:`~aimz.OutputWarning`; :doc:`estimands` shows how to write the kernel so that the path runs through deterministic computations.
On a kernel built on :external:func:`~numpyro.contrib.control_flow.scan`, the warning does not fire when that path runs through a latent site inside the body, nor, for an intervened site that is observed, when the output is a site inside the body.
A keyword argument or ``X`` that reaches the output only through a latent site that keeps its posterior draws, and an intervention whose only path to the output runs through an observed site that is not intervened on and whose data are passed, change nothing either, and no warning says so: the effect is exactly zero.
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


Effect Estimation
-----------------
The :meth:`~aimz.ImpactModel.estimate_effect` method compares two predictive scenarios by computing their elementwise difference (``intervention - baseline``).
It accepts scenarios in ``posterior_predictive``, ``predictions``, or ``prior_predictive``, and requires a fitted model only to generate a scenario from an argument dictionary.
The returned :class:`~xarray.DataTree` contains the differences in the shared predictive group, preserving the ``chain`` and ``draw`` dimensions, and includes the stored posterior samples when available, except for prior predictive scenarios.

One baseline and one intervention scenario must be provided, either eagerly (``output_baseline`` / ``output_intervention``) or lazily through argument dictionaries (``args_baseline`` / ``args_intervention``).
Mixing is allowed; for example, a precomputed baseline can be supplied with ``output_baseline`` while the intervention is generated lazily with ``args_intervention`` (or the reverse).
Use the same predictive group, variable sets, and shapes for both scenarios so their draws can be compared.
Scenarios drawn by the same method with the same ``rng_key`` are paired: they use the same random numbers, so their draws differ only through the intervention.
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
A :class:`~aimz.model.CausalCard` records them, so that they travel with the fitted model and a scenario can be compared against them.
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

:meth:`~aimz.ImpactModel.build_scenario` builds the intervention scenario from the baseline's argument dictionary by editing its inputs by name: a treatment of the card, which edits every input it spans, a feature by its declared name, or as ``X[i]`` where no features are declared, the input ``X``, or a keyword array.
A value is cast to the input's data type, which the edited copy keeps, a callable receives the current values and returns the new ones, and ``observations`` restricts the change to some of the observations, as a mask or as indices along the input's leading axis.
The arrays given are never touched, so the baseline stays as it is.
:meth:`~aimz.ImpactModel.check_scenario` takes the two argument dictionaries of :meth:`~aimz.ImpactModel.estimate_effect` and compares them without predicting anything.
It returns the inputs that differ with the share of observations each changes, the changes the card does not declare as treatments, the share of changed observations whose new values lie outside the range the baseline observes, and the support of their presence patterns: the share of changed observations whose pattern of present treatments occurs in the baseline.
Presence means a value other than zero, or other than the value ``absent`` names for an input whose zero moved in preprocessing, so the support says something only about inputs in which a value marks absence.
By default the pattern is made of the card's treatments, each over the inputs it spans that hold an array with one scalar per observation in both scenarios, ``X`` standing for the input's features, and present where one of them is, or, where that leaves no group, as without a card, of the changed inputs that hold one in both, each a group of its own; ``pattern`` regroups the inputs, keeping those that belong together in one group, since a wide pattern makes support small.
A site that ``intervention`` or ``condition`` sets in one scenario only, or to differing values that are not both arrays over the observations, has changed for every observation, and a keyword array of its name then no longer stands for the name, in the pattern or in the extrapolation share; set the site to an array with one value per observation in both scenarios to have it compared observation by observation.
The range and the patterns are those of the baseline scenario, not of the data the model was fitted on.
A change outside the declared treatments, where the card declares any, or grouping by a declared post-treatment variable, warns with :class:`~aimz.ScopeWarning`, which a harness can turn into an error like the other categories.
:meth:`~aimz.ImpactModel.estimate_effect` does not run the check, so call it before the estimate, with ``by`` holding the labels the effect will be grouped by, keyed by name.
Every value is a fact about the scenarios and the data; whether a share is acceptable is the caller's decision, and nothing here establishes that a contrast is causal.

.. code-block:: python

    args = {"X": X}
    scenario = im.build_scenario(args, {"t": 0.0})  # t absent, in both of its features
    report = im.check_scenario(args, scenario)
    report["changed"], report["extrapolation"], report["support"]
    effect = im.estimate_effect(args_baseline=args, args_intervention=scenario)
