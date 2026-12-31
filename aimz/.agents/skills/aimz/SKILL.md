---
name: aimz
description: >-
  Use whenever code imports `aimz` or mentions `ImpactModel`, `estimate_effect`, or
  `aimz.mlflow`, and whenever a treatment effect, lift, impact, or a what-if or
  counterfactual scenario is to be computed with a model built on aimz, even if the
  request names none of its methods. Covers what aimz requires of the NumPyro model it
  wraps, call defaults for an agent, how to express a scenario and keep two scenarios
  paired, how to summarize an effect, the mistakes that return a number without an
  error, and when not to report an effect. aimz changes between minor releases, so
  read this file instead of relying on memory of its API.
---

# aimz

aimz wraps a NumPyro model that the user writes, called the kernel, in one class, `ImpactModel`. It fits the kernel, draws predictions into an `xarray.DataTree`, and subtracts two scenarios with `estimate_effect`. It ships no model, does not check that a fit converged, and does not decide whether a contrast is causal.

This file ships inside the installed package and describes the version that `aimz.__version__` reports. Documentation: https://aimz.readthedocs.io, with an index for agents at https://aimz.readthedocs.io/stable/llms.txt.

## The calls in order

The kernel and the inference object are the user's to write with NumPyro. aimz adds the calls around them:

```python
import jax
import numpy as np

from aimz import ImpactModel


def model(X, trt, y=None): ...  # the kernel


im = ImpactModel(model, rng_key=jax.random.key(0), inference=...)  # SVI or MCMC
im.fit_on_batch(X, y, trt=trt, progress=False)

shared = {"X": X, "return_sites": "mu", "store": "memory", "progress": False}
effect = im.estimate_effect(
    args_baseline={**shared, "trt": np.zeros(len(X))},
    args_intervention={**shared, "trt": np.ones(len(X))},
)
ate = effect.posterior_predictive["mu"].mean("obs").load()  # one value per draw
lower, upper = ate.quantile([0.025, 0.975]).to_numpy()
```

Here the treatment `trt` is a keyword argument of the kernel, and `mu` is a deterministic site inside `plate("obs", ...)`. The tutorial at https://aimz.readthedocs.io/stable/examples/tutorial.html runs such a sequence on simulated data with a known effect. Real data have no truth to compare with, so when the result matters, first run the same kernel and scenario code on simulated data.

## What aimz requires of a kernel

- **Signature.** The kernel takes the input as `X` and the output as `y=None`, or under names set with `param_input` and `param_output`. The methods, and the argument dictionaries of `estimate_effect`, take them as `X` and `y` whatever the kernel calls them; data loader batches and the keyword arguments of `sample` use the kernel's names. A kernel without covariates takes another per-observation array as its input.
- **Output.** A sample site named after the output argument and observed through it (`obs=y`); mask missing outputs in its distribution with `d.mask(mask)`. A `factor` term named after the output has nothing to draw, so record the output from a generative form when `y` is None. Otherwise calls return it with an empty last axis, and with the default store the streaming methods raise.
- **Keyword arguments.** Other data are keyword arguments of the kernel, passed by name in every call: `im.fit_on_batch(X, y, trt=trt)`, `im.predict(X, trt=trt)`. A method's own parameters, such as `intervention`, `condition`, `store`, and `rng_key`, never reach the kernel, so give no kernel argument those names.
  - An array, list, or tuple as long as `X` is per observation and batched with `X`; any other array, and any dictionary, is passed whole. Give each per-observation array its own argument. To pass whole an array that is as long as `X` by chance, wrap it in a dictionary, or bind it with `functools.partial` into the kernel given to the `ImpactModel`, the inference object, and any autoguide.
  - A Python number, boolean, or string is static: each new value compiles the kernel again, so pass a value that changes between calls as an array. Pass a count that sizes a site, such as the number of groups, as a Python int, with its fitted value at prediction.
- **Independent observations.** Each observation is computed from its own inputs alone: a minibatch `fit` trains on shuffled batches, and the streaming methods (`predict`, `sample_prior_predictive`, `log_likelihood`) split the observations into batches and across devices. Sites recorded by `scan` or `cond` are detected: the streaming methods rerun an array input under `shard_axis="draw"`, which keeps the observations whole and in order, with a `PerformanceWarning`. With a data loader they warn with `OutputWarning` instead, but only once a call has traced the kernel; after `set_posterior_sample` on a new model, make one call with an array input first. Computing across observations with array operations or `jax.lax.scan`, as a cumulative sum, a lag, a mean that another site reads, or a position from `jnp.arange(X.shape[0])`, is not detected.
- **Latent sites per observation.** A latent site sampled once per observation, or sized by the number of observations such as a random walk's increments, keeps `predict` and `log_likelihood` from splitting an array input: where they would, they rerun under `shard_axis="draw"` with a `PerformanceWarning`.
  - A minibatch `fit` warns with `FitWarning` for such a site in the output's plate when the guide keeps a value per position or plate index, as `AutoNormal` does, rather than computing it from the batch. A site in another plate, such as a random walk's increments, or drawn as one event padded or offset from the observations, trains on batches without a warning. Fit such a kernel with `fit_on_batch`, or with a `batch_size` covering the data and `epochs` set to the number of steps.
  - Its draws belong to the fitted observations. An array input with another number of observations raises, unless the site is intervened on. One with the same number silently reuses the fitted values, and so does a data loader, or an array input the kernel cannot run on whole, whose batches give each device the fitted number. A data loader over the fitted observations raises when its batches or the devices split them; pass them as an array.
  - To predict new observations, draw the site from its prior. If other latent sites remain, set a posterior without it. Once the kernel has been traced, as on a fitted model, that warns with `OutputWarning`, and under the error filter from the defaults below it raises without setting anything, so make that one call inside `warnings.catch_warnings()` after `warnings.simplefilter("ignore", aimz.OutputWarning)`. If it is the only latent site, use `sample_prior_predictive` instead, which runs `param` sites at their initial values; with learned `param` sites, pass the site's draws for the new observations to `set_posterior_sample`.
  - Inside a `scan` body, the site follows NumPyro's `scan`, intervened on or not: fewer observations than fitted raise, and more take the fitted values for the leading observations and draw the rest.
- **Shared sites the posterior lacks.** Prediction draws from its prior a site that the posterior lacks and the call neither sets nor passes data for, such as the effects of new groups or a shock that only a forecast samples. If the site has no observation axis, `predict` keeps an array input whole so that the observations share each draw: where it would split them into several batches or across devices, it reruns under `shard_axis="draw"` with a `PerformanceWarning`. A data loader cannot: every batch and device draws its own values, so averages over observations vary too little, without a warning. Pass the input as an array, or add draws of the site with `set_posterior_sample`.
- **A site to report.** Record the quantity to report, such as the expected outcome, in a `deterministic` site inside the plate over the observations. It is returned by default, an effect read from it carries no simulation noise, and its observation dimension takes the plate's name.
- **Inference.** With `MCMC`, fit with `fit_on_batch`; `fit` trains `SVI` on minibatches, and with its defaults takes a single step on an array input. For a minibatch `fit`, scale each batch to the whole data with a plate whose `size` is the number of observations and whose `subsample_size` is `X.shape[0]`. `FitWarning` flags an unscaled output when a site outside its plate, such as a global latent, weighs against it. It skips an output with a per-observation scale other than one, such as weights, so scale that output yourself. For other inference, such as `MCMC.run` with `extra_fields` or `SteinVI`, run it natively and pass its draws to `set_posterior_sample` with `num_chains` set to the chains or particles. A model that only takes such draws is created without `inference`; its `fit`, `fit_on_batch`, `train_on_batch`, and `sample` then raise a `TypeError`. A custom guide takes the kernel's arguments under the same names.

## Defaults for an agent

Use these unless the task says otherwise.

- Turn the warning categories that concern correctness into errors before the first aimz call:

  ```python
  import warnings

  import aimz

  warnings.simplefilter("error", aimz.FitWarning)
  warnings.simplefilter("error", aimz.OutputWarning)
  warnings.simplefilter("error", aimz.ScopeWarning)
  ```

  `PerformanceWarning` concerns only speed or memory and can stay a warning.
- Pass `store="memory"` to the streaming methods and in the argument dictionaries of `estimate_effect`. By default each call writes Zarr to a temporary directory that the model owns, and reading the result after `im.cleanup()`, or after the model is garbage-collected, raises. The `*_on_batch` methods and `estimate_effect(..., on_batch=True)` also work in memory, for a small input; they take neither `store` nor `progress`. A result no longer referenced keeps its arrays until Python's garbage collector runs; in a loop over large results, call `gc.collect()` in each iteration.
- Pass `progress=False` to `fit`, `fit_on_batch`, and the streaming methods. An `MCMC` object prints its own bar unless created with `progress_bar=False`.
- Pass `return_sites` with the deterministic site to report; by default a call returns the output and every deterministic site, for every draw and observation.
- Pass `rng_key=jax.random.key(seed)` to a call whose result has to be repeatable, and the same key in both argument dictionaries of `estimate_effect`. Without it each call advances the model's key, so a repeated call draws the output anew. Under the default `shard_axis="obs"`, a streaming method's draws of the output also depend on `batch_size` and the number of devices; pass `batch_size` too, or use `shard_axis="draw"`. A deterministic site computed from the posterior draws and the inputs alone changes with none of these.
- Give the inputs as NumPy or JAX arrays with the observations on the leading axis. Trees from the streaming methods are lazy: reduce first, then `.load()` the result.

## Where the treatment lives

Find out first how the kernel receives the treatment. `im.describe()` lists the kernel's arguments and sites, each with its kind, its distribution, and the `upstream` sample sites and array `arguments` it is computed from, the chain through which an edit reaches the output. `None` there means dependencies were not derived (whereas `[]` means traced with no upstream sample sites or array arguments). That holds for a site that `scan` or `cond` records, and for every site until this version traces the kernel. After `set_posterior_sample` on a new model, or loading a model fitted with an earlier version, a predictive call with an array input traces it. A site computed from a `scan` or `cond` site can list, in its place, everything that enters that `scan` or `cond`, whether or not it feeds the site. `param` sites are not listed; after an `SVI` fit their values are in `im.vi_result.params`.

| The treatment is | Express a scenario by |
|---|---|
| a sample site of the kernel | `intervention={"<site>": value}` |
| a keyword argument of the kernel | passing another value for that argument |
| part of `X` | `im.build_scenario(args, {"<treatment or feature>": value_or_callable}, observations=mask)`, which edits the features the card's treatment spans in a copy of `X`; preprocessing done outside the kernel is not repeated, so the kernel has to take the features as they are edited |

`intervention` takes sample sites only. Naming a kernel argument or a deterministic site raises; unless the name is misspelled, the treatment belongs to another row of the table. Naming a site that the kernel already sets with its own `handlers.do` raises a `RecursionError`; remove that `do`, or pass its value as a keyword argument. A scalar sets every observation, and an array as long as `X` sets one value per observation. A value is shared by every draw, so to change one component of a vector site and keep the draws of the others, pass the change as a keyword argument that the kernel applies to that component. An intervened site that is also returned, as the output is by default, comes back with its own draws, not the set value, so its effect is zero or noise; the call warns with `OutputWarning`. Leave it out of `return_sites` and read the effect from the sites downstream of it.

A change carries no effect when its path to the output is blocked:

- A latent sample site downstream keeps its posterior draws and does not pass the change on. `predict` and `predict_on_batch`, and so `estimate_effect`, warn with `OutputWarning` when an intervention reaches the output only through such sites or sites named in `condition`. With no warning, the effect is exactly zero when a keyword argument or a part of `X` reaches the output only through such sites, or when an intervention's only path runs through an observed site that is not intervened on and whose data are passed. If the change also reaches the output by another path, the effect comes from that path alone, again with no warning. Route the path through deterministic computations.
- A sample site inside a `scan` body is not intervened on at all (see the mistakes below). On a `scan` kernel the warning above also misses a path through a latent site in the body and, for an intervened observed site, an output inside the body. A keyword argument read only into the distribution of a latent site in the body changes nothing either.

## Effects

`estimate_effect` returns intervention minus baseline for every returned site, chain, draw, and observation, in the scenarios' predictive group: `posterior_predictive`, `predictions` when drawn with `in_sample=False`, or `prior_predictive`.

- **Pairing.** Scenarios given as argument dictionaries are drawn with one key, so they differ only through the treatment; if either sets `rng_key`, set the same one in both. Precomputed `output_baseline` and `output_intervention` are paired only when both come from the same method with the same `rng_key`, `shard_axis`, and `batch_size`; unpaired, the average effect barely moves, but unit-level effects and their intervals become far too wide. `OutputWarning` flags unpaired draws of the output, or of every site under the prior, and a baseline computed before a refit. Pass an observed site's data in both scenarios or in neither; otherwise the output, and under the prior every latent site sampled after it, is unpaired without a warning. Under the posterior, a deterministic site computed from a site that prediction draws anew, such as an observed site whose data are not passed, the output, or a latent site the posterior lacks, is unpaired too but not flagged.
- **Scope.** `estimate_effect` does not compare the scenarios with the card, so `ScopeWarning` comes only from `im.check_scenario(args_baseline, args_intervention)`; run it first, as described under Loading a fitted model.
- **Summaries.** Average or sum over the observation dimension within each draw, then take the mean and quantiles over `chain` and `draw`. For a subgroup, select its observations first, as in `.isel(obs=mask)`.
- **Dimension names.** A dimension takes the name of the plate around the site, such as `obs`; one outside any plate is named `<site>_dim_<i>`, so arithmetic between two sites that share no plate broadcasts to every pair of entries. In a kernel with a sample site inside a `scan` body, the sites `scan` records, and deterministic sites inside `cond`, keep the default names. In a kernel whose `scan` bodies record deterministic sites only, those sites lack the plate name on the plate axis. Their leading time axis takes it when the number of steps equals the plate size, so do not align them with other sites by name.
- **Relative effects.** A relative effect is a ratio of the scenarios' per-draw totals, not the mean of unit-level ratios. `estimate_effect` only subtracts, so predict both scenarios with one `rng_key`, sum each over the observations, and divide.

## Loading a fitted model

- A pickled model loads with `cloudpickle.load`. A kernel defined in a module is stored by reference, so that module has to be importable; one defined in `__main__` is stored with the model.
- A model saved or logged through `aimz.mlflow` loads with `aimz.mlflow.load_model(uri)`, which returns the `ImpactModel`. `mlflow.pyfunc.load_model(uri)` only predicts, and with a signature it drops what the signature does not record, such as `intervention`, so do not build scenarios on it. `mlflow.models.Model.load(uri).flavors["aimz"].get("causal_card")` reads the declared card without unpickling the model (`None` without one).
- `im.describe()` also tells whether the model holds posterior draws and returns the declared `card`: features, treatments with the inputs each spans, outcome, unit, post-treatment variables, adjustment set, and `extra`. The card is the modeler's declaration of what the kernel cannot state, such as what a feature means; only the relations of the sites are derived.
- Build the intervention scenario with `im.build_scenario(args_baseline, changes, observations=...)` rather than by editing arrays. `changes` maps a treatment of the card, a feature by its declared name (or `X[i]` without declared features), `X`, or a keyword array to a value or to a callable of its current values; `observations` limits the change to a mask or indices. It copies what it edits, keeping each input's data type.
- Before estimating an effect, run `im.check_scenario(args_baseline, args_intervention, by=..., pattern=..., absent=...)`, so that an error filter on `ScopeWarning` stops before the draws; `estimate_effect` does not compare the scenarios with the card. It predicts nothing and returns facts; the project sets the thresholds.
  - `changed` gives the share of observations each changed input changes. `undeclared` lists the changes no declared treatment spans; it is empty, and nothing warns, without a card or declared treatments. `post_treatment` gives the names in `by` (grouping variable to labels) that the card declares post-treatment.
  - `extrapolation` gives the share of changed observations outside the range the baseline observes, and `support` the share whose presence pattern over the groups of `pattern` occurs in the baseline. Both use the baseline passed, not the fitted data, so when the baseline itself sets the treatment, check each scenario against the observed arguments.
  - The default groups are the card's treatments, each over the inputs it spans that hold one scalar per observation (`X` standing for its features), else each such changed input alone. Pass `pattern` only to regroup, keeping inputs that belong together, such as the features of one treatment, in one group, or support comes out small for no reason. `absent` gives the value that means absence, as the input holds it, where preprocessing moved the zero.
  - A site that `intervention` or `condition` sets in one scenario only, or to differing values that are not both arrays over the observations, has changed on every observation, and a keyword array of its name no longer stands for it. Set it to an array over the observations in both scenarios to compare it observation by observation.

## Mistakes that return a number

None of these raises an error or an aimz warning.

| Mistake | What happens | Do instead |
|---|---|---|
| Training `SVI` for too few steps | A narrow interval around a wrong effect; only a non-finite loss warns. | Check that `im.vi_result.losses` has stopped falling; another `fit` or `fit_on_batch` call continues the training. |
| Calling `fit` or `fit_on_batch` again to start over | The training continues from the state it had reached. | Create a new `ImpactModel`. |
| Refitting with a keyword argument that adds a latent site, such as a switch that turns on an intercept | Under `SVI` the state has no guide parameters for the site, so the posterior lacks it and prediction draws it from its prior; only NumPyro's "Found vars in model but not guide" warning hints at it. | Create a new `ImpactModel` with a new `SVI` object and guide; an autoguide keeps the sites of its first call. |
| Fitting `SVI` with `AutoLaplaceApproximation` | aimz draws the posterior by calling the guide, so every draw is the MAP point and intervals carry no latent uncertainty. | Pass `guide.sample_posterior(key, im.vi_result.params, sample_shape=(num_samples,))` to `set_posterior_sample`. |
| Computing across observations in the kernel, as a cumulative sum, a lag, a mean that another site reads, or a position from `jnp.arange(X.shape[0])` | Wrong numbers once the observations are shuffled or split, depending on the input size, `batch_size`, and the number of devices. | Give each observation what it needs as its own input, or keep the observations whole and in order: `fit_on_batch`, the `*_on_batch` methods, `shard_axis="draw"`. |
| Forecasting with a kernel whose recursion reads the output | The recursion runs free at prediction, since the output cannot be passed (intervening on it does not condition the recursion either). | Pass the observed history as `condition={"y": y_observed}` to `predict` or `predict_on_batch`; inside `scan`, a history shorter than `X` conditions the leading steps and forecasts the rest. |
| Reading an enumerated discrete site, such as a mixture assignment, as each observation's class or imputed value, even with the output conditioned | The site comes from its prior given each draw, as from NumPyro's `Predictive` without `infer_discrete`. | Pass its draws from `Predictive(..., infer_discrete=True)` to `set_posterior_sample` with the other posterior sites. |
| Intervening on a sample site inside a `scan` body | A zero effect: NumPyro's `do` does not reach the site, so no draw changes. | Pass the treatment as a keyword argument and add it to the output through deterministic computations in the body. |
| Passing `build_scenario` a fractional value or scale for an integer or boolean input | The value is cast to the input's type: integers truncate toward zero, and booleans take any non-zero value as true. `0.9 * v` turns a count of 1 into 0; `1.05 * v` on counts below 20, or `0.5 * v` on a boolean, returns the baseline and an effect of exactly zero. | Pass the input as floating point in the argument dictionaries. |

## When not to report an effect

Withhold the number and say why when any of these holds:

- A `FitWarning` or an `OutputWarning` came from the fit or a scenario and its cause was not removed.
- The fit was not checked: for `SVI`, `im.vi_result.losses`; for `MCMC`, the sampler's own diagnostics, as in `im.inference.print_summary()`.
- The kernel does not contain the treatment, so no scenario of the fitted model can vary it.
- The scenario sets the treatment far from anything in the data the model was fitted on; only `check_scenario` reports the share of changed observations outside the baseline's range and the support of their presence pattern.
- `check_scenario` warned with `ScopeWarning`, for an undeclared change or a grouping variable declared post-treatment. Report such a contrast as descriptive, or not at all.
- A run of the same kernel and scenario code on data simulated with a known effect did not recover it.
- The request or the project leaves open the baseline, the intervention, the units, the site, or which input holds the treatment and on what scale, and the choice changes the answer. Ask, or state the choice with the number.

With every number that is reported:

- State the two scenarios, the units, the site, and the summary. The sign is intervention minus baseline.
- Call the interval a posterior interval of this model. A mean-field guide such as `AutoNormal` tends to make it too narrow.
- Say that reading the contrast as causal rests on the assumptions written into the kernel, which aimz does not check.
- When the interval includes zero, say that this model and data did not detect an effect, not that there is none.

Passing these checks does not certify a number. They catch known failures and nothing else.
