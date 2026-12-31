# Changelog

All notable changes to this project will be documented in this file and are best viewed on the [Changelog](https://aimz.readthedocs.io/latest/changelog.html) page.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased

### Fixed

- {meth}`~aimz.ImpactModel.estimate_effect` now raises a `ValueError` when its two scenarios have no site in common, instead of returning an empty effect, and removes the stores of the scenarios it computed when they cannot be compared ([#641](https://github.com/markean/aimz/issues/641)).
- {meth}`~aimz.ImpactModel.predict` with a data loader now raises a `ValueError` when `intervention` names a site the kernel does not sample, instead of ignoring the name when no earlier call has traced the kernel ([#643](https://github.com/markean/aimz/issues/643)).

## [v0.19.0](https://github.com/markean/aimz/releases/tag/v0.19.0) - 2026-12-18

### Added

- {mod}`aimz.testing`, providing a sample kernel, dataset, and model so that API reference examples run as written ([#602](https://github.com/markean/aimz/issues/602)).

### Changed

- {class}`~aimz.utils.data.ArrayLoader` now requires `rng_key` only when `shuffle=True`, and raises a `ValueError` at construction when `rng_key` is missing instead of failing later with a `TypeError` ([#612](https://github.com/markean/aimz/issues/612)).
- The streaming methods now warn with a {class}`~aimz.PerformanceWarning` for a multi-batch {class}`~aimz.utils.data.ArrayLoader` whose `batch_size` is not divisible by the device count, matching array inputs, instead of padding batches silently ([#614](https://github.com/markean/aimz/issues/614)).
- {class}`~aimz.ImpactModel` now accepts `inference=None`, its new default, for a model whose posterior samples are set with {meth}`~aimz.ImpactModel.set_posterior_sample`, instead of requiring an SVI or MCMC object that is never run. On such a model, {meth}`~aimz.ImpactModel.fit`, {meth}`~aimz.ImpactModel.fit_on_batch`, {meth}`~aimz.ImpactModel.train_on_batch`, and {meth}`~aimz.ImpactModel.sample` raise a `TypeError`, and {meth}`~aimz.ImpactModel.describe` reports `inference` as `None` ([#622](https://github.com/markean/aimz/issues/622)).

### Fixed

- The streaming predictive methods now cap the recorded `batch_size` attribute for an {class}`~aimz.utils.data.ArrayLoader` at its observation count, matching array inputs, instead of recording a larger loader `batch_size` that made {meth}`~aimz.ImpactModel.estimate_effect` warn about unpaired scenarios ([#605](https://github.com/markean/aimz/issues/605)).
- {class}`~aimz.utils.data.ArrayLoader` with `shuffle=True` now preserves dataset order when a single batch covers the data, matching {meth}`~aimz.ImpactModel.fit` on array inputs, instead of permuting that batch on every pass and triggering spurious {class}`~aimz.OutputWarning`s or misaligned per-observation guide parameters ([#607](https://github.com/markean/aimz/issues/607)).
- {meth}`~aimz.ImpactModel.fit` now retains a fitted model's loss history and posterior samples when no batch is yielded to draw the posterior from, instead of clearing them before failing ([#609](https://github.com/markean/aimz/issues/609)).
- {meth}`~aimz.ImpactModel.fit` now queries `len()` only on {class}`~aimz.utils.data.ArrayLoader` (showing no total on the progress bar for other loaders) and iterates each data loader once per epoch, instead of letting `tqdm` call `__len__` or invoke `__iter__` twice ([#616](https://github.com/markean/aimz/issues/616)).
- A predictive method that is the first call to trace the kernel now warns with {class}`~aimz.AimzWarning` when a posterior set with {meth}`~aimz.ImpactModel.set_posterior_sample` on an untraced model holds sites that the trace does not record (such as a misnamed site, whose kernel site is drawn from its prior), instead of keeping them without notice ([#620](https://github.com/markean/aimz/issues/620)).
- {meth}`~aimz.ImpactModel.train_on_batch` now raises a `TypeError` under MCMC inference and leaves the model unchanged, matching {meth}`~aimz.ImpactModel.fit`, instead of failing with an `AttributeError` that could leave the model's key advanced ([#624](https://github.com/markean/aimz/issues/624)).
- The streaming posterior predictive methods now draw a site without an observation axis that the posterior lacks once per draw across all observations, instead of anew for each batch and device (which silently made intervals for averages over observations too narrow). Where the input would be split into several batches or across devices, the call reruns under `shard_axis="draw"` with a {class}`~aimz.PerformanceWarning`. An input that cannot rerun, such as a data loader, still draws the site anew for each batch and device ([#626](https://github.com/markean/aimz/issues/626)).
- Sampling from the kernel or the guide now takes the leading indices of a plate outside `scan` whose `subsample_size` is the length of an array argument, matching {meth}`~aimz.ImpactModel.log_likelihood`, instead of drawing a random subsample of the whole plate for every draw. Previously, doing so used memory proportional to the draws and the plate's size in the on-batch predictive methods, prior predictive sampling, and posterior draws of a guide with such a plate. A kernel or guide that reads these indices, as an autoguide does for a latent site in the plate, now gets the leading ones ([#628](https://github.com/markean/aimz/issues/628)).
- Calls from several threads now trace kernels, create a model's temporary directory, and split the model's key one at a time instead of at once, which could make them and later calls fail, give several calls the same draws, or, rarely, give wrong results. Fitting, {meth}`~aimz.ImpactModel.sample` under MCMC, and saving a model with {mod}`aimz.mlflow` can still clash with calls in other threads ([#630](https://github.com/markean/aimz/issues/630)).
- The `posterior` group of a returned tree is now always read-only, so an edit in place raises instead of changing the model's posterior samples ([#632](https://github.com/markean/aimz/issues/632)).
- {meth}`~aimz.ImpactModel.build_scenario` now raises a `TypeError` when a callable returns `None`, instead of writing NaN or False into float and boolean inputs. With `observations` it now keeps the other observations at their baseline values when a callable edits in place, instead of changing them ([#634](https://github.com/markean/aimz/issues/634)).
- The posterior predictive methods, and so {meth}`~aimz.ImpactModel.estimate_effect`, now warn with an {class}`~aimz.OutputWarning` when sites named in `condition` block an intervention, as posterior sites do, instead of silently returning draws that do not respond to it. For an array input, the warning now follows the trace with the call's argument names and non-array values instead of the latest trace, which could make it warn when the draws respond or stay silent when they do not ([#636](https://github.com/markean/aimz/issues/636)).
- A persistent-store call now adds a counter to the name of its timestamped subdirectory when another call has taken that name, instead of raising a `FileExistsError` or, rarely, writing into the other call's store, as calls close together could on Windows with Python 3.12 ([#639](https://github.com/markean/aimz/issues/639)).

## [v0.18.1](https://github.com/markean/aimz/releases/tag/v0.18.1) - 2026-11-30

### Added

- Support for Python 3.15.

### Fixed

- {meth}`~aimz.ImpactModel.log_likelihood` now reuses its compiled program on a model without posterior samples (such as one learning only `param` sites) and draws any latent sites from their priors under a fixed seed, instead of recompiling on every call and advancing the model's key ([#569](https://github.com/markean/aimz/issues/569)).
- {meth}`~aimz.ImpactModel.set_posterior_sample` now leaves the stored draw count unchanged when a warning raised as an error rejects the call, and updates {attr}`~aimz.ImpactModel.kernel_spec` and {meth}`~aimz.ImpactModel.describe` on repeated calls before the kernel is traced ([#571](https://github.com/markean/aimz/issues/571)).
- {meth}`~aimz.ImpactModel.fit` and {meth}`~aimz.ImpactModel.fit_on_batch` with SVI now reset `num_chains` to a single chain, instead of retaining an earlier {meth}`~aimz.ImpactModel.set_posterior_sample` chain count that misshaped or crashed downstream output trees ([#573](https://github.com/markean/aimz/issues/573)).
- {meth}`~aimz.ImpactModel.build_scenario` now reports in its `ValueError` for a non-array entry (such as a scalar treatment) that scenarios edit array inputs only, listing just those inputs and card treatments spanning them instead of all declared treatments ([#575](https://github.com/markean/aimz/issues/575)).
- The streaming predictive methods now warn with a {class}`~aimz.PerformanceWarning` and rerun under `shard_axis="draw"` on a single-observation array input when a return site without an observation axis has leading length one, instead of raising a `NotImplementedError` ([#577](https://github.com/markean/aimz/issues/577)).
- The streaming methods now cap `batch_size` at the array observation count (or draw count under `shard_axis="draw"`), instead of computing and discarding surplus draws under `shard_axis="draw"` or recording an oversized `batch_size` attribute that triggered pairing warnings in {meth}`~aimz.ImpactModel.estimate_effect` ([#579](https://github.com/markean/aimz/issues/579)).
- The streaming methods now detect sites recorded by `scan` or `cond` (or drawn as a single event across all observations) even when those sites appear only for certain call arguments (such as forecasts with `y=None` after fitting), rerunning array inputs under `shard_axis="draw"` with a {class}`~aimz.PerformanceWarning` and warning in minibatch {meth}`~aimz.ImpactModel.fit` instead of splitting observations silently ([#581](https://github.com/markean/aimz/issues/581)).
- {meth}`~aimz.ImpactModel.describe` now retains every argument previously traced as an array in a site's `arguments`, instead of dropping it when a later call passes a scalar ([#583](https://github.com/markean/aimz/issues/583)).
- The predictive methods now re-trace the kernel after an earlier call with the same argument names failed on arrays of different shapes or types, instead of reusing stale site metadata that omitted conditional sites from default return sites, {meth}`~aimz.ImpactModel.describe`, and `intervention` ([#585](https://github.com/markean/aimz/issues/585)).
- The predictive methods now emit an {class}`~aimz.OutputWarning` when `intervention` targets the output site under the default `return_sites` (since the output returns its own draws rather than the intervened value), instead of warning only when `return_sites` names it explicitly ([#587](https://github.com/markean/aimz/issues/587)).
- Warnings emitted during fitting under {func}`~aimz.mlflow.autolog`, non-finite loss checks, and the {mod}`aimz.mlflow` pyfunc wrapper now point to the caller's stack frame as standard Python warnings, instead of being attributed to internal aimz or MLflow frames where MLflow intercepted or muted them ([#589](https://github.com/markean/aimz/issues/589)).
- {func}`~aimz.mlflow.save_model` and {func}`~aimz.mlflow.log_model` now write `requirements.txt` and `constraints.txt` without triggering the `codecs.open()` `DeprecationWarning`, instead of failing when deprecation warnings are treated as errors ([#591](https://github.com/markean/aimz/issues/591)).
- The streaming predictive methods now batch array inputs larger than a subsampling plate's `size` whenever each per-device batch fits the plate (provided no non-aligned array or multi-element sequence is passed whole), matching data loaders instead of failing on the full-input trace ([#593](https://github.com/markean/aimz/issues/593)).
- {meth}`~aimz.ImpactModel.sample_prior_predictive` now traces site dimensions and sizes across the full array input (or first loader batch) when possible, matching {meth}`~aimz.ImpactModel.predict`, instead of tracing a single observation and misclassifying global deterministic sites inside an observation plate ([#595](https://github.com/markean/aimz/issues/595)).

## [v0.18.0](https://github.com/markean/aimz/releases/tag/v0.18.0) - 2026-11-16

### Added

- {class}`~aimz.CausalCard`, an optional declaration of a model's causal scope attached through the `card` argument of {class}`~aimz.ImpactModel`, returned by {meth}`~aimz.ImpactModel.describe`, and recorded by {func}`~aimz.mlflow.save_model` in the `MLmodel` file ([#559](https://github.com/markean/aimz/issues/559)).
- {meth}`~aimz.ImpactModel.build_scenario`, which builds an intervention scenario from a baseline's argument dictionary by editing its inputs by name ([#561](https://github.com/markean/aimz/issues/561)).
- {meth}`~aimz.ImpactModel.check_scenario`, which compares two scenarios against the card and the baseline data without predicting ([#563](https://github.com/markean/aimz/issues/563)).
- {class}`~aimz.ScopeWarning`, issued by {meth}`~aimz.ImpactModel.check_scenario` for a scenario outside the scope the card declares ([#563](https://github.com/markean/aimz/issues/563)).

### Changed

- {meth}`~aimz.ImpactModel.describe` now reports for each site the name of the distribution it samples and the `upstream` sample sites and array `arguments` of the kernel that its distribution or its deterministic value is computed from, derived from a trace of the kernel, instead of only its kind, dimension names, and draw shape ([#555](https://github.com/markean/aimz/issues/555)).

### Fixed

- {meth}`~aimz.ImpactModel.predict` and {meth}`~aimz.ImpactModel.predict_on_batch` now warn about an intervention that cannot reach the output also when an intervened site is observed, instead of only when it is latent ([#557](https://github.com/markean/aimz/issues/557)).

## [v0.17.0](https://github.com/markean/aimz/releases/tag/v0.17.0) - 2026-10-25

### Added

- {meth}`~aimz.ImpactModel.estimate_effect` now accepts outputs of {meth}`~aimz.ImpactModel.sample_prior_predictive`, giving the effect of an intervention under the prior, and no longer requires a fitted model when both scenario outputs are passed in ([#390](https://github.com/markean/aimz/issues/390)).
- {meth}`~aimz.ImpactModel.set_posterior_sample` now takes a `num_chains` argument, so output trees keep the chains of an imported multi-chain posterior instead of holding all draws in one chain ([#395](https://github.com/markean/aimz/issues/395)).
- The pyfunc interface of {mod}`aimz.mlflow` now accepts an integer `seed` through `params`, which sets the sampling key of a call so that served predictions can be reproduced. {func}`~aimz.mlflow.autolog` records the parameter in the logged model's signature ([#398](https://github.com/markean/aimz/issues/398)).
- {meth}`~aimz.ImpactModel.fit` now accepts any data loader that yields batch mappings, not only an {class}`~aimz.utils.data.ArrayLoader`, and iterates it once per epoch ([#400](https://github.com/markean/aimz/issues/400)).
- `aimz.__version__`, read from the installed package metadata ([#411](https://github.com/markean/aimz/issues/411)).
- Custom warning categories—{class}`~aimz.AimzWarning` and its subclasses {class}`~aimz.FitWarning`, {class}`~aimz.OutputWarning`, and {class}`~aimz.PerformanceWarning`—so aimz warnings can be filtered by category while remaining subclasses of `UserWarning` (and `RuntimeWarning` for {class}`~aimz.FitWarning`) ([#407](https://github.com/markean/aimz/issues/407)).
- Predictive outputs now record how their samples were drawn in the attributes of their group: the sampling key and the batching that the draws depend on ([#414](https://github.com/markean/aimz/issues/414)).
- A skill for coding agents now ships inside the package, in `aimz/.agents/skills/aimz/`. See {doc}`user_guide/agents` for how to point an agent at it ([#416](https://github.com/markean/aimz/issues/416)).
- {meth}`~aimz.ImpactModel.describe`, which returns the kernel's arguments, the sites known from the trace or the posterior with their kind and dimension names, and the fitted state, so that a loaded model can be read without running it ([#420](https://github.com/markean/aimz/issues/420)).
- Outputs with `store="persistent"` now record in the Zarr group's attributes the number of chains and the attributes that describe how the draws were made, so an artifact reopened from its files alone splits its chains correctly and a reopened scenario is checked for pairing by {meth}`~aimz.ImpactModel.estimate_effect` like a fresh one ([#424](https://github.com/markean/aimz/issues/424)).
- {meth}`~aimz.ImpactModel.predict`, {meth}`~aimz.ImpactModel.predict_on_batch`, and their `sample_posterior_predictive` aliases now accept a `condition` mapping to fix sample sites (such as observed history in an autoregressive `scan`) during prediction instead of running free; kernel parameters named `condition` must be renamed ([#508](https://github.com/markean/aimz/issues/508)).

### Changed

- The error for an `intervention` that names a site other than a sample site of the kernel now also lists the kernel's sample sites ([#411](https://github.com/markean/aimz/issues/411)).
- Reading a tree from a streaming method with `store="persistent"` after its artifact was removed, for example by {meth}`~aimz.ImpactModel.cleanup` or by the model being garbage-collected, now raises an error instead of returning zeros for every value ([#384](https://github.com/markean/aimz/issues/384)).
- {func}`~aimz.mlflow.autolog` now records the boolean, integer, float, and string keyword arguments passed to the kernel in the logged model's signature, with their training values as defaults, so predictions through the pyfunc interface use those values instead of the kernel's defaults ([#387](https://github.com/markean/aimz/issues/387)).
- Output trees (and persisted Zarr stores) now name site dimensions after enclosing plates (for example, `obs`), numbering remaining axes from zero as `<site>_dim_<i>` and honoring `infer={"event_dims": [...]}` on sample sites, instead of naming every axis `<site>_dim_<i>` ([#404](https://github.com/markean/aimz/issues/404)).
- The streaming methods now count every return site, with all its values per observation, in the memory budget of an automatic `batch_size`, instead of counting one value per observation and draw, which let a call that returns several sites, or a site with event dimensions, build batches several times larger than the budget ([#406](https://github.com/markean/aimz/issues/406)).
- {meth}`~aimz.ImpactModel.estimate_effect` now warns when its two scenarios hold different posterior samples, such as a baseline kept from before a refit, and when the output, or any site under the prior, was not drawn with the same key, sharding strategy, and batching in both scenarios, instead of returning the effect without notice ([#414](https://github.com/markean/aimz/issues/414)).
- {meth}`~aimz.ImpactModel.fit` on array inputs or {class}`~aimz.utils.data.ArrayLoader` now emits a {class}`~aimz.FitWarning` when minibatches do not scale the output site to the full dataset while an unplated site (such as a global latent or `factor` penalty) weighs against it, instead of fitting silently ([#418](https://github.com/markean/aimz/issues/418)).
- {meth}`~aimz.ImpactModel.set_posterior_sample` now warns with {class}`~aimz.OutputWarning` when the kernel has been traced and the posterior has no draws for one of its latent sample sites ([#426](https://github.com/markean/aimz/issues/426)).
- {meth}`~aimz.ImpactModel.predict` and {meth}`~aimz.ImpactModel.predict_on_batch` now warn when an intervened site reaches the output only through sites whose values the posterior supplies, so that the draws cannot respond to it, instead of returning them without notice ([#428](https://github.com/markean/aimz/issues/428)).
- The streaming methods now count the batches that `store="memory"` keeps on the host when they plan the writer queue, and warn with {class}`~aimz.PerformanceWarning` when the whole output exceeds the memory available, instead of planning as if every batch left memory once written ([#435](https://github.com/markean/aimz/issues/435)).
- Output dimension names that cannot apply, such as event dimension names that outnumber a site's dimensions or equal a site's name, or one name with two lengths in a group, now warn with {class}`~aimz.OutputWarning` as they give way to the default names, instead of falling back to them silently ([#437](https://github.com/markean/aimz/issues/437)).
- {meth}`~aimz.ImpactModel.fit` now reads each step's loss from the device after it starts the next step, instead of waiting for the loss before starting it, so the progress bar shows the loss of the previous step, and none when one batch covers the data, as with the default `batch_size` ([#439](https://github.com/markean/aimz/issues/439)).
- The streaming methods now emit a {class}`~aimz.PerformanceWarning` and rerun array inputs under `shard_axis="draw"` when the kernel couples observations through `scan` or a full-dataset event distribution (such as `MultivariateNormal`), instead of splitting observations across batches and devices silently ([#447](https://github.com/markean/aimz/issues/447)).
- {class}`~aimz.ImpactModel` now accepts a kernel with a site or plate named like one of its arguments, instead of rejecting it with a {class}`~aimz.KernelValidationError` at the first call ([#453](https://github.com/markean/aimz/issues/453)).
- The streaming predictive methods now rerun array inputs under `shard_axis="draw"` (emitting {class}`~aimz.OutputWarning` for the output site and {class}`~aimz.PerformanceWarning` otherwise) when a return site lacks an observation axis or the kernel cannot run on fewer observations, instead of raising `NotImplementedError` or tiling values ([#461](https://github.com/markean/aimz/issues/461)).
- {meth}`~aimz.ImpactModel.predict` and {meth}`~aimz.ImpactModel.sample_posterior_predictive` now follow `shard_axis="draw"` for a model without posterior samples, such as one whose kernel learns only `param` sites, instead of always running under `shard_axis="obs"` ([#461](https://github.com/markean/aimz/issues/461)).
- {meth}`~aimz.ImpactModel.fit` now warns with {class}`~aimz.FitWarning` when its batches are smaller than the data and split a site that computes across observations, such as one recorded by `scan`, or a latent site with a value per observation that the guide does not compute from the batch, such as one `AutoNormal` keeps per plate index, instead of training on them without notice ([#466](https://github.com/markean/aimz/issues/466)).
- The on-batch predictive methods, and the streaming predictive methods when running array inputs under `shard_axis="draw"`, now emit an {class}`~aimz.OutputWarning` when the output site lacks one value per input observation, instead of returning it silently ([#485](https://github.com/markean/aimz/issues/485)).
- The {class}`~aimz.KernelValidationError` for a kernel without a site named after the output argument now suggests renaming the site or setting `param_output`, and the one for a site name containing `/` now names the dividers of `handlers.scope` and `random_nnx_module` and a renaming handler, instead of stating only the rule ([#496](https://github.com/markean/aimz/issues/496)).
- The predictive methods now emit an {class}`~aimz.OutputWarning` when a requested return site is also intervened on (since it returns its own draws rather than the intervened value), instead of returning those draws silently ([#498](https://github.com/markean/aimz/issues/498)).
- The `TypeError` for a keyword argument named like the kernel's input or output parameter now says to pass the input as `X` and the output as `y`, instead of stating only that the name is reserved ([#500](https://github.com/markean/aimz/issues/500)).
- The {class}`~aimz.KernelValidationError` for an output site that `obs_mask` records as deterministic now says to mask the output's distribution instead, as in `sample("y", d.mask(mask), obs=y)`, instead of naming only the site's type ([#502](https://github.com/markean/aimz/issues/502)).
- The streaming and on-batch methods no longer copy a posterior's deterministic sites with a value per observation, which the kernel recomputes, to the devices once a call has traced the kernel, whether on one device or several, or send them with every chunk of draws under `shard_axis="draw"` ([#513](https://github.com/markean/aimz/issues/513)).
- Recording the kernel's sites, as the first fit or prediction does, now traces the kernel abstractly instead of running it on the input, which spares an imported posterior's first call an eager run of the kernel; a kernel that reads a concrete value of an argument still runs once ([#513](https://github.com/markean/aimz/issues/513)).
- {meth}`~aimz.ImpactModel.sample_prior_predictive` under `shard_axis="obs"` now reuses, on a repeated call, the trace that tells the global sites from the per-observation ones, instead of tracing the kernel again on every call ([#517](https://github.com/markean/aimz/issues/517)).
- Posterior predictive and log-likelihood methods now raise a site-naming `ValueError` on mismatched observation counts even for sites wrapped in the kernel's own `handlers.do` (exempting only sites passed in `intervention`), instead of sometimes reusing fitted draws ([#529](https://github.com/markean/aimz/issues/529)).
- Fitting and array-input predictive calls now trace the kernel once per distinct set of argument names and static values, so sites recorded conditionally (such as when `y=None`) appear in default return sites, plate dimension names, {meth}`~aimz.ImpactModel.describe`, `intervention`, and `condition` regardless of call order ([#532](https://github.com/markean/aimz/issues/532)).
- The predictive methods and {meth}`~aimz.ImpactModel.sample` now warn with {class}`~aimz.OutputWarning` after sampling for a requested return site missing from the output, also one that a trace with other arguments recorded, instead of warning before sampling for a site that no trace so far recorded and passing over the others without notice ([#532](https://github.com/markean/aimz/issues/532)).
- {meth}`~aimz.ImpactModel.fit_on_batch` and {meth}`~aimz.ImpactModel.sample` with MCMC now move the sampler's draws to host memory, instead of leaving NumPyro's copies of them on the device, so loading a pickled model uploads none of them, and a model pickled after {meth}`~aimz.ImpactModel.fit_on_batch` stores them fewer times; the sampler's `get_samples()` and `get_extra_fields()` now return NumPy arrays ([#534](https://github.com/markean/aimz/issues/534)).
- {func}`~aimz.mlflow.autolog` now builds the input example only when a logged model records it or infers its signature from it, instead of on every {meth}`~aimz.ImpactModel.fit` and {meth}`~aimz.ImpactModel.fit_on_batch` call, which copied JAX arrays on an accelerator to the host whole ([#536](https://github.com/markean/aimz/issues/536)).
- {meth}`~aimz.ImpactModel.fit` and the streaming methods now read only the length of a list or tuple keyword argument that does not have one entry per observation, instead of converting every array in it to NumPy, which copied JAX arrays on an accelerator to the host ([#538](https://github.com/markean/aimz/issues/538)).
- {meth}`~aimz.ImpactModel.fit`, and the streaming methods under `shard_axis="obs"`, now keep a JAX `X` and `y` that are not committed to a device and sit on the single accelerator that JAX computes on, and cut each batch from them there, instead of copying them to the host and uploading every batch ([#540](https://github.com/markean/aimz/issues/540)).
- {class}`~aimz.utils.data.ArrayLoader` now slices the data when it does not shuffle, instead of indexing it with an array, so the NumPy batches that {meth}`~aimz.ImpactModel.fit` with `shuffle=False` and the streaming methods under `shard_axis="obs"` cut from an array input are views instead of copies ([#541](https://github.com/markean/aimz/issues/541)).
- {meth}`~aimz.ImpactModel.fit_on_batch` with SVI now runs optimization steps in a reusable compiled scan with traced array inputs, matching {meth}`~aimz.ImpactModel.fit`, instead of delegating to NumPyro's `SVI.run` and recompiling (with host round-trips under progress bars) on every call ([#543](https://github.com/markean/aimz/issues/543)).

### Fixed

- A model saved or logged with {mod}`aimz.mlflow` can now be served with `mlflow models serve` and scored with `mlflow.models.predict`: with `return_datatree=False` passed through `params`, the pyfunc interface returns the predictions as a dictionary of arrays instead of an {class}`xarray.DataTree`, which MLflow cannot serialize. {func}`~aimz.mlflow.autolog` records the parameter in the logged model's signature ([#298](https://github.com/markean/aimz/issues/298)).
- The streaming predictive methods with `store="persistent"` now return output variables sorted by site name, matching `store="memory"`, instead of in an arbitrary order ([#382](https://github.com/markean/aimz/issues/382)).
- {class}`~aimz.ImpactModel` now builds its device mesh from the devices of its own process, so the methods that split work across devices run on every process of a multi-process JAX launch, instead of raising an error on every process but the first ([#394](https://github.com/markean/aimz/issues/394)).
- Posterior predictive and log-likelihood methods now evaluate the kernel using SVI's learned `param` values and end-of-training mutable state (such as batch-normalization statistics), instead of resetting them to initial values while prior predictive sampling continues to use initial values ([#409](https://github.com/markean/aimz/issues/409)).
- {meth}`~aimz.ImpactModel.fit` and {meth}`~aimz.ImpactModel.fit_on_batch` now continue training from a result set through {attr}`~aimz.ImpactModel.vi_result`, as they do after their own training, instead of starting over or failing when the inference object has not trained yet ([#431](https://github.com/markean/aimz/issues/431)).
- {meth}`~aimz.ImpactModel.fit` now reports a data loader whose batches lack the input or the output field with the same error as for an {class}`~aimz.utils.data.ArrayLoader`, instead of failing with a bare key error ([#433](https://github.com/markean/aimz/issues/433)).
- Posterior predictive methods now honor observed data passed to the call even when the posterior contains draws for that site, matching {meth}`~aimz.ImpactModel.log_likelihood`, instead of overriding the data with posterior draws ([#443](https://github.com/markean/aimz/issues/443)).
- Streaming posterior predictive methods and {meth}`~aimz.ImpactModel.log_likelihood` now keep `shard_axis="obs"` when the posterior of a traced kernel contains per-observation deterministic sites (as from MCMC), instead of needlessly rerunning under `shard_axis="draw"` ([#445](https://github.com/markean/aimz/issues/445)).
- {meth}`~aimz.ImpactModel.fit`, {meth}`~aimz.ImpactModel.fit_on_batch`, and {meth}`~aimz.ImpactModel.train_on_batch` now accept a kernel with a prior that cannot be sampled or whose prior draws can overflow ([#449](https://github.com/markean/aimz/issues/449)).
- {meth}`~aimz.ImpactModel.fit_on_batch`, {meth}`~aimz.ImpactModel.fit`, and {meth}`~aimz.ImpactModel.sample` now sample the guide using the kernel's arguments and end-of-training mutable state, instead of failing after optimization when the guide takes arguments or maintains state ([#451](https://github.com/markean/aimz/issues/451)).
- Posterior predictive and log-likelihood methods now raise a `ValueError` naming any non-intervened posterior site whose draw shape does not fit the evaluated observations, instead of failing with a broadcast error or silently reusing fitted values ([#455](https://github.com/markean/aimz/issues/455)).
- {meth}`~aimz.ImpactModel.fit_on_batch`, {meth}`~aimz.ImpactModel.fit`, and {meth}`~aimz.ImpactModel.sample` after a fit now keep only the kernel's latent sites from the guide's draws, instead of every site the guide draws, such as its own vector of all latent values. Those extra sites enlarged the posterior and every output tree, and could make the streaming methods rerun under `shard_axis="draw"` with a warning ([#457](https://github.com/markean/aimz/issues/457)).
- Fitting, sampling, and on-batch predictive methods now convert NumPy inputs, keyword arrays, and `intervention` arrays to JAX arrays before calling the kernel or guide (avoiding tracer conversion errors on array methods or subsampling-plate indexing) and apply the streaming static/traced keyword-argument rules consistently ([#459](https://github.com/markean/aimz/issues/459)).
- The streaming predictive methods now fail on array inputs when a per-observation `intervention` or keyword array has the wrong length, matching {meth}`~aimz.ImpactModel.predict_on_batch`, instead of reusing it whenever its length matched a per-device batch ([#461](https://github.com/markean/aimz/issues/461)).
- {meth}`~aimz.ImpactModel.fit` now shuffles the data only when the batches split it, instead of every epoch even when one batch covers all the data, as with the default `batch_size=None`, which paired the per-observation parameters of a guide with other observations and scrambled kernels that compute across observations ([#463](https://github.com/markean/aimz/issues/463)).
- {meth}`~aimz.ImpactModel.sample_prior_predictive` now accepts a NumPy `intervention` value that the kernel indexes by a per-observation argument, such as a group effect indexed by each observation's group, instead of failing with a tracer conversion error, as {meth}`~aimz.ImpactModel.sample_prior_predictive_on_batch` already did ([#464](https://github.com/markean/aimz/issues/464)).
- {class}`~aimz.ImpactModel` now accepts a kernel wrapped in an effect handler applied as a decorator, as in `@handlers.reparam(config=...)`, or called on the kernel, as in `handlers.scale(scale=...)(kernel)`, and validates it by the signature of the function it wraps, as for the functional form, instead of rejecting it with a {class}`~aimz.KernelValidationError` for accepting variable arguments ([#468](https://github.com/markean/aimz/issues/468)).
- {class}`~aimz.ImpactModel` now rejects a kernel with positional-only parameters with a {class}`~aimz.KernelValidationError` when it is created, instead of accepting it and failing in every later call with a `TypeError`, since aimz passes every argument to the kernel by name ([#470](https://github.com/markean/aimz/issues/470)).
- {class}`~aimz.ImpactModel` now rejects sample or deterministic sites named `chain` or `draw` with a {class}`~aimz.KernelValidationError` (and {meth}`~aimz.ImpactModel.set_posterior_sample` rejects them with a `ValueError`) instead of dropping them silently, while plates named `chain` or `draw` fall back to default dimension names with an {class}`~aimz.OutputWarning` ([#474](https://github.com/markean/aimz/issues/474)).
- {class}`~aimz.ImpactModel` now rejects an `SVI` built with static keyword arguments with a `ValueError` when it is created, instead of training with them and then drawing from the guide and running the kernel without them, which failed after training or gave wrong numbers without notice ([#477](https://github.com/markean/aimz/issues/477)).
- The streaming predictive methods now preserve observation order when a subsampling plate receives fewer observations than its `subsample_size`, instead of shuffling differently per draw, and {meth}`~aimz.ImpactModel.log_likelihood` now scores such kernels instead of raising an error ([#479](https://github.com/markean/aimz/issues/479)).
- Fitting and prior predictive methods now run kernels weighted with an array via `handlers.scale` even after another model of the same kernel was traced in the process (skipping only the unreachable-intervention check), instead of failing in NumPyro's dependency trace ([#482](https://github.com/markean/aimz/issues/482)).
- Output trees now keep a site named like another site's default dimension name, such as `mu_dim_0` beside a site `mu` with an unnamed dimension: that dimension takes the next free number, with an {class}`~aimz.OutputWarning`, instead of replacing the site with its index ([#488](https://github.com/markean/aimz/issues/488)).
- In kernels with a sample site inside `scan`, sites inside `scan` (and deterministic sites inside `cond`) now keep default dimension names, emitting an {class}`~aimz.OutputWarning` when `infer={"event_dims": ...}` is overridden instead of misapplying inner plate or event names to the leading time axis ([#490](https://github.com/markean/aimz/issues/490)).
- The streaming predictive methods now raise a `NotImplementedError` naming non-intervened return sites that lack an observation axis when given a data loader (unless a fixed-size plate prevents probing on fewer observations), instead of tiling values or reporting a generic batch-size mismatch ([#493](https://github.com/markean/aimz/issues/493)).
- {meth}`~aimz.ImpactModel.fit` and the streaming methods now pass ragged sequences whose length differs from `len(X)` whole to every batch (matching {meth}`~aimz.ImpactModel.fit_on_batch`) and raise a `ValueError` when an observation-length sequence has ragged entries, instead of failing with NumPy's inhomogeneous-shape error ([#504](https://github.com/markean/aimz/issues/504)).
- The streaming methods no longer rerun under `shard_axis="draw"` with a {class}`~aimz.PerformanceWarning` after {meth}`~aimz.ImpactModel.fit` on an array input or an {class}`~aimz.utils.data.ArrayLoader` trains on batches as long as a global site's event, such as a weight vector with as many entries as `batch_size`, which the fit took for a site that computes across observations ([#509](https://github.com/markean/aimz/issues/509)).
- {meth}`~aimz.ImpactModel.predict`, {meth}`~aimz.ImpactModel.predict_on_batch`, and {meth}`~aimz.ImpactModel.log_likelihood` now trace untraced models (such as after {meth}`~aimz.ImpactModel.set_posterior_sample`) on array inputs—enabling cross-observation `shard_axis="draw"` reruns (including single-device full-event likelihoods), intervention checks, plate dimension names, and default deterministic return sites—and emit an {class}`~aimz.OutputWarning` when a data loader splits a traced coupled kernel ([#510](https://github.com/markean/aimz/issues/510)).
- {meth}`~aimz.ImpactModel.predict` and {meth}`~aimz.ImpactModel.log_likelihood` no longer rerun under `shard_axis="draw"` for a deterministic site of a posterior imported with {meth}`~aimz.ImpactModel.set_posterior_sample`, and their {class}`~aimz.PerformanceWarning` names the posterior sites that cause a rerun. {meth}`~aimz.ImpactModel.set_posterior_sample` now warns with {class}`~aimz.AimzWarning` when the kernel has been traced and the posterior holds sites that no trace of it records, such as a guide's `_auto_latent`, instead of keeping them without notice ([#511](https://github.com/markean/aimz/issues/511)).
- A global site whose event length happens to match the observation count of the first kernel trace (such as a weight vector matching a first prediction input or {meth}`~aimz.ImpactModel.fit` loader batch) is no longer treated as coupled across observations when the kernel also traces on more observations, avoiding spurious `shard_axis="draw"` reruns ([#513](https://github.com/markean/aimz/issues/513)).
- {meth}`~aimz.ImpactModel.sample_prior_predictive` now samples, for an array input, a kernel that does not run on one observation, such as one whose plate needs several, whether or not the kernel has been traced, and under `shard_axis="obs"` reruns it under `shard_axis="draw"` with a warning, instead of failing with the plate's error ([#517](https://github.com/markean/aimz/issues/517)).
- {meth}`~aimz.ImpactModel.sample_prior_predictive` with a data loader now samples a kernel that does not run on two observations, such as one whose plate size is a fixed count, as {meth}`~aimz.ImpactModel.predict` does, instead of failing ([#517](https://github.com/markean/aimz/issues/517)).
- {meth}`~aimz.ImpactModel.log_likelihood` for an array input, and {meth}`~aimz.ImpactModel.fit` for an array input or an {class}`~aimz.utils.data.ArrayLoader`, now fail as {meth}`~aimz.ImpactModel.predict` and {meth}`~aimz.ImpactModel.fit_on_batch` do when a keyword array meant to hold one value per observation is as long as each device's or batch's share of the observations rather than as the input, instead of reusing its values for every device or batch ([#519](https://github.com/markean/aimz/issues/519)).
- Streaming posterior predictive methods and {meth}`~aimz.ImpactModel.log_likelihood` now rerun array inputs under `shard_axis="draw"` with a {class}`~aimz.PerformanceWarning` when a posterior latent site's size follows the observation count without equaling it (such as `n_obs - 1` random-walk increments), instead of raising a `ValueError` ([#520](https://github.com/markean/aimz/issues/520)).
- Streaming posterior predictive methods and {meth}`~aimz.ImpactModel.log_likelihood` now raise a site-naming `ValueError` on array inputs whose observation count differs from a fitted observation-dependent latent site even when per-device batches happen to match the fitted size, instead of reusing fitted values per chunk ([#522](https://github.com/markean/aimz/issues/522)).
- {meth}`~aimz.ImpactModel.fit`, {meth}`~aimz.ImpactModel.fit_on_batch`, and {meth}`~aimz.ImpactModel.set_posterior_sample` now release the device placement of the posterior they replace, instead of keeping it (on several devices, a replica on each) until a later call places the new posterior ([#545](https://github.com/markean/aimz/issues/545)).
- The streaming predictive methods now place non-batched `intervention` values onto devices once per call, allowing single-device-committed JAX arrays on multi-device runs and avoiding repeated host-to-device transfers across batches ([#547](https://github.com/markean/aimz/issues/547)).

## [v0.16.0](https://github.com/markean/aimz/releases/tag/v0.16.0) - 2026-09-27

### Added

- {meth}`~aimz.ImpactModel.sample_prior_predictive` and {meth}`~aimz.ImpactModel.sample_prior_predictive_on_batch` now accept `intervention` mappings on sample sites during prior predictive sampling ([#317](https://github.com/markean/aimz/issues/317)).
- The streaming methods accept any data loader as `X`: a finite iterable yielding batch mappings keyed by kernel parameter names with NumPy or JAX array values, such as a generator or a list of dictionaries, not only an {class}`~aimz.utils.data.ArrayLoader` ([#312](https://github.com/markean/aimz/issues/312)).
- The streaming methods ({meth}`~aimz.ImpactModel.predict`, {meth}`~aimz.ImpactModel.sample_posterior_predictive`, {meth}`~aimz.ImpactModel.sample_prior_predictive`, and {meth}`~aimz.ImpactModel.log_likelihood`) and {meth}`~aimz.ImpactModel.fit` now accept array keyword arguments whose leading axis differs from `X`, such as a vector of prior scales, as well as 0-D arrays and arrays passed alongside a data loader: they are passed whole to every batch instead of raising a `ValueError`. A keyword argument that repeats a data loader field raises a `ValueError` ([#353](https://github.com/markean/aimz/issues/353)).
- {class}`~aimz.NotFittedError` and {class}`~aimz.KernelValidationError` are now importable from `aimz` and documented in the API reference, instead of only from the private `aimz._exceptions` module ([#376](https://github.com/markean/aimz/issues/376)).

### Changed

- Output trees from a model fitted with MCMC now keep the sampler's chains: the `posterior`, `posterior_predictive`, `predictions`, and `log_likelihood` groups have one entry per chain along `chain` and each chain's draws along `draw`, instead of a single chain holding all draws. The {attr}`~aimz.ImpactModel.posterior` samples stay combined across chains ([#331](https://github.com/markean/aimz/issues/331)).
- {meth}`~aimz.ImpactModel.estimate_effect` now draws one sampling key and shares it between lazily generated baseline and intervention scenarios, so their draws are paired and per-unit contrasts no longer carry independent likelihood noise from both scenarios. Explicit `rng_key` entries in the argument dictionaries are used as before ([#315](https://github.com/markean/aimz/issues/315)).
- {class}`~aimz.utils.data.ArrayLoader` now yields plain batch mappings (array name to array) instead of `(batch, n_pad)` tuples, and no longer pads or moves batches itself: padding for sharding and device placement are handled by the model methods, so iterating a loader directly yields exactly the dataset's rows ([#312](https://github.com/markean/aimz/issues/312)).
- Non-array keyword arguments of the streaming methods and {meth}`~aimz.ImpactModel.fit`, such as integers, booleans, strings, Python floats, and dictionaries of them, are now passed to the kernel as static Python values, so they can set shapes or drive control flow. Each new value compiles the kernel again, so pass a value that changes between calls as a JAX or NumPy array to keep it traced ([#353](https://github.com/markean/aimz/issues/353)).
- `rng_key` is now keyword-only in {meth}`~aimz.ImpactModel.train_on_batch` ([#355](https://github.com/markean/aimz/issues/355)).
- {meth}`~aimz.ImpactModel.fit` with `progress=False` no longer prints the average loss of each epoch, matching the other methods; the per-step losses remain available in {attr}`~aimz.ImpactModel.vi_result` ([#365](https://github.com/markean/aimz/issues/365)).

### Removed

- The `device` argument and `pad_array` method of {class}`~aimz.utils.data.ArrayLoader`; the model methods now pad and place each batch themselves ([#312](https://github.com/markean/aimz/issues/312)).
- Support for Python 3.11; aimz now requires Python 3.12 or later ([#346](https://github.com/markean/aimz/issues/346)).

### Fixed

- The methods that accept an `intervention` mapping, including lazily generated scenarios in {meth}`~aimz.ImpactModel.estimate_effect`, now raise a `ValueError` when it names a site that is not a sample site of the kernel, such as a misspelled name or a deterministic site, instead of silently returning the output without that intervention ([#329](https://github.com/markean/aimz/issues/329)).
- {meth}`~aimz.ImpactModel.estimate_effect` now also warns when the baseline and intervention scenarios have the same dimension sizes but different coordinate labels, instead of silently computing the effect on the labels they share ([#327](https://github.com/markean/aimz/issues/327)).
- The streaming predictive methods ({meth}`~aimz.ImpactModel.predict`, {meth}`~aimz.ImpactModel.sample_posterior_predictive`, {meth}`~aimz.ImpactModel.sample_prior_predictive`, and lazily generated scenarios in {meth}`~aimz.ImpactModel.estimate_effect`) now batch and shard per-observation `intervention` arrays together with an array `X` under `shard_axis="obs"`. Previously such an array was applied whole to every batch and raised a broadcasting error unless the input was processed as a single batch on one device ([#321](https://github.com/markean/aimz/issues/321)).
- Repeated calls with `intervention` to the streaming predictive methods, including {meth}`~aimz.ImpactModel.estimate_effect`, no longer retain a new intervention wrapper and compiled program on every call ([#319](https://github.com/markean/aimz/issues/319)).
- {meth}`~aimz.ImpactModel.fit` with an {class}`~aimz.utils.data.ArrayLoader` no longer silently drops array keyword arguments: they are now passed whole to the kernel at every step, as in the streaming entry points ([#312](https://github.com/markean/aimz/issues/312)).
- An empty data loader passed to a streaming entry point now raises a `ValueError` instead of returning an empty tree ([#312](https://github.com/markean/aimz/issues/312)).
- {meth}`~aimz.ImpactModel.fit` no longer advances the model's internal PRNG key or updates its posterior draw count when it rejects its inputs ([#312](https://github.com/markean/aimz/issues/312)).
- {func}`~aimz.mlflow.autolog` now records the `batch_size` and `shuffle` of an {class}`~aimz.utils.data.ArrayLoader` passed to {meth}`~aimz.ImpactModel.fit`, instead of the `fit` arguments it ignores ([#333](https://github.com/markean/aimz/issues/333)).
- {func}`~aimz.mlflow.autolog` now records `num_chains` and `num_warmup` for MCMC inference instead of the ignored `num_steps` ([#333](https://github.com/markean/aimz/issues/333)).
- {func}`~aimz.mlflow.autolog` now records the ELBO loss steps of an SVI fit that raises after optimization, such as when diverged parameters are rejected, instead of dropping the whole curve ([#333](https://github.com/markean/aimz/issues/333)).
- {func}`~aimz.mlflow.autolog` now records the optimizer and the ELBO loss steps for subclasses of `SVI`, instead of silently skipping them ([#333](https://github.com/markean/aimz/issues/333)).
- {func}`~aimz.mlflow.autolog` now shows its own warnings and errors by default, such as a kernel whose source cannot be read, and `silent=True` mutes them, as documented ([#335](https://github.com/markean/aimz/issues/335)).
- A pickled {class}`~aimz.ImpactModel` with a Poisson-family likelihood can now predict and continue training after being loaded in a new process, including through {func}`~aimz.mlflow.load_model` and `mlflow.pyfunc.load_model`, instead of raising a `NotImplementedError` ([#337](https://github.com/markean/aimz/issues/337)).
- A pickled {class}`~aimz.ImpactModel` fitted with MCMC on parallel chains can now run {meth}`~aimz.ImpactModel.sample` and {meth}`~aimz.ImpactModel.fit_on_batch` after being loaded where fewer devices than chains are available, with a warning that the chains are drawn sequentially, instead of raising a `ValueError` ([#340](https://github.com/markean/aimz/issues/340)).
- A refit with {meth}`~aimz.ImpactModel.fit` or {meth}`~aimz.ImpactModel.fit_on_batch` that stops during optimization now keeps the previous posterior usable, instead of recording the new `num_samples` and making every predictive method fail with a shape mismatch ([#342](https://github.com/markean/aimz/issues/342)).
- {meth}`~aimz.ImpactModel.sample_prior_predictive` under the default `shard_axis="obs"` now draws per-observation latent sites afresh in each batch and shares only the global ones, instead of reusing one draw of each per-observation latent for every observation, which made the returned samples silently correlated across observations ([#344](https://github.com/markean/aimz/issues/344)).
- {meth}`~aimz.ImpactModel.sample` on an MCMC model no longer changes the model's `MCMC` object for later fits: a subsequent {meth}`~aimz.ImpactModel.fit_on_batch` now runs warmup again and draws the `MCMC` object's own `num_samples`, instead of skipping warmup and drawing the number of samples requested by the last `sample()` call ([#349](https://github.com/markean/aimz/issues/349)).
- {meth}`~aimz.ImpactModel.log_likelihood` now raises a `TypeError` for a keyword argument named after {attr}`~aimz.ImpactModel.param_input` or {attr}`~aimz.ImpactModel.param_output` under `shard_axis="draw"` as well, including the automatic rerun under draw, instead of silently computing the log-likelihood with that keyword argument in place of `X` or `y` ([#351](https://github.com/markean/aimz/issues/351)).
- {meth}`~aimz.ImpactModel.fit` with an {class}`~aimz.utils.data.ArrayLoader` now takes batches keyed by the kernel's {attr}`~aimz.ImpactModel.param_input` and {attr}`~aimz.ImpactModel.param_output` names, like the streaming methods, so one loader serves both. With custom names it previously required fields named `X` and `y`. A loader missing either field now raises a `ValueError` before training ([#357](https://github.com/markean/aimz/issues/357)).
- {class}`~aimz.ImpactModel` now accepts kernels wrapped with a decorator that uses `functools.wraps`, or with an effect handler, validating them by the signature of the wrapped function instead of rejecting them for accepting variable arguments ([#359](https://github.com/markean/aimz/issues/359)).
- The streaming predictive methods under the default `shard_axis="obs"` now raise the same `NotImplementedError` on every device count for a return site without an observation axis, such as a global deterministic site, instead of a raw `shard_map` error on multiple devices or, with `batch_size=1`, values silently repeated across every observation ([#361](https://github.com/markean/aimz/issues/361)).
- An interrupted streaming method with `store="persistent"` no longer leaves its writer threads running to recreate a partial artifact in `output_dir` after cleanup, and a failed one discards its queued batches instead of writing them before raising ([#363](https://github.com/markean/aimz/issues/363)).
- {meth}`~aimz.ImpactModel.log_likelihood` under the default `shard_axis="obs"` now raises the documented `NotImplementedError` on every store and device count for an observed site without an observation axis, such as one observed with `.to_event(1)` or reshaped, instead of a raw `IndexError` or `shard_map` error or, with `store="memory"`, silently misaligned values ([#368](https://github.com/markean/aimz/issues/368)).
- {func}`~aimz.mlflow.autolog` now records the targets of an {class}`~aimz.utils.data.ArrayLoader` passed to {meth}`~aimz.ImpactModel.fit` from the field named after {attr}`~aimz.ImpactModel.param_output`, instead of a field named `y`, and no longer drops a feature field named `y` from the dataset and the input example ([#370](https://github.com/markean/aimz/issues/370)).
- The automatic rerun of {meth}`~aimz.ImpactModel.predict` and {meth}`~aimz.ImpactModel.log_likelihood` under `shard_axis="draw"` now chooses its own draw chunk size within the memory budget, instead of reusing a `batch_size` given for `shard_axis="obs"` ([#373](https://github.com/markean/aimz/issues/373)).
- Predictions through the pyfunc flavor, including the forward pass that infers a signature from `input_example`, no longer show progress bars by default; pass `progress=True` through `params` to show them when the signature records it ([#378](https://github.com/markean/aimz/issues/378)).

## [v0.15.1](https://github.com/markean/aimz/releases/tag/v0.15.1) - 2026-09-12

### Fixed

- {func}`~aimz.mlflow.autolog` no longer skips all logging when the source code of the model's kernel cannot be retrieved.
- {func}`~aimz.mlflow.autolog` no longer advances the model's internal PRNG key when inferring the model signature.

## [v0.15.0](https://github.com/markean/aimz/releases/tag/v0.15.0) - 2026-08-20

### Added

- {meth}`~aimz.ImpactModel.predict`, {meth}`~aimz.ImpactModel.sample_posterior_predictive`, {meth}`~aimz.ImpactModel.sample_prior_predictive`, and {meth}`~aimz.ImpactModel.log_likelihood` now accept a `store` argument selecting where results accumulate. The default `"persistent"` streams batches to a Zarr store and returns a lazy, Dask-backed {class}`xarray.DataTree` recording its `artifact_path` attribute (the previous behavior). The new `"memory"` option keeps the same batched, sharded execution but retains the streamed batches in host memory, returning a lazy, Dask-backed tree whose chunks are those resident batches. Nothing is written to disk, no `artifact_path` attribute is set, and no temporary directory is created ([#293](https://github.com/markean/aimz/issues/293)).

### Changed

- The tree returned by {meth}`~aimz.ImpactModel.sample_prior_predictive_on_batch` now lists its `posterior` group before `prior_predictive` ([#293](https://github.com/markean/aimz/issues/293)).
- Disk-backed Zarr arrays are now compressed with byte-shuffled Zstandard ([#293](https://github.com/markean/aimz/issues/293)).
- {func}`~aimz.mlflow.get_default_pip_requirements`, and therefore the environments captured by {func}`~aimz.mlflow.save_model` and {func}`~aimz.mlflow.log_model`, now pin `jax` and `numpyro` alongside `aimz` ([#296](https://github.com/markean/aimz/issues/296)).
- Setting {attr}`~aimz.ImpactModel.vi_result` no longer marks the model fitted: fitted status now means posterior samples exist, established by {meth}`~aimz.ImpactModel.fit`, {meth}`~aimz.ImpactModel.fit_on_batch`, or {meth}`~aimz.ImpactModel.set_posterior_sample`. {meth}`~aimz.ImpactModel.sample` instead requires only the inference state, and calling a predictive method right after setting `vi_result` raises `NotFittedError` ([#299](https://github.com/markean/aimz/issues/299)).
- {meth}`~aimz.ImpactModel.sample` with MCMC inference no longer consumes the model's internal PRNG key, which it never used ([#299](https://github.com/markean/aimz/issues/299)).

### Fixed

- An interrupted or failed streamed call no longer keeps its intermediate buffers reachable through the exception's traceback. The in-flight pipeline results and the current batch are dropped in the cleanup path for both stores, and `store="memory"` additionally releases its partially accumulated results ([#293](https://github.com/markean/aimz/issues/293)).
- Predictions through the pyfunc flavor now default to the in-memory result store. Previously each call streamed its results to a Zarr artifact in the model's temporary directory with no cleanup path at the pyfunc layer, and the lazily-read tree silently returned zeros if the model was garbage-collected before the results were consumed. An explicitly passed `store` is still honored ([#296](https://github.com/markean/aimz/issues/296)).
- {func}`~aimz.mlflow.save_model` and {func}`~aimz.mlflow.log_model` no longer advance the model's internal PRNG key when inferring a signature from `input_example`, so saving a model leaves its future prediction stream unchanged ([#296](https://github.com/markean/aimz/issues/296)).
- {meth}`~aimz.ImpactModel.fit` now validates its inputs like the other entry points: a 0-d or misaligned array keyword argument raises a `ValueError` naming the offending argument, and a missing `y` with an array-like `X` raises a clear `ValueError` instead of an internal `TypeError` from the training loop ([#299](https://github.com/markean/aimz/issues/299)).
- {meth}`~aimz.ImpactModel.sample` on an MCMC model prepared via {meth}`~aimz.ImpactModel.set_posterior_sample` raises a clear `NotFittedError` instead of an `AttributeError` on the missing MCMC state; the same applies to an SVI model without a stored `vi_result` ([#299](https://github.com/markean/aimz/issues/299)).
- {meth}`~aimz.ImpactModel.cleanup_models` no longer stops at the first model whose cleanup fails: the failure is logged as a warning and the remaining models are still cleaned up ([#299](https://github.com/markean/aimz/issues/299)).
- The streaming entry points now accept list and tuple inputs: {class}`~aimz.utils.data.ArrayDataset` converts values that are not already JAX or NumPy arrays to NumPy arrays at construction, matching {meth}`~aimz.ImpactModel.predict_on_batch` ([#301](https://github.com/markean/aimz/issues/301)).
- An empty `X` passed to a streaming entry point or {meth}`~aimz.ImpactModel.fit` raises a `ValueError` ([#301](https://github.com/markean/aimz/issues/301)).
- {meth}`~aimz.ImpactModel.set_posterior_sample` now converts values that are not already JAX or NumPy arrays to NumPy arrays, and a 0-d value raises a `ValueError` ([#301](https://github.com/markean/aimz/issues/301)).
- The streaming methods now emit a `UserWarning` when a data loader with `shuffle=True` is passed ([#303](https://github.com/markean/aimz/issues/303)).
- Kernel validation now rejects an output parameter whose default is falsy but not `None`; an array default now raises a `KernelValidationError` instead of a `ValueError` ([#303](https://github.com/markean/aimz/issues/303)).
- A keyword argument named after {attr}`~aimz.ImpactModel.param_input` or {attr}`~aimz.ImpactModel.param_output` now raises a `TypeError` in every entry point. Previously it resolved inconsistently: {meth}`~aimz.ImpactModel.predict` computed with `X` and silently dropped the keyword argument, {meth}`~aimz.ImpactModel.predict_on_batch` did the reverse, and the fitting methods silently trained on the keyword argument instead of `X` ([#303](https://github.com/markean/aimz/issues/303)).
- {meth}`~aimz.ImpactModel.set_posterior_sample` now removes the output site from the provided samples with a `UserWarning` ([#305](https://github.com/markean/aimz/issues/305)).
- {meth}`~aimz.ImpactModel.log_likelihood` now substitutes only latent sample sites from the posterior: `deterministic` sites are recomputed from the trace and observed sites score the passed data, so injected posteriors carrying such sites can no longer override either ([#305](https://github.com/markean/aimz/issues/305)).
- {meth}`~aimz.ImpactModel.sample` with `return_sites=[]` now returns no sites instead of falling back to all latent sites, matching the predictive methods ([#307](https://github.com/markean/aimz/issues/307)).
- {meth}`~aimz.ImpactModel.estimate_effect` no longer truth-tests its arguments: an explicitly passed output tree or arguments dictionary is honored even when empty ([#307](https://github.com/markean/aimz/issues/307)).
- {class}`~aimz.utils.data.ArrayLoader` now pads batches by the device count of the sharding the data is placed on, rather than the host's device count, avoiding unnecessary padding for shardings that span fewer devices ([#307](https://github.com/markean/aimz/issues/307)).

## [v0.14.0](https://github.com/markean/aimz/releases/tag/v0.14.0) - 2026-07-24

### Added

- {mod}`aimz.mlflow`: `extra_files` and `signature=False` on the saving/logging APIs, `**kwargs` passthrough to `mlflow.models.Model.log` on {func}`~aimz.mlflow.log_model`, plus `log_datasets`, `exclusive`, and `disable_for_unsupported_versions` options on {func}`~aimz.mlflow.autolog` ([#281](https://github.com/markean/aimz/issues/281)).

### Changed

- A host-backed posterior is now placed on the default device once and cached, instead of being re-transferred on every {meth}`~aimz.ImpactModel.predict_on_batch` call and on every batch of the single-device data-parallel path of {meth}`~aimz.ImpactModel.predict` and {meth}`~aimz.ImpactModel.log_likelihood`. The placed copy stays device-resident until the posterior is replaced ([#267](https://github.com/markean/aimz/issues/267)).
- Loss history stored by {meth}`~aimz.ImpactModel.fit` and {meth}`~aimz.ImpactModel.fit_on_batch` (`vi_result.losses`) is now a host-backed NumPy array rather than a JAX device array. Values are unchanged, and the {attr}`~aimz.ImpactModel.vi_result` setter continues to accept any array-like losses ([#268](https://github.com/markean/aimz/issues/268)).
- The disk-backed methods now record the call's artifact path in an `artifact_path` attribute on both the root and the group node of the returned {class}`xarray.DataTree`. The former `output_dir` attribute is removed; the temporary root remains available via {attr}`~aimz.ImpactModel.temp_dir` ([#277](https://github.com/markean/aimz/issues/277)).
- {class}`~aimz.utils.data.ArrayLoader` with `shuffle=True` now generates each epoch's permutation on the host with NumPy, seeded from the loader's JAX key, instead of running `jax.random.permutation` and transferring the result. Shuffling remains fully deterministic given `rng_key`, but the specific shuffle order differs from previous releases. This also applies to the loader {meth}`~aimz.ImpactModel.fit` builds internally under its default `shuffle=True`, so minibatch training runs with the same key produce different SVI trajectories than previous releases ([#279](https://github.com/markean/aimz/issues/279)).
- {func}`~aimz.mlflow.save_model` and {func}`~aimz.mlflow.log_model` now infer the model signature by running the model on the input example, validating the example and recording an output schema. Previously the signature was inferred from the input example alone, without input validation or an output schema, and with a `progress` parameter always injected ([#281](https://github.com/markean/aimz/issues/281)).
- {func}`~aimz.mlflow.autolog` now logs the full ELBO loss steps, the training dataset, and the training parameters, all linked to the logged model ([#281](https://github.com/markean/aimz/issues/281)).
- {func}`~aimz.mlflow.save_model` now pickles with `pickle.DEFAULT_PROTOCOL`, and {func}`~aimz.mlflow.load_model` honors MLflow's `MLFLOW_ALLOW_PICKLE_DESERIALIZATION` environment variable ([#281](https://github.com/markean/aimz/issues/281)).
- The disk-backed methods now pipeline the streaming loop: the next batch's (or draw chunk's) computation is dispatched before the previous result is collected, overlapping device compute with result transfer and disk writes. Results are unchanged; the benefit is on accelerator backends, and peak device memory for streamed outputs roughly doubles (at most two in-flight chunks) ([#284](https://github.com/markean/aimz/issues/284)).
- The disk-backed methods now write results with a shared pool of writer threads that serve all return sites, instead of one dedicated thread per return site. There is no new API surface: the pool size is chosen automatically from the number of CPUs, bounded by the number of batches and the available host memory (`psutil` is now a required dependency for this), and automatic batch sizing (`batch_size=None`) now also targets enough batches to keep the pool occupied. An explicit `batch_size` is honored as before; models with an observation-aligned posterior keep their previous single-batch behavior on one device; and the append fallback for length-less data loaders remains single-consumer to preserve ordering ([#287](https://github.com/markean/aimz/issues/287)).
- Requesting `return_sites` not seen in any kernel trace now emits a `UserWarning` and passes the names through instead of raising an error, allowing sites that a kernel defines only at sampling time. Fitting also no longer discards sites discovered by an earlier trace: the fitting re-trace merges them, so sampling-branch sites remain known and requestable without a warning. As a result, dual-branch kernels with a custom likelihood can now run prior predictive sampling before fitting ([#289](https://github.com/markean/aimz/issues/289)).
- The "`batch_size` is not divisible by the number of devices" warning is no longer emitted when `batch_size=None` and the size was resolved automatically ([#292](https://github.com/markean/aimz/issues/292)).

### Removed

- The `aimz.mlflow.autolog`, `aimz.mlflow.load`, `aimz.mlflow.log`, `aimz.mlflow.pyfunc`, and `aimz.mlflow.save` submodules: their contents now live in the {mod}`aimz.mlflow` package itself, from which the public functions were already importable. Models saved by earlier aimz versions can no longer be loaded through `mlflow.pyfunc.load_model`; {func}`~aimz.mlflow.load_model` still loads them.

### Fixed

- The numerical-instability warning for the loss history is emitted once per fit instead of twice ({meth}`~aimz.ImpactModel.fit` and {meth}`~aimz.ImpactModel.fit_on_batch` duplicated the {attr}`~aimz.ImpactModel.vi_result` setter's check), and the check now also detects Inf losses, as its message has stated ([#269](https://github.com/markean/aimz/issues/269)).
- Calling {meth}`~aimz.ImpactModel.train_on_batch` (or {meth}`~aimz.ImpactModel.fit`) on the same model with a different set of non-array keyword arguments than an earlier call no longer reuses a stale compiled update function whose static arguments were derived from the first call. Each distinct set of non-array argument names now gets its own cached update function ([#271](https://github.com/markean/aimz/issues/271)).
- {meth}`~aimz.ImpactModel.log_likelihood` no longer triggers unnecessary JAX recompilation when evaluating a fitted posterior. The kernel is now seeded only when no posterior is supplied and a single prior draw is required. Incomplete posteriors now raise an error instead of silently conditioning on frozen prior draws for missing latent sites ([#273](https://github.com/markean/aimz/issues/273)).
- {meth}`~aimz.ImpactModel.predict_on_batch` and {meth}`~aimz.ImpactModel.sample_prior_predictive_on_batch` no longer recompile and retain a new compiled program on every call ([#275](https://github.com/markean/aimz/issues/275)).
- The root-level attribute of a disk-backed result pointed at the parent output directory rather than the call's own subdirectory, and {meth}`~aimz.ImpactModel.estimate_effect` propagated only that parent directory (or the temporary root), so scenario artifacts computed lazily via `args_baseline`/`args_intervention` were not discoverable from the effect tree. {meth}`~aimz.ImpactModel.estimate_effect` now records each scenario's artifact path under `artifact_path_baseline` and `artifact_path_intervention` and no longer falls back to the temporary root ([#277](https://github.com/markean/aimz/issues/277)).
- Fixed PRNG key handling for multi-device predictive sampling with `shard_axis="obs"` to ensure independent random streams across observation shards. Single-device and `shard_axis="draw"` behavior is unchanged ([#292](https://github.com/markean/aimz/issues/292)).

## [v0.13.0](https://github.com/markean/aimz/releases/tag/v0.13.0) - 2026-07-03

### Added

- {meth}`~aimz.ImpactModel.predict`, {meth}`~aimz.ImpactModel.log_likelihood`, {meth}`~aimz.ImpactModel.sample_prior_predictive`, and {meth}`~aimz.ImpactModel.sample_posterior_predictive` now accept a `shard_axis` argument selecting the multi-device sharding strategy. The default `"obs"` shards the observation axis of the input across devices and replicates the posterior (the previous behavior). The new `"draw"` shards the drawn samples across devices in chunks of `batch_size` draws while holding the whole input resident. This has no sharding effect on a single device ([#224](https://github.com/markean/aimz/issues/224)).

### Changed

- {meth}`~aimz.ImpactModel.predict`, {meth}`~aimz.ImpactModel.log_likelihood`, and {meth}`~aimz.ImpactModel.sample_prior_predictive` now place the conditioning samples on devices once instead of re-transferring and re-replicating them on every batch. For the data-parallel path of {meth}`~aimz.ImpactModel.predict` and {meth}`~aimz.ImpactModel.log_likelihood` the placed posterior is cached across calls (keyed by device sharding and rebuilt whenever the posterior is replaced); {meth}`~aimz.ImpactModel.sample_prior_predictive` places its per-call prior samples once before the batch loop. This is a no-op on a single device and affects performance only, not results ([#219](https://github.com/markean/aimz/issues/219)).
- When an observation-aligned posterior sample shape is detected as incompatible with the default `shard_axis="obs"`, {meth}`~aimz.ImpactModel.predict` now warns and reruns under the new `shard_axis="draw"` scheme instead of falling back to the in-memory {meth}`~aimz.ImpactModel.predict_on_batch`, keeping results streamed to disk and memory-bounded. {meth}`~aimz.ImpactModel.log_likelihood`, which previously failed with a raw shape-broadcasting error for such posteriors, behaves the same way ([#224](https://github.com/markean/aimz/issues/224)).
- The auto-computed `batch_size` budget is now denominated in bytes rather than a fixed element count. The element cap is derived at call time by dividing the byte budget by the output dtype's item size ([#227](https://github.com/markean/aimz/issues/227)).

### Fixed

- Keyword arguments to the disk-backed methods whose values are strings or mappings are no longer mistaken for array inputs. Previously such a value was routed into the observation-axis batching pipeline and raised a misleading leading-axis error ([#229](https://github.com/markean/aimz/issues/229)).
- Requesting an unknown `return_sites` name from predictive methods now raises a `ValueError` naming the unknown site(s), instead of silently returning an empty or partially populated result ([#231](https://github.com/markean/aimz/issues/231)).
- {meth}`~aimz.ImpactModel.estimate_effect` now raises a `ValueError` when the selected predictive group is missing from the baseline output, instead of a `KeyError` from the underlying subtraction ([#233](https://github.com/markean/aimz/issues/233)).
- Interrupting a disk-backed run ({meth}`~aimz.ImpactModel.predict`, {meth}`~aimz.ImpactModel.log_likelihood`, {meth}`~aimz.ImpactModel.sample_prior_predictive`) with `Ctrl-C` during the write phase no longer hangs; the interrupt now exits and the partially-written output directory is removed ([#235](https://github.com/markean/aimz/issues/235)).
- On multi-device hosts, calling a disk-backed method again with a different number of array or keyword arguments no longer fails with a sharding structure error ([#237](https://github.com/markean/aimz/issues/237)).
- {meth}`~aimz.ImpactModel.predict` / {meth}`~aimz.ImpactModel.predict_on_batch` interventions (and {meth}`~aimz.ImpactModel.estimate_effect`) no longer reuse one likelihood-noise draw across all posterior draws, fixing under-dispersed intervention predictions and intervals ([#239](https://github.com/markean/aimz/issues/239)).
- {meth}`~aimz.ImpactModel.estimate_effect` now warns when the baseline and intervention scenarios have different dimension sizes, instead of silently computing the effect on their overlap ([#241](https://github.com/markean/aimz/issues/241)).
- A background writer-thread failure while streaming results to disk now raises instead of being swallowed; previously disk-backed methods could return a silently zero-filled or truncated result ([#243](https://github.com/markean/aimz/issues/243)).
- {meth}`~aimz.ImpactModel.sample_prior_predictive` under the default `shard_axis="obs"` now forwards non-array keyword arguments to the model when drawing prior samples; previously they were dropped, so those samples used the kernel's default values (silently wrong) or raised a `TypeError` for a required argument ([#245](https://github.com/markean/aimz/issues/245)).
- The disk-backed methods now work with an array input when a custom `param_input`/`param_output` is set; previously the streamed dataset was keyed by the literal names `X`/`y` ([#247](https://github.com/markean/aimz/issues/247)).
- A user-built {class}`~aimz.utils.data.ArrayLoader` whose dataset carries array fields beyond the model input/output now works with the disk-backed methods, binding each field to the kernel parameter of the same name; previously such a loader failed during tracing with an error, and array arguments were matched by position rather than name ([#249](https://github.com/markean/aimz/issues/249)).
- {meth}`~aimz.ImpactModel.log_likelihood` now raises a ValueError when called with an array `X` but no `y`, instead of a `KeyError: 'y'` ([#254](https://github.com/markean/aimz/issues/254)).
- The disk-backed methods now raise a clear `TypeError` when `X` is neither an array-like nor a data loader (e.g. a Python list), instead of an `UnboundLocalError` from an incomplete internal type check ([#256](https://github.com/markean/aimz/issues/256)).
- A disk-backed method that fails before the write phase no longer leaves an orphaned subdirectory behind; the partially-created subdirectory is removed and the original error is re-raised ([#258](https://github.com/markean/aimz/issues/258)).
- A model restored from disk with `pickle`/`cloudpickle` (e.g. through the `mlflow` integration) is now re-registered for class-level cleanup, so {meth}`~aimz.ImpactModel.cleanup_models` removes its temporary directory; previously only directly constructed models were tracked ([#260](https://github.com/markean/aimz/issues/260)).
- Saving an aimz model with an input example (via {func}`~aimz.mlflow.save_model`, {func}`~aimz.mlflow.log_model`, or {func}`~aimz.mlflow.autolog`) no longer bakes an ephemeral temporary `output_dir` and a fixed `batch_size` into the logged model signature; MLflow replayed those machine-local defaults on reload/serving, which broke prediction on a different machine and forced tiny batches ([#262](https://github.com/markean/aimz/issues/262)).
- {func}`~aimz.mlflow.autolog` no longer crashes when a `rng_key` is passed to {meth}`~aimz.ImpactModel.fit` / {meth}`~aimz.ImpactModel.fit_on_batch`: the typed PRNG key was routed into the logged input example and raised, so MLflow silently skipped logging the model artifact. It also no longer leaks the observed label into the logged input example and signature when a custom `param_output` is used ([#262](https://github.com/markean/aimz/issues/262)).

## [v0.12.0](https://github.com/markean/aimz/releases/tag/v0.12.0) - 2026-05-23

### Changed

- Input arrays of any shape with at least one dimension are now accepted; the leading axis is treated as the sample axis. Previously, `X` was required to be 2D and `y` 1D, and `y` with shape `(n, 1)` triggered a `DataConversionWarning` from `scikit-learn` ([#199](https://github.com/markean/aimz/issues/199)).
- {meth}`~aimz.ImpactModel.log_likelihood` now evaluates the kernel directly at each posterior draw, mirroring the per-draw pattern used by predictive sampling. The seeded kernel is also constructed once before the per-batch loop, so each batch reuses the same cached compilation ([#202](https://github.com/markean/aimz/issues/202)).
- Writer-thread queue sizing used when streaming batched outputs now adapts to available host memory and the per-batch output size ([#208](https://github.com/markean/aimz/issues/208)).
- Disk-backed methods ({meth}`~aimz.ImpactModel.predict`, {meth}`~aimz.ImpactModel.sample_prior_predictive`, {meth}`~aimz.ImpactModel.log_likelihood`) now preallocate each site's Zarr array and write each batch into a fixed slice, replacing the previous per-batch append. This avoids repeated Zarr resizing and is faster when the batch size is small and the number of batches is large. As a consequence, every return site must emit an axis-1 size equal to the input batch size; kernels with incompatible return sites raise `NotImplementedError` ([#213](https://github.com/markean/aimz/issues/213)).

### Fixed

- Writer-thread startup errors while opening Zarr output groups are now reported through the existing writer error path and queued items are drained before shutdown, preventing the main thread from waiting indefinitely when a background writer fails before consuming its queue ([#210](https://github.com/markean/aimz/issues/210)).

### Removed

- The `scikit-learn` dependency ([#199](https://github.com/markean/aimz/issues/199)).

## [v0.11.0](https://github.com/markean/aimz/releases/tag/v0.11.0) - 2026-04-29

### Changed

- Removed package-level logging configuration from `aimz/__init__.py`. `aimz` no longer sets a log level, attaches a `StreamHandler(sys.stdout)`, or calls `logging.captureWarnings(True)` on import; the `aimz` logger now only has a `logging.NullHandler()` attached.
Configuring handlers, levels, and warnings capture is the responsibility of the application.
Log messages emitted by {class}`~aimz.ImpactModel` were also refined (trailing ellipses were removed and posterior sampling now reports the number of samples being drawn), and the output-directory cleanup notice raised when {meth}`~aimz.ImpactModel.predict_on_batch` and {meth}`~aimz.ImpactModel.log_likelihood` encounter an error is now logged at the `warning` level (previously `debug`) ([#192](https://github.com/markean/aimz/issues/192)).

### Fixed

- Fixed {meth}`~aimz.ImpactModel.sample_prior_predictive` failing on multi-device meshes with `ValueError: in_specs ... does not match the specs of the input ... @obs`. The probe batch used to trace the kernel and draw global prior samples is now built with `batch_size=1` and `device=None`, preventing JAX's sharding-in-types from propagating the `obs` mesh axis onto global (non-batched) sample sites that are later passed as the replicated `samples` argument to the {func}`jax.shard_map` sampler ([#194](https://github.com/markean/aimz/issues/194)).

## [v0.10.0](https://github.com/markean/aimz/releases/tag/v0.10.0) - 2026-04-17

### Added

- Added support for Python 3.14.
- {meth}`~aimz.ImpactModel.estimate_effect` now accepts an `on_batch` keyword argument.
When ``True``, predictions are dispatched through {meth}`~aimz.ImpactModel.predict_on_batch` and any raw `dict` results are automatically converted to {class}`xarray.DataTree` ([#180](https://github.com/markean/aimz/issues/180)).

### Changed

- {class}`~aimz.utils.data.ArrayDataset` now employs NumPy-based indexing in {class}`~aimz.utils.data.ArrayLoader` instead of triggering JAX tracing on each batch ([#168](https://github.com/markean/aimz/issues/168)).
- Changed the default value of `to_jax` in {class}`~aimz.utils.data.ArrayDataset` from `True` to `False` to avoid redundant conversion ([#170](https://github.com/markean/aimz/issues/170)).

### Fixed

- Fixed auto-computed `batch_size` rounding down to zero on multi-device setups when `MAX_ELEMENTS // num_samples` is smaller than the number of devices ([#172](https://github.com/markean/aimz/issues/172)).
- `ArrayLoader.pad_array` now pads with NumPy when given NumPy arrays, avoiding premature device transfers, and skips padding entirely when `n_pad` is zero ([#174](https://github.com/markean/aimz/issues/174)).

## [v0.9.1](https://github.com/markean/aimz/releases/tag/v0.9.1) - 2025-12-08

### Fixed

- Fixed {func}`jax.shard_map` closure error for sharded `rng_key` in parallelism methods when using JAX 0.8 and newer versions ([#140](https://github.com/markean/aimz/issues/140)).

## [v0.9.0](https://github.com/markean/aimz/releases/tag/v0.9.0) - 2025-11-16

### Added

- Added the class method {meth}`~aimz.ImpactModel.cleanup_models` to clean up temporary directories for all active model instances ([#136](https://github.com/markean/aimz/issues/136)).

### Changed

- The output subdirectory naming convention has changed from using only a timestamp to the pattern `<timestamp>_<caller_name>/`, where `<caller_name>` is the name of the method that triggered the write operation ([#138](https://github.com/markean/aimz/issues/138)).
- Lowered the logging level for exceptions during temporary directory cleanup from `exception` to `debug` to reduce console noise.

## [v0.8.1](https://github.com/markean/aimz/releases/tag/v0.8.1) - 2025-10-23

### Changed

- The minimum required versions are: Dask 2025.7, JAX 0.8, and Xarray 2025.7.
- Replaced deprecated `jax.experimental.shard_map.shard_map` with {func}`jax.shard_map` to ensure compatibility with JAX 0.8 and newer versions ([#128](https://github.com/markean/aimz/issues/128)).
- Logging exception messages are displayed before the writer thread is shut down, providing a more immediate response for {meth}`~aimz.ImpactModel.predict` and {meth}`~aimz.ImpactModel.log_likelihood`, especially when interrupted by the keyboard ([#130](https://github.com/markean/aimz/issues/130)).

## [v0.8.0](https://github.com/markean/aimz/releases/tag/v0.8.0) - 2025-10-14

### Added

- Extended MLflow autologging to support the {meth}`~aimz.ImpactModel.fit_on_batch` method ([#119](https://github.com/markean/aimz/issues/119)).
- Added `__str__` and `__repr__` methods to the {class}`~aimz.ImpactModel` ([#118](https://github.com/markean/aimz/issues/118)).
- {class}`~aimz.model.KernelSpec` now includes a `sample_sites` attribute listing all stochastic sample sites in the model kernel ([#125](https://github.com/markean/aimz/issues/125)).

## [v0.7.0](https://github.com/markean/aimz/releases/tag/v0.7.0) - 2025-09-29

### Added

- `output_dir` attribute to the root and group nodes of {class}`xarray.DataTree` objects returned by {meth}`~aimz.ImpactModel.sample_prior_predictive`, {meth}`~aimz.ImpactModel.predict`, and {meth}`~aimz.ImpactModel.log_likelihood`, specifying the directory where results are saved ([#85](https://github.com/markean/aimz/issues/85)).
- Introduced the public {class}`~aimz.model.KernelSpec` dataclass and the {attr}`~aimz.ImpactModel.kernel_spec` attribute on {class}`~aimz.ImpactModel`.
This exposes a lazily-built, cached structural specification of the user kernel (fields: ``traced``, ``return_sites``, ``output_observed``) so training and predictive methods avoid redundant model tracing ([#98](https://github.com/markean/aimz/issues/98)).
- When available, an `output_dir` attribute is added to the root node of {class}`xarray.DataTree` object returned by {meth}`~aimz.ImpactModel.estimate_effect`, specifying the directory where results are saved ([#110](https://github.com/markean/aimz/issues/110)).

### Changed

- All `tqdm` progress bars now use `dynamic_ncols=True` to adjust column width dynamically ([#93](https://github.com/markean/aimz/issues/93)).
- {meth}`~aimz.ImpactModel.fit_on_batch`, {meth}`~aimz.ImpactModel.sample_prior_predictive_on_batch`, {meth}`~aimz.ImpactModel.sample_prior_predictive`, and {meth}`~aimz.ImpactModel.train_on_batch` now reuse the cached {attr}`~aimz.ImpactModel.kernel_spec` and avoid redundant model tracing ([#98](https://github.com/markean/aimz/issues/98)).
- {meth}`~aimz.ImpactModel.set_posterior_sample` no longer accepts a `return_sites` parameter; downstream methods can now set it explicitly ([#100](https://github.com/markean/aimz/issues/100)).
- {meth}`~aimz.ImpactModel.set_posterior_sample` now raises an error when an empty posterior dictionary (`{}`) is provided ([#101](https://github.com/markean/aimz/issues/101)).
- {meth}`~aimz.ImpactModel.sample_prior_predictive_on_batch` and {meth}`~aimz.ImpactModel.sample_prior_predictive` now include posterior samples in the returned results if available ([#103](https://github.com/markean/aimz/issues/103)).
- {meth}`~aimz.ImpactModel.sample_prior_predictive_on_batch`, {meth}`~aimz.ImpactModel.sample_prior_predictive`, {meth}`~aimz.ImpactModel.sample`, {meth}`~aimz.ImpactModel.sample_posterior_predictive_on_batch`, {meth}`~aimz.ImpactModel.sample_posterior_predictive`, {meth}`~aimz.ImpactModel.predict_on_batch`, and {meth}`~aimz.ImpactModel.predict` can now accept a single `str` or an iterable of `str` values for the `return_sites` parameter ([#107](https://github.com/markean/aimz/issues/107)).
- {meth}`~aimz.ImpactModel.sample_prior_predictive_on_batch` returns the default output site along with deterministic sites when `return_sites` is not specified, to be consistent with the behavior of other sampling methods ([#108](https://github.com/markean/aimz/issues/108)).
- {meth}`~aimz.ImpactModel.estimate_effect` returns a `posterior` group node in the {class}`xarray.DataTree` object when posterior samples are available, to be consistent with other methods ([#110](https://github.com/markean/aimz/issues/110)).
- Subdirectories under {attr}`~aimz.ImpactModel.temp_dir` now include microseconds in their names to avoid duplicates and file-exists errors ([#110](https://github.com/markean/aimz/issues/110)).

### Fixed

- Methods in {class}`~aimz.ImpactModel` no longer include an empty `posterior` data variable in root node of the returned {class}`xarray.DataTree` when no posterior samples are available ([#91](https://github.com/markean/aimz/issues/91)).

## [v0.6.0](https://github.com/markean/aimz/releases/tag/v0.6.0) - 2025-09-14

### Added

- {meth}`~aimz.ImpactModel.sample_prior_predictive_on_batch`, {meth}`~aimz.ImpactModel.sample`, {meth}`~aimz.ImpactModel.sample_posterior_predictive_on_batch`, and {meth}`~aimz.ImpactModel.predict_on_batch` methods in {class}`~aimz.ImpactModel` now support a `return_datatree` parameter. When set to `True` (by default), results are returned as an {class}`xarray.DataTree`; otherwise, a `dict` is returned ([#74](https://github.com/markean/aimz/issues/74)).
- MLflow integration for {class}`~aimz.ImpactModel` ([#71](https://github.com/markean/aimz/issues/71)).

### Changed

- Methods in {class}`~aimz.ImpactModel` now automatically determine the `batch_size` if it is not provided, based on the input data and number of samples ([#70](https://github.com/markean/aimz/issues/70)).
- {meth}`~aimz.ImpactModel.sample_posterior_predictive_on_batch` and {meth}`~aimz.ImpactModel.sample_posterior_predictive` no longer accept the `in_sample` argument. Results are now always written to the `posterior_predictive` group.

### Removed

- Removed the `tqdm` dependency ([#80](https://github.com/markean/aimz/issues/80)).

### Fixed

- Methods in {class}`~aimz.ImpactModel` now handle empty posterior dictionaries (`{}`) gracefully instead of failing when no posterior samples are available ([#76](https://github.com/markean/aimz/issues/76)).

## [v0.5.0](https://github.com/markean/aimz/releases/tag/v0.5.0) - 2025-09-01

### Added

- Added a `return_sites` parameter to the {meth}`~aimz.ImpactModel.predict` and {meth}`~aimz.ImpactModel.predict_on_batch` methods in {class}`~aimz.ImpactModel`, allowing users to specify which sites to include in the output ([#55](https://github.com/markean/aimz/issues/55)).
- {meth}`~aimz.ImpactModel.sample_prior_predictive_on_batch`, replacing {meth}`~aimz.ImpactModel.sample_prior_predictive` ([#67](https://github.com/markean/aimz/issues/67)).
- {meth}`~aimz.ImpactModel.sample_posterior_predictive_on_batch`, replacing {meth}`~aimz.ImpactModel.sample_posterior_predictive` ([#67](https://github.com/markean/aimz/issues/67)).

### Changed

- Switched documentation build system from MkDocs to Sphinx and ReadTheDocs ([https://aimz.readthedocs.io](https://aimz.readthedocs.io)).
- Added input `X` validation to {meth}`~aimz.ImpactModel.sample_prior_predictive` ([#65](https://github.com/markean/aimz/issues/65)).
- Exposed {class}`~aimz.ImpactModel` at the top-level package, allowing `from aimz import ImpactModel` ([#67](https://github.com/markean/aimz/issues/67)).
- {meth}`~aimz.ImpactModel.sample_prior_predictive` now returns a {class}`xarray.DataTree` instead of a dictionary, and writes outputs to files like the other methods ([#67](https://github.com/markean/aimz/issues/67)).
- {meth}`~aimz.ImpactModel.sample_posterior_predictive` is now an alias of {meth}`~aimz.ImpactModel.predict` and returns a {class}`xarray.DataTree` ([#67](https://github.com/markean/aimz/issues/67)).

### Fixed

- Enhanced data array validation to preserve device placement for JAX arrays ([#53](https://github.com/markean/aimz/issues/53)).
- Fixed incompatibility with Zarr when models output arrays in `bfloat16` by automatically promoting them to `float32` before saving ([#57](https://github.com/markean/aimz/issues/57)).
- Fixed the error message in {meth}`~aimz.ImpactModel.sample_posterior_predictive` when `self.param_output` is passed as an argument, which previously incorrectly referenced {meth}`~aimz.ImpactModel.sample_prior_predictive` ([#65](https://github.com/markean/aimz/issues/65)).

## [v0.4.0](https://github.com/markean/aimz/releases/tag/v0.4.0) - 2025-08-18

### Added

- Support for NumPyro MCMC in {class}`~aimz.ImpactModel`, including {meth}`~aimz.ImpactModel.fit_on_batch`, {meth}`~aimz.ImpactModel.sample`, and {meth}`~aimz.ImpactModel.set_posterior_sample` methods ([#35](https://github.com/markean/aimz/issues/35)).

### Changed

- {class}`~aimz.ImpactModel` methods {meth}`~aimz.ImpactModel.predict`, {meth}`~aimz.ImpactModel.predict_on_batch`, {meth}`~aimz.ImpactModel.log_likelihood`, and {meth}`~aimz.ImpactModel.estimate_effect` now return outputs as xarray DataTree instead of ArviZ InferenceData. Dimension names now follow the `dim_N` convention instead of the previous `dimN` style ([#49](https://github.com/markean/aimz/issues/49)).
- {meth}`~aimz.ImpactModel.fit`, {meth}`~aimz.ImpactModel.fit_on_batch`, and {meth}`~aimz.ImpactModel.train_on_batch` methods in {class}`~aimz.ImpactModel` now check for `"/"` in kernel site names to ensure compatibility with xarray DataTree ([#49](https://github.com/markean/aimz/issues/49)).

### Removed

- Removed the `arviz` dependency ([#49](https://github.com/markean/aimz/issues/49)).

### Fixed

- {meth}`~aimz.ImpactModel.predict` in {class}`~aimz.ImpactModel` now checks for available posterior samples before falling back to {meth}`~aimz.ImpactModel.predict_on_batch`.
- {class}`~aimz.utils.data.ArrayLoader` validates that `batch_size` is a positive integer.

## [v0.3.2](https://github.com/markean/aimz/releases/tag/v0.3.2) - 2025-08-13

### Changed

- Updated {meth}`~aimz.ImpactModel.predict` and {meth}`~aimz.ImpactModel.predict_on_batch` to check for available posterior samples before returning outputs. This prevents errors when posterior samples are not defined based on the model specification.

## [v0.3.1](https://github.com/markean/aimz/releases/tag/v0.3.1) - 2025-08-02

### Fixed

- {class}`~aimz.utils.data.ArrayDataset` and {class}`~aimz.utils.data.ArrayLoader` now preserve the order in which input arrays are provided, ensuring consistent input mapping in methods like {meth}`~aimz.ImpactModel.predict` and {meth}`~aimz.ImpactModel.log_likelihood` ([#43](https://github.com/markean/aimz/issues/43)).

## [v0.3.0](https://github.com/markean/aimz/releases/tag/v0.3.0) - 2025-07-18

### Changed

- {class}`~aimz.ImpactModel` initialization parameter `vi` has been renamed to `inference` for compatibility with MCMC in future releases ([#36](https://github.com/markean/aimz/issues/36)).
- {class}`~aimz.ImpactModel` now supports {class}`~aimz.utils.data.ArrayLoader` for both input and output data ([#24](https://github.com/markean/aimz/issues/24)).
- Renamed the posterior sample attribute of {class}`~aimz.ImpactModel` from {attr}`~aimz.ImpactModel.posterior_samples_` to {attr}`~aimz.ImpactModel.posterior`, which is now initialized to `None` ([#25](https://github.com/markean/aimz/issues/25)).
- {class}`~aimz.utils.data.ArrayLoader` and {class}`~aimz.utils.data.ArrayDataset` no longer require the `torch` dependency. {class}`~aimz.utils.data.ArrayDataset` now accepts only named arrays, and {class}`~aimz.utils.data.ArrayLoader` yields tuples of a dictionary and a padding integer ([#26](https://github.com/markean/aimz/issues/26)).

### Removed

- Removed the `torch` dependency ([#26](https://github.com/markean/aimz/issues/26)).

## [v0.2.0](https://github.com/markean/aimz/releases/tag/v0.2.0) - 2025-07-10

### Added

- {meth}`~aimz.ImpactModel.train_on_batch` and {meth}`~aimz.ImpactModel.fit_on_batch` methods to {class}`~aimz.ImpactModel` ([#15](https://github.com/markean/aimz/issues/15)).
- Custom {class}`~aimz.utils.data.ArrayDataset` class for handling data in {class}`~aimz.ImpactModel`, removing the need for the `jax-dataloader` dependency ([#14](https://github.com/markean/aimz/issues/14)).
- GitHub Pages documentation site ([#10](https://github.com/markean/aimz/issues/10)).
- Installation instructions in the documentation site ([#10](https://github.com/markean/aimz/issues/10)).
- {class}`~aimz.utils.data.ArrayLoader` class supports `shuffle` parameter for epoch training for {meth}`~aimz.ImpactModel.fit` ([#15](https://github.com/markean/aimz/issues/15)).

### Changed

- Adopted {mod}`jax.typing` module for improved type hints.
- Removed unnecessary JAX array type conversion in {class}`~aimz.ImpactModel` methods.
- The {meth}`~aimz.ImpactModel.fit` method now uses epoch-based (minibatch) training ([#15](https://github.com/markean/aimz/issues/15)).
- Updated {meth}`~aimz.ImpactModel.fit`, {meth}`~aimz.ImpactModel.train_on_batch`, and {meth}`~aimz.ImpactModel.fit_on_batch` to train the model using the internal SVI state, continuing from the last state if available ([#15](https://github.com/markean/aimz/issues/15)).

### Removed

- Removed the `jax-dataloader` dependency ([#14](https://github.com/markean/aimz/issues/14)).
- Removed the `guide` property, as it is part of the `vi` property.

## [v0.1.0](https://github.com/markean/aimz/releases/tag/v0.1.0) - 2025-06-27

### Added

- Initial public release.
