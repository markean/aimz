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

"""Dataclass for kernel metadata."""

from dataclasses import dataclass


@dataclass(frozen=True)
class KernelSpec:
    """The kernel's sites, as its traces recorded them.

    The model traces the kernel once per distinct set of argument names and non-array
    values, and merges each trace's sites into the spec. A site the kernel records
    only for some arguments appears once a call with them has run. A call without a
    trace of its own, such as :meth:`~aimz.ImpactModel.predict` with a data loader,
    uses the sites traced so far.

    Attributes:
        traced: Whether a trace has run.
        sample_sites: The sample sites, latent and observed, seen in traces; before
            any trace, the sites of a posterior set with
            :meth:`~aimz.ImpactModel.set_posterior_sample`.
        return_sites: The default return sites: the output, then the deterministic
            sites.
        output_observed: Whether a trace observed the output site.

    Examples:
        >>> from aimz.testing import make_data, make_model
        >>> X, y, trt = make_data()
        >>> im = make_model().fit_on_batch(
        ...     X, y, trt=trt, num_steps=1000, progress=False
        ... )
        >>> im.kernel_spec.sample_sites
        ('b', 'w', 'tau', 'sigma', 'y')
        >>> im.kernel_spec.return_sites
        ('y', 'mu')
    """

    traced: bool
    sample_sites: tuple[str, ...]
    return_sites: tuple[str, ...]
    output_observed: bool
