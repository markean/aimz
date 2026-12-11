---
name: Bug report
about: Report unexpected behavior, an error, or a documentation issue
title: ''
labels: ''
assignees: ''
---

## Description

Briefly describe what happened and what you expected instead.

## Minimal reproducible example

Provide a self-contained snippet with a minimal NumPyro kernel, synthetic data, and the `ImpactModel` call that triggers the issue:

```python
import jax
import numpy as np
import numpyro.distributions as dist
from numpyro import plate, sample
from aimz import ImpactModel

# Minimal kernel and ImpactModel call reproducing the issue
```

## Traceback or output

```text
Paste the full traceback, warning, or unexpected output here.
```

## Environment

Run `python -c "import sys, aimz, jax, numpyro; print(sys.version); print('aimz:', aimz.__version__, 'numpyro:', numpyro.__version__, 'jax:', jax.__version__, 'devices:', jax.devices())"` and paste the output:

- Python:
- `aimz`:
- `numpyro`:
- `jax` (backend and device count):
- OS:
