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

"""Tests for the examples in the docstrings."""

import doctest
from importlib import import_module
from pkgutil import walk_packages

import pytest

import aimz


@pytest.mark.parametrize(
    "name",
    [name for _, name, _ in walk_packages(aimz.__path__, prefix="aimz.")],
)
def test_docstring_examples(name: str) -> None:
    """The examples in a module's docstrings run as written, importing what they use."""
    result = doctest.testmod(
        import_module(name),
        globs={},
        optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE,
    )
    assert result.failed == 0
