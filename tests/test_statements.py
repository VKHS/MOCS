"""Every registered check of ``python -m mocs verify`` holds."""

import pytest

from mocs.verify import REGISTRY


@pytest.mark.parametrize("statement, function", REGISTRY, ids=[function.__name__ for _, function in REGISTRY])
def test_statement(statement, function):
    failed = [(quantity, expected, computed) for quantity, expected, computed, passed in function() if not passed]
    assert not failed, f"{statement}: {failed}"
