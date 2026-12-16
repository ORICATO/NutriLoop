"""Artificial table, not a public image or a row of experiment data."""

import pytest


@pytest.fixture
def five():
    from nutri.fields.fixtures import synthetic

    return synthetic()
