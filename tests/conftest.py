"""Shared fixtures: the synthetic research store, served in place of the real one.

Tests never open the live store and never reach the network. `research_store.load` is
replaced by a `FakeStore` for the duration of a test; `research_store.describe` is the real,
pure registry lookup.
"""

import pytest
import research_store

from tests.fake_store import FakeStore, SyntheticRecord


@pytest.fixture(scope="session")
def synthetic() -> SyntheticRecord:
    """Two months of a synthetic station, the record every workflow test reads."""
    return SyntheticRecord.generate()


@pytest.fixture
def serve(monkeypatch):
    """Serve `research_store.load` from the given fake store until the test ends."""

    def install(store: FakeStore) -> FakeStore:
        monkeypatch.setattr(research_store, "load", store.load)
        return store

    return install
