"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def fresh_gliner_check():
    """`gliner_available()` is cached per process (the model folder doesn't
    change while the product runs). Tests do change it, so re-check for
    each test: otherwise one test's temporary cache folder decides
    whether every later test masks with GLiNER."""
    from mcp_rag.privacy.gliner_detector import gliner_available

    gliner_available.cache_clear()
    yield
    gliner_available.cache_clear()
