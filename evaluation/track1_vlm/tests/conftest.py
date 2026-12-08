"""Tests run without the data package; those marked ``needs_data`` run only when one is configured (E2RUA_DATA)."""
import pytest

from datapkg import HAVE_DATA


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_data: needs the e2RUA data package (E2RUA_DATA); skipped without it")


def pytest_collection_modifyitems(config, items):
    if HAVE_DATA:
        return
    skip = pytest.mark.skip(reason="needs the e2RUA data package (set E2RUA_DATA)")
    for item in items:
        if "needs_data" in item.keywords:
            item.add_marker(skip)
