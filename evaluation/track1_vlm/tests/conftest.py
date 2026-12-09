"""Tests run without the data package; those marked ``needs_data`` run only when one is configured (E2RUA_DATA or
ROBOQUIZ_DATA_ROOT), and those marked ``legacy_data`` only with the e2RUA paper release's package."""
import pytest

from datapkg import HAVE_DATA, LEGACY_DATA


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_data: needs the data package (E2RUA_DATA); skipped without it")
    config.addinivalue_line("markers", "legacy_data: needs the e2RUA paper release's data package (per-case runtime "
                                       "locks and capsules); skipped with the RoboQuiz Track 1 package")


def pytest_collection_modifyitems(config, items):
    no_data = pytest.mark.skip(reason="needs the data package (set E2RUA_DATA or ROBOQUIZ_DATA_ROOT)")
    no_legacy = pytest.mark.skip(reason="needs the e2RUA paper release's data package, not the RoboQuiz one")
    for item in items:
        if "needs_data" in item.keywords and not HAVE_DATA:
            item.add_marker(no_data)
        elif "legacy_data" in item.keywords and not LEGACY_DATA:
            item.add_marker(no_legacy)
