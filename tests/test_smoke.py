"""Smoke test: confirms the package imports and pytest discovery works in CI."""

import earitation


def test_package_has_version():
    assert earitation.__version__ == "0.1.0"
