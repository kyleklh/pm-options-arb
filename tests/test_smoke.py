"""Smoke test: confirms the package imports and the core libraries are installed."""


def test_package_imports():
    import pm_options_arb

    assert pm_options_arb.__version__


def test_core_dependencies_import():
    import numpy, pandas, pyarrow, requests, scipy, matplotlib  # noqa: F401
