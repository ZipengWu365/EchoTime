"""A source checkout, an installed distribution and exported profiles must agree."""
from importlib.metadata import version

import echotime as et
from echotime.copydeck import PACKAGE_VERSION


def test_installed_version_matches_public_reports():
    assert version('echotime') == et.__version__ == PACKAGE_VERSION
    assert et.profile_series([0, 2, 1, 3, 2, 4, 3, 5]).package_version == et.__version__
    assert et.project_demo_manifest()['version'] == et.__version__


def test_imported_paths_and_starter_example():
    from echotime.real_tutorial_data import treasury_yields_2024
    from tsontology import compare_series
    assert compare_series is et.compare_series
    assert len(treasury_yields_2024()['values']) > 0
    assert et.dtw_distance([0, 1, 0], [0, 1, 0]) == 0.0
