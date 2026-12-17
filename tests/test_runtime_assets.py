"""Source, wheel and legacy resource resolution must work independently of cwd."""

from pathlib import Path

from echotime import runtime_paths


def _resource(root: Path) -> Path:
    directory = root / "examples" / "data"
    directory.mkdir(parents=True)
    (directory / "sentinel.json").write_text("{}", encoding="utf-8")
    return directory


def test_installed_package_uses_bundled_assets_away_from_checkout(tmp_path, monkeypatch):
    package = tmp_path / "environment" / "lib" / "python3.12" / "site-packages" / "echotime"
    expected = _resource(package / "data" / "runtime")
    elsewhere = tmp_path / "unrelated_working_directory"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(runtime_paths, "__file__", str(package / "runtime_paths.py"))

    assert runtime_paths.resolve_repo_subdir("examples", "data", sentinel="sentinel.json") == expected


def test_source_checkout_resources_take_precedence_over_packaged_copies(tmp_path, monkeypatch):
    repository = tmp_path / "checkout"
    package = repository / "src" / "echotime"
    expected = _resource(repository)
    _resource(package / "data" / "runtime")
    monkeypatch.setattr(runtime_paths, "__file__", str(package / "runtime_paths.py"))

    assert runtime_paths.resolve_repo_subdir("examples", "data", sentinel="sentinel.json") == expected


def test_legacy_working_directory_fallback_remains_available(tmp_path, monkeypatch):
    package = tmp_path / "environment" / "lib" / "python3.12" / "site-packages" / "echotime"
    working_directory = tmp_path / "legacy"
    expected = _resource(working_directory)
    monkeypatch.chdir(working_directory)
    monkeypatch.setattr(runtime_paths, "__file__", str(package / "runtime_paths.py"))

    assert runtime_paths.resolve_repo_subdir("examples", "data", sentinel="sentinel.json") == expected


def test_wheel_prefers_its_own_data_to_environment_and_cwd(tmp_path, monkeypatch):
    lib = tmp_path / "lib" / "python3.12"
    package = lib / "site-packages" / "echotime"
    expected = _resource(package / "data" / "runtime")
    _resource(lib)
    _resource(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runtime_paths, "__file__", str(package / "runtime_paths.py"))

    assert runtime_paths.resolve_repo_subdir("examples", "data", sentinel="sentinel.json") == expected


def test_analysis_import_without_tutorial_files(tmp_path):
    """Model the incomplete 0.17.1 wheel, without changing the installed package."""
    import shutil
    import subprocess
    import sys

    package = tmp_path / "site-packages" / "echotime"
    package.mkdir(parents=True)
    for module in Path(runtime_paths.__file__).parent.glob("*.py"):
        shutil.copyfile(module, package / module.name)

    probe = """
import sys
sys.path.insert(0, sys.argv[1])
import echotime
from echotime import docs_site, real_tutorial_data
assert echotime.dtw_distance([1, 2, 3], [1, 2, 3]) == 0
for resource, read in (
    ("real_example_sources.json", real_tutorial_data.treasury_yields_2024),
    ("plot_weekly_traffic_similarity.py", lambda: docs_site._load_example_source("example.py")),
):
    try:
        read()
    except FileNotFoundError as exc:
        assert resource in str(exc)
    else:
        raise AssertionError(f"Expected an actionable error for missing {resource}")
"""
    subprocess.run(
        [sys.executable, "-I", "-c", probe, str(package.parent)], cwd=tmp_path, check=True
    )


def test_legacy_data_dir_attribute():
    from echotime.real_tutorial_data import DATA_DIR

    assert (DATA_DIR / "real_example_sources.json").is_file()
