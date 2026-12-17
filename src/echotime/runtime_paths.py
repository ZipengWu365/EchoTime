"""Resolve repository assets when EchoTime runs from source or from an installed wheel."""

from __future__ import annotations

from pathlib import Path


def resolve_repo_subdir(*parts: str, sentinel: str | None = None) -> Path:
    """Prefer source assets, then the wheel's frozen runtime resources.

    The working-directory fallback remains available for legacy layouts, but
    installed packages do not require a repository alongside the caller.
    """
    relative = Path(*parts)
    package = Path(__file__).resolve().parent
    checkout = package.parent.parent / relative
    bundled = package / "data" / "runtime" / relative
    # In a wheel, ../../examples is a sibling of site-packages. An unrelated
    # file there must not override the runtime data shipped with this version.
    candidates = [checkout, bundled] if package.parent.name == "src" else [bundled, checkout]
    candidates.append(Path.cwd() / relative)
    for candidate in candidates:
        found = candidate.is_dir() if sentinel is None else (candidate / sentinel).is_file()
        if found:
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    required = relative if sentinel is None else relative / sentinel
    raise FileNotFoundError(f"Missing EchoTime resource {required}. Searched: {searched}")
