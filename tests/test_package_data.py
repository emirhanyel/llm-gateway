"""The built wheel must contain the non-Python files the app reads at runtime.

Docker installs the project as a wheel (`uv sync --no-editable`), so a file that is in the
source tree but not in the wheel is missing in production while every other test passes.
"""

import os
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Package data loaded at runtime (see gateway.config.DEFAULT_PRICING_FILE).
REQUIRED_PACKAGE_DATA = ("gateway/observability/pricing.yaml",)


def missing_package_data(
    wheel: Path, required: tuple[str, ...] = REQUIRED_PACKAGE_DATA
) -> list[str]:
    with zipfile.ZipFile(wheel) as zf:
        names = set(zf.namelist())
    return [path for path in required if path not in names]


def find_uv() -> str | None:
    # `uv run` exports its own path as UV; fall back to PATH.
    return os.environ.get("UV") or shutil.which("uv")


@pytest.fixture(scope="module")
def built_wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    uv = find_uv()
    if uv is None:
        if os.environ.get("CI"):
            pytest.fail("uv not found: the wheel package-data check must run in CI")
        pytest.skip("uv not found; run the tests with `uv run pytest`")
    out_dir = tmp_path_factory.mktemp("dist")
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(out_dir), "--quiet", str(PROJECT_ROOT)],
        check=True,
        timeout=300,
    )
    [wheel] = out_dir.glob("*.whl")
    return wheel


def test_built_wheel_contains_package_data(built_wheel: Path) -> None:
    assert missing_package_data(built_wheel) == []


def test_built_wheel_package_data_matches_source(built_wheel: Path) -> None:
    with zipfile.ZipFile(built_wheel) as zf:
        for path in REQUIRED_PACKAGE_DATA:
            assert zf.read(path) == (PROJECT_ROOT / path).read_bytes(), path


def test_check_detects_a_missing_file(tmp_path: Path) -> None:
    wheel = tmp_path / "broken-0.0.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as zf:
        zf.writestr("gateway/__init__.py", "")

    assert missing_package_data(wheel) == list(REQUIRED_PACKAGE_DATA)
