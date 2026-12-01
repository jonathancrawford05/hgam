"""Packaging: the version is stated once and the changelog and licence agree with it."""

import re
import tomllib
from pathlib import Path

import hgam

ROOT = Path(__file__).resolve().parents[1]


def test_version_is_single_sourced_from_the_package() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert "version" not in project
    assert project["dynamic"] == ["version"]
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?", hgam.__version__)


def test_changelog_has_a_section_for_the_version() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text()
    assert re.search(rf"^## {re.escape(hgam.__version__)}( |$)", changelog, flags=re.M)


def test_licence_is_gpl_2_or_later() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["license"] == "GPL-2.0-or-later"
    assert "GNU GENERAL PUBLIC LICENSE" in (ROOT / "LICENSE").read_text()
