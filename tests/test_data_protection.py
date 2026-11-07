"""Garante que dados confidenciais da Praso nunca sejam versionados por acidente."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git não encontrado")


def is_ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "-q", path], cwd=ROOT, capture_output=True, check=False
    )
    return result.returncode == 0


@pytest.mark.parametrize(
    "path",
    [
        "data/raw/customers.csv",
        "data/raw/orders.csv",
        "data/processed/customers_features.csv",
        "data/processed/any.parquet",
        "data/sandbox/jane/test.csv",
        "data/any.pkl",
        "notebooks/sample.csv",
        "deliverables/findings/customer_rows.xlsx",
    ],
)
def test_confidential_data_is_gitignored(path):
    assert is_ignored(path), f"{path} não está sendo ignorado pelo Git"


@pytest.mark.parametrize(
    "path",
    [
        "data/.gitkeep",
        "data/raw/.gitkeep",
        "data/processed/.gitkeep",
        "data/sandbox/.gitkeep",
    ],
)
def test_data_folders_are_kept(path):
    assert not is_ignored(path), f"{path} deveria ser versionado para a pasta existir"
