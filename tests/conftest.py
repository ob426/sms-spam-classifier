import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_messages, split_data  # noqa: E402
from src.models import make_pipelines  # noqa: E402


@pytest.fixture(scope="session")
def messages():
    return load_messages()


@pytest.fixture(scope="session")
def splits(messages):
    return split_data(messages)


@pytest.fixture(scope="session")
def fitted_lr(splits):
    X_train, _, y_train, _ = splits
    return make_pipelines()["Logistic Regression"].fit(X_train, y_train)


@pytest.fixture
def tiny_tsv(tmp_path):
    path = tmp_path / "tiny.tsv"
    path.write_text(
        "ham\tSee you at 6, I'll bring the snacks\n"
        "spam\tWIN a FREE prize! Text WIN to 80086 now\n"
        "ham\tSee you at 6, I'll bring the snacks\n"
        'ham\tHe said "ok" and left\n',
        encoding="utf-8",
    )
    return path
