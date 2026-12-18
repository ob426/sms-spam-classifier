import pytest

from src.data import load_messages, split_data


def test_full_dataset_shape(messages):
    # 5,574 rows in the raw file, 403 of which are exact duplicates.
    assert len(messages) == 5171
    assert set(messages["label"]) == {"ham", "spam"}
    assert messages["text"].is_unique
    assert (messages["y"] == (messages["label"] == "spam")).all()


def test_raw_row_count_without_dedup():
    assert len(load_messages(drop_duplicates=False)) == 5574


def test_quotes_are_kept_literally(tiny_tsv):
    df = load_messages(tiny_tsv)
    assert len(df) == 3  # one duplicate removed
    assert 'He said "ok" and left' in set(df["text"])


def test_unknown_label_raises(tmp_path):
    bad = tmp_path / "bad.tsv"
    bad.write_text("ham\thello\nphishing\tclick here\n", encoding="utf-8")
    with pytest.raises(ValueError, match="phishing"):
        load_messages(bad)


def test_split_is_stratified_and_disjoint(messages):
    X_train, X_test, y_train, y_test = split_data(messages)
    assert len(X_train) + len(X_test) == len(messages)
    assert set(X_train).isdisjoint(set(X_test))
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_split_is_reproducible(messages):
    a = split_data(messages)[1]
    b = split_data(messages)[1]
    assert list(a.index) == list(b.index)
