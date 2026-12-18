import re
import subprocess
import sys

import pytest

import src.predict as predict_mod

LINE = re.compile(r"^(spam|ham)\tP\(spam\)=(\d\.\d{3})\t\(threshold=(\d\.\d{2})\)$")


@pytest.fixture
def tmp_model(tmp_path, monkeypatch, fitted_lr):
    path = tmp_path / "model.pkl"
    predict_mod.save_model({"pipeline": fitted_lr, "threshold": 0.64}, path)
    monkeypatch.setattr(predict_mod, "MODEL_PATH", path)
    return path


def test_main_output_format(tmp_model, capsys):
    assert predict_mod.main(["WINNER!! Claim your £900 prize. Call 09061701461"]) == 0
    out = capsys.readouterr().out.strip()
    match = LINE.match(out)
    assert match, out
    assert match.group(1) == "spam"
    assert 0.64 <= float(match.group(2)) <= 1.0


def test_main_ham_and_threshold_override(tmp_model, capsys):
    predict_mod.main(["Running late, see you at the station in 10", "--threshold", "0.9"])
    match = LINE.match(capsys.readouterr().out.strip())
    assert match and match.group(1) == "ham"
    assert match.group(3) == "0.90"


def test_threshold_out_of_range_is_rejected(tmp_model):
    with pytest.raises(SystemExit):
        predict_mod.main(["hello", "--threshold", "1.5"])


def test_label_matches_probability_and_threshold(fitted_lr):
    model = {"pipeline": fitted_lr, "threshold": 0.64}
    for text in ["hi mum", "FREE ringtones! txt TONE to 87131"]:
        label, prob, t = predict_mod.predict(text, model)
        assert label == ("spam" if prob >= t else "ham")


def test_module_runs_as_cli():
    result = subprocess.run(
        [sys.executable, "-m", "src.predict", "Free entry! Text WIN to 80086 to claim your prize"],
        cwd=predict_mod.PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert LINE.match(result.stdout.strip()), result.stdout
