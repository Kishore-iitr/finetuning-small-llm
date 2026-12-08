"""find_done_run: which finished evals a re-run of the Kaggle notebook may skip."""

import json

from toolcall.runlog import find_done_run


def _write(d, run_id, system_id="S1", split="test", adapter="/ckpt/final", n=1240, subset=None):
    run = {
        "run_id": run_id,
        "system_id": system_id,
        "config": {"system": {"backend": {"adapter": adapter}}},
        "dataset": {"split": split, "n": n, "sha256": "abc", "subset": subset},
    }
    (d / f"{run_id}.json").write_text(json.dumps(run))


def test_finds_matching_full_run(tmp_path):
    _write(tmp_path, "20261208-1_S1")
    assert find_done_run(tmp_path, "S1", "test", "/ckpt/final", 1240, "abc") == "20261208-1_S1"


def test_ignores_partial_subset_and_other_runs(tmp_path):
    _write(tmp_path, "a", n=640)  # crashed half-way
    _write(tmp_path, "b", subset="first 20")
    _write(tmp_path, "c", adapter="/ckpt/checkpoint-250")
    _write(tmp_path, "d", split="xlam_test")
    _write(tmp_path, "e", system_id="B0", adapter=None)
    assert find_done_run(tmp_path, "S1", "test", "/ckpt/final", 1240, "abc") is None
    assert find_done_run(tmp_path, "S1", "test", "/ckpt/final", 1240, "other-sha") is None
    assert find_done_run(tmp_path, "B0", "test", None, 1240, "abc") == "e"


def test_missing_dir_or_bad_json(tmp_path):
    assert find_done_run(tmp_path / "nope", "S1", "test", None, 1, "abc") is None
    (tmp_path / "x.json").write_text("{not json")
    assert find_done_run(tmp_path, "S1", "test", None, 1, "abc") is None
