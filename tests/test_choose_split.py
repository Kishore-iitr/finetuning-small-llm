import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("choose", ROOT / "scripts" / "choose_grpo_split.py")
choose = importlib.util.module_from_spec(spec)
spec.loader.exec_module(choose)


def test_mix_only_when_s1_declines_fewer_than_b0():
    assert choose.choose(acc_b0=0.90, acc_s1=0.85) == "grpo_mix"
    assert choose.choose(acc_b0=0.90, acc_s1=0.90) == "grpo"
    assert choose.choose(acc_b0=0.85, acc_s1=0.90) == "grpo"
