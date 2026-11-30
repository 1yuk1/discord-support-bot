"""Тесты регрессионного стенда scripts/eval_bot.py."""

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_eval_module():
    import sys

    path = REPO_ROOT / "scripts" / "eval_bot.py"
    spec = importlib.util.spec_from_file_location("eval_bot_script", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["eval_bot_script"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_eval_cases_reference_valid_knowledge_ids():
    """Все ожидаемые ID статей в eval_bot.py реально существуют в базе знаний."""
    from bot.knowledge import load_knowledge

    eval_mod = _load_eval_module()
    existing_ids = {item["id"] for item in load_knowledge()}

    assert len(eval_mod.EVAL_CASES) >= 45
    seen_case_ids = set()
    for case in eval_mod.EVAL_CASES:
        assert case.id not in seen_case_ids, f"Дубликат id сценария: {case.id}"
        seen_case_ids.add(case.id)
        for doc_id in case.expected_doc_ids:
            assert doc_id in existing_ids, f"Кейс {case.id} ссылается на несуществующий блок БЗ: {doc_id}"


def test_eval_runs_offline_and_returns_metrics():
    eval_mod = _load_eval_module()
    report = eval_mod.run_evaluation(use_v2_features=False)
    assert report["total_cases"] == len(eval_mod.EVAL_CASES)
    assert 0.0 <= report["recall_at_2"] <= 1.0
    assert 0.0 <= report["mrr"] <= 1.0
    assert 0.0 <= report["action_accuracy"] <= 1.0
    assert len(report["details"]) == report["total_cases"]
