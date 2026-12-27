"""Check freshness against the effective runtime settings."""
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def run_signature_script(cwd):
    env = {**os.environ, "APP_BASE_DIR": str(cwd), "PYTHONPATH": str(REPO_ROOT)}
    env.pop("KNOWLEDGE_DIR", None)
    output = subprocess.check_output(
        [sys.executable, "-X", "utf8", "-c",
         "from bot.index_layout import input_signature; print(input_signature())"],
        cwd=cwd, env=env, encoding="utf-8",
    )
    return output.splitlines()[-1]


def test_signature_script_runs_and_is_stable():
    first = run_signature_script(REPO_ROOT)
    second = run_signature_script(REPO_ROOT)

    assert len(first) == 64, f"ожидался sha256, получено: {first!r}"
    assert first == second, "подпись должна быть детерминированной"


def test_signature_changes_when_knowledge_changes(tmp_path):
    """Правка базы знаний обязана менять подпись, иначе индекс не обновится."""

    workdir = tmp_path / "repo"
    (workdir / "knowledge").mkdir(parents=True)
    (workdir / "bot").mkdir()
    (workdir / "indexer.py").write_text("# stub", encoding="utf-8")
    (workdir / "settings.toml").write_text('[discord]\ntoken="test"\n[ai]\nembedding_model = "m"\n', encoding="utf-8")

    knowledge_file = workdir / "knowledge" / "a.json"
    knowledge_file.write_text("[]", encoding="utf-8")
    before = run_signature_script(workdir)

    knowledge_file.write_text('[discord]\ntoken="test"\n[{"id": "x"}]', encoding="utf-8")
    after = run_signature_script(workdir)

    assert before != after


def test_signature_changes_when_embedding_model_changes(tmp_path):
    """Смена модели должна вызывать переиндексацию: векторы несовместимы."""

    workdir = tmp_path / "repo"
    (workdir / "knowledge").mkdir(parents=True)
    settings_file = workdir / "settings.toml"

    settings_file.write_text('[discord]\ntoken="test"\n[ai]\nembedding_model = "model-a"\n', encoding="utf-8")
    before = run_signature_script(workdir)

    settings_file.write_text('[discord]\ntoken="test"\n[ai]\nembedding_model = "model-b"\n', encoding="utf-8")
    after = run_signature_script(workdir)

    assert before != after


def test_signature_ignores_unrelated_bot_code(tmp_path):
    """Правка handlers.py не должна тянуть переиндексацию с загрузкой модели."""

    workdir = tmp_path / "repo"
    bot_dir = workdir / "bot"
    bot_dir.mkdir(parents=True)
    (workdir / "knowledge").mkdir()
    (workdir / "settings.toml").write_text('[discord]\ntoken="test"\n[ai]\nembedding_model = "m"\n', encoding="utf-8")

    handlers = bot_dir / "handlers.py"
    handlers.write_text("# version 1", encoding="utf-8")
    before = run_signature_script(workdir)

    handlers.write_text("# version 2, много изменений", encoding="utf-8")
    after = run_signature_script(workdir)

    assert before == after


def test_signature_uses_override_and_custom_directory(tmp_path):
    (tmp_path / "settings.toml").write_text('[discord]\ntoken="test"\n[paths]\nknowledge="custom"\n')
    (tmp_path / "custom").mkdir()
    first = run_signature_script(tmp_path)
    (tmp_path / "settings.local.toml").write_text('[discord]\ntoken="test"\n[ai]\nembedding_model="another"\n')
    second = run_signature_script(tmp_path)
    (tmp_path / "custom" / "new.md").write_text("New article")
    assert first != second != run_signature_script(tmp_path)
