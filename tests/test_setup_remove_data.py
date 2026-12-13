"""Exercise opt-in data recognition without performing any deletion."""

import json
from pathlib import Path
from types import SimpleNamespace

from setup_remove_data import plan_local_cleanup
from windows_paths import windows_long_path


def write(path, content=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def export(source):
    return {"status": "done", "source_path": str(source), "source_file": source.name, "segments": [],
            "language": "ru", "duration_audio": 1, "duration_processing": 2}


def test_plan_lists_known_data_without_removing_it(tmp_path):
    paths = (
        "config.json", "tmp/queue.json", "tmp/whisperstenograff.lock", "logs/app.log.1",
        "result-state/" + "a" * 64 + ".json", "result-state/checkpoints/Запись.aaccedc0bd752d2e.json",
        "result-state/recordings/links/" + "b" * 64 + ".json",
        "result-state/versions/" + "c" * 64 + "/2026-12-13_16-14-12.123456Z_" + "b" * 32 + ".json",
        "models-cache/matplotlib/fontlist-v123.json", "models-cache/torch/hub/checkpoints/wav2vec2.pth",
        "models-cache/huggingface/hub/models--example--model/blobs/" + "a" * 64 + ".incomplete",
    )
    known = {write(tmp_path / name) for name in paths}
    foreign = {write(tmp_path / name) for name in (
        "tmp/interview.mp4", "result-state/договор.json", "models-cache/torch/hub/checkpoints/Голос.wav",
        "models-cache/custom/my-cache.bin", "logs/work-notes.txt", ".whisperstenograff-setup/owner",
    )}
    empty_cache = tmp_path / "models-cache/numba"
    empty_cache.mkdir()
    empty_custom = tmp_path / "models-cache/custom/Empty"
    empty_custom.mkdir()

    files, dirs = plan_local_cleanup(tmp_path)

    assert set(files) == known
    assert all(path.is_file() for path in known | foreign)
    assert empty_cache in dirs and empty_custom not in dirs
    assert dirs == sorted(set(dirs), key=lambda path: (-len(path.parts), path))
    assert tmp_path not in dirs and (tmp_path / ".whisperstenograff-setup") not in dirs


def test_only_verified_exports_are_removed_and_sources_are_protected(tmp_path):
    root = tmp_path / "Stenograff"
    foreign = tmp_path / "Вне установки.txt"
    write(foreign, "outside")
    source = write(root / "output/Оригинал.txt", "user document")
    derived = write(root / "output/Получено.txt", "export")
    changed = write(root / "output/Правки.srt", "edited by user")
    legacy_source = write(root / "result-state" / ("a" * 64 + ".json"), "source named like a result")
    json_export = write(root / "output/Получено.json", json.dumps(export(legacy_source)))
    lookalike = write(root / "output/Другой.json", '{"source_path":"not an export"}')
    queue = write(root / "tmp/queue.json", json.dumps({"files": [
        str(source),
        {"path": str(root / "Видео.mp4"), "completion": {"outputs": {
            "txt": [str(derived), [derived.stat().st_size, derived.stat().st_mtime_ns]],
            "srt": [str(changed), [0, changed.stat().st_mtime_ns]],
        }}},
        {"path": str(source), "completion": {"outputs": {
            "txt": [str(source), [source.stat().st_size, source.stat().st_mtime_ns]],
        }}},
        {"path": str(root / "Вторая.mp4"), "completion": {"outputs": {
            "txt": [str(foreign), [foreign.stat().st_size, foreign.stat().st_mtime_ns]],
        }}},
    ]}))

    files, _ = plan_local_cleanup(windows_long_path(root))

    assert set(files) == {windows_long_path(path) for path in (queue, derived, json_export)}
    assert all(path.is_file() for path in (foreign, source, derived, changed, legacy_source, lookalike))


def test_nested_repositories_installations_and_links_are_skipped(tmp_path, monkeypatch):
    git = tmp_path / "models-cache/torch/hub/checkpoints"
    write(git / ".git", "gitdir: C:/existing/repo")
    write(git / "important.pth")
    other = tmp_path / "result-state/recordings"
    write(other / ".whisperstenograff-setup/owner", "owner")
    write(other / ("a" * 64 + ".json"))
    linked = tmp_path / "tmp"
    write(linked / "queue.json")
    real_lstat = Path.lstat

    def lstat(path, *args, **kwargs):
        if path == linked:
            return SimpleNamespace(st_mode=0o040000, st_file_attributes=0x400)
        assert linked not in path.parents, "attempted to follow a junction"
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", lstat)

    files, dirs = plan_local_cleanup(tmp_path)

    assert files == []
    assert not {git, other, linked}.intersection(dirs)
