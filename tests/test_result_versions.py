import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from transcribe import Segment, TranscribeResult
from ui import queue_state
from ui.record_options import RecordOptions
from ui.recording_metadata import load_recording, recordings_dir, relocate_entry
from ui.result_versions import list_versions, save_version, versions_dir
from ui.version_viewer import RecordingVersionsDialog


class ResultVersionsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        # Isolate all recording snapshots from the user's saved versions.
        state = patch.object(queue_state, "_STATE_PATH", root / "queue.json")
        state.start()
        self.addCleanup(state.stop)
        self.source = root / "пример.wav"
        self.source.write_bytes(b"synthetic")
        self.stamp = queue_state.file_fingerprint(self.source)
        self.result = TranscribeResult([Segment(0.123456, 1.77777, "Исправлено вручную", "Ирина")], "ru",
                                       duration_audio=1.77777, warnings=["пример"])

    def test_snapshot_preserves_editor_fields_and_newest_first_order(self):
        canonical = queue_state.saved_result_path(self.source, self.stamp)
        canonical.parent.mkdir()
        canonical.write_text("Основная версия", encoding="utf-8")
        prior = save_version(self.source, self.stamp, self.result)
        edited = replace(self.result, segments=[replace(self.result.segments[0], text="Новая правка")])
        latest = save_version(self.source, self.stamp, edited)
        self.assertEqual(list_versions(self.source, self.stamp), [latest, prior])
        self.assertEqual(latest.parent, canonical.parent / "versions" / load_recording(self.source).recording_id)
        data = json.loads(prior.read_text(encoding="utf-8"))
        self.assertEqual(data["segments"], [vars(self.result.segments[0])])
        self.assertEqual(data["warnings"], self.result.warnings)
        self.assertEqual(data["source_fingerprint"], list(self.stamp))
        self.assertEqual(canonical.read_text(encoding="utf-8"), "Основная версия")

    def test_matching_snapshots_do_not_duplicate_even_if_requested_concurrently(self):
        with ThreadPoolExecutor(max_workers=2) as workers:
            paths = list(workers.map(lambda _: save_version(self.source, self.stamp, self.result), range(2)))
        self.assertEqual(paths[0], paths[1])
        self.assertEqual(list_versions(self.source, self.stamp), [paths[0]])

    def test_changed_source_does_not_inherit_history(self):
        saved = save_version(self.source, self.stamp, self.result)
        self.source.write_bytes(b"replacement with different contents")
        with self.assertRaises(OSError):
            save_version(self.source, self.stamp, self.result)
        self.assertEqual(list_versions(self.source, self.stamp), [saved])
        self.assertEqual(list_versions(self.source, queue_state.file_fingerprint(self.source)), [])

    def test_explicit_relink_uses_one_history_directory_for_both_names(self):
        source = self.source
        stamp = self.stamp
        previous = save_version(source, stamp, self.result)
        relocated = source.with_name("новое имя.wav")
        source.rename(relocated)
        relocate_entry(queue_state.QueueEntry(source), relocated, known_source=stamp)
        self.assertEqual(list_versions(relocated, stamp), [previous])
        self.assertEqual(save_version(relocated, stamp, self.result), previous)
        latest = save_version(relocated, stamp, replace(self.result, language="en"))
        self.assertEqual(latest.parent, previous.parent)
        self.assertEqual(list_versions(source, stamp), [latest, previous])
        self.assertEqual(len(list(recordings_dir().glob("*.json"))), 1)
        self.assertEqual(len(list((recordings_dir() / "links").glob("*.json"))), 1)

    def test_relink_without_history_or_metadata_writes_no_card_or_directory(self):
        relocated = self.source.with_name("новое имя.wav")
        self.source.rename(relocated)
        relocate_entry(queue_state.QueueEntry(self.source), relocated, known_source=self.stamp)
        self.assertEqual(list_versions(relocated, self.stamp), [])
        self.assertFalse(recordings_dir().exists())
        self.assertFalse(versions_dir(relocated, self.stamp).parent.exists())

    def test_partial_disk_write_cannot_publish_or_replace_a_snapshot(self):
        saved = save_version(self.source, self.stamp, self.result)
        original = saved.read_bytes()
        with patch("ui.queue_state.json.dump", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                save_version(self.source, self.stamp, replace(self.result, language="en"))
        self.assertEqual(list(versions_dir(self.source, self.stamp).iterdir()), [saved])
        self.assertEqual(saved.read_bytes(), original)

    def test_viewing_and_copying_do_not_change_either_version(self):
        first = save_version(self.source, self.stamp, self.result)
        last = save_version(self.source, self.stamp, TranscribeResult(language="ru"))
        contents = [p.read_bytes() for p in (last, first)]
        viewer = RecordingVersionsDialog(self.source, self.stamp)
        self.addCleanup(viewer.close)
        self.assertTrue(viewer._text.isReadOnly())
        self.assertEqual(viewer._text.toPlainText(), "Речь не обнаружена")
        viewer._versions.setCurrentIndex(1)
        with patch("ui.version_viewer.QApplication.clipboard") as clipboard:
            viewer._copy.click()
        self.assertIn("Ирина: Исправлено вручную", clipboard.return_value.setText.call_args.args[0])
        self.assertEqual([p.read_bytes() for p in (last, first)], contents)
        last.write_bytes(b"{")
        viewer._versions.setCurrentIndex(0)
        self.assertFalse(viewer._copy.isEnabled())
        self.assertIn("Не удалось прочитать", viewer._text.toPlainText())
        viewer._versions.setCurrentIndex(1)
        self.assertTrue(viewer._copy.isEnabled())

    def test_empty_view_and_result_commands(self):
        viewer = RecordingVersionsDialog(self.source, self.stamp)
        self.addCleanup(viewer.close)
        self.assertFalse(viewer._copy.isEnabled())
        self.assertFalse(viewer._open_folder.isEnabled())
        self.assertFalse(versions_dir(self.source, self.stamp).exists())
        controls = RecordOptions()
        self.addCleanup(controls.close)
        self.assertTrue(controls._retranscribe.isHidden())
        self.assertTrue(controls._versions.isHidden())
        events = []
        controls.retranscribe_requested.connect(lambda: events.append("rerun"))
        controls.versions_requested.connect(lambda: events.append("versions"))
        controls.set_result_actions(True, can_rerun=False)
        self.assertFalse(controls._retranscribe.isEnabled())
        controls._versions.click()
        controls.set_result_actions(True)
        controls._retranscribe.click()
        self.assertEqual(events, ["versions", "rerun"])
