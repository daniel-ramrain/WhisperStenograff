"""Offscreen intake interactions using short synthetic metadata only."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from ui.hardware import MemoryInfo
from ui.intake import IntakePage


class IntakeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.page = IntakePage()
        self.file = Path("example.mp4")
        self.other = Path("second.mp4")
        self.files = [self.file, self.other]
        self.defaults = dict(device="cpu", compute_type="int8", model="large-v3-turbo",
                             batch_size=2, diarize=True)
        self.durations = {self.file:494.0, self.other:12.0}
        self.page._memory_ready(MemoryInfo(True,8.60,7.30,16.40,8.00,"RTX"), True)
        self.context()

    def context(self, **kw):
        self.page.set_context(self.files,self.defaults,durations=self.durations,**kw)

    def tearDown(self):
        self.page.deleteLater()

    def test_legacy_language_visible_only_for_its_recording(self):
        language = self.page._language
        self.context(selected=self.file, overrides={"language": "de"})
        self.assertEqual(language.currentText(), "Сохранённый язык (de)")
        self.assertFalse(language.model().item(language.currentIndex()).isEnabled())
        self.context(selected=self.other)
        self.assertEqual([language.itemData(i) for i in range(language.count())], ["ru", "en"])

    def test_cpu_and_individual_gpu_use_one_estimator(self):
        self.assertIn("4,89",self.page._budget.text())
        self.assertIn("Доступно для запуска",self.page._breakdown.text())
        self.context(selected=self.file)
        events = []
        self.page.settings_changed.connect(lambda path, cfg: events.append((path,cfg)))
        self.page._device.setCurrentIndex(self.page._device.findData("cuda"))
        self.assertEqual(events[-1],(self.file,{"device":"cuda","compute_type":"float16"}))
        self.assertIn("5,61",self.page._budget.text())
        self.assertIn("видеопамяти",self.page._budget.text())
        self.page._reset.click()
        self.assertEqual(events[-1],(self.file,{}))
        self.assertIn("4,89",self.page._budget.text())

    def test_single_speaker_avoids_diarization_budget(self):
        self.context(selected=self.file)
        events = []
        self.page.settings_changed.connect(lambda _, cfg: events.append(cfg))
        self.page._speakers._mode.setCurrentIndex(self.page._speakers._mode.findData("exact"))
        self.page._speakers._count.setValue(1)
        self.assertEqual(events[-1]["speakers"],1)
        self.assertTrue(self.page._settings()["diarize"])
        self.assertNotIn("4,89",self.page._budget.text())
        self.assertTrue(self.page._token_btn.isHidden())
        self.page._speakers._mode.setCurrentIndex(self.page._speakers._mode.findData("auto"))
        self.assertIn("4,89",self.page._budget.text())

    def test_pending_one_speaker_has_no_memory_admission(self):
        self.context(selected=self.file, overrides={"speakers": 1}, text_ready=True, speakers_pending=True)
        self.assertIn("Один спикер", self.page._budget.text())
        self.assertTrue(self.page._breakdown.isHidden())
        self.assertTrue(self.page._advice.isHidden())
        self.assertEqual(self.page._start_one.text(), "Продолжить разметку")
        self.context(selected=self.other)
        self.assertFalse(self.page._breakdown.isHidden())
        self.assertFalse(self.page._advice.isHidden())

    def test_speaker_fallback_defaults_to_enabled_and_inherits_per_file(self):
        events = []
        self.page.settings_changed.connect(lambda path, options: events.append((path, options)))
        self.context(selected=self.file)
        self.assertTrue(self.page._defer_speakers.isChecked())
        self.page._defer_speakers.click()
        self.assertEqual(events[-1], (self.file, {"defer_speakers_on_memory": False}))
        self.context(selected=self.other)
        self.assertTrue(self.page._defer_speakers.isChecked())
        self.context(selected=self.file, overrides=events[-1][1])
        self.page._inherit("defer_speakers_on_memory")
        self.assertEqual(events[-1], (self.file, {}))
        self.assertTrue(self.page._defer_speakers.isChecked())
        self.page._diarization._buttons["Только текст"].click()
        self.assertTrue(self.page._fields["defer_speakers_on_memory"].isHidden())
        self.assertFalse(self.page._settings()["diarize"])
        self.context(selected=self.file,overrides={"archive_mode":True})
        self.assertTrue(self.page._diarization._buttons["Только текст"].isChecked())
        self.page._diarization._buttons["Текст с разделением на спикеров"].click()
        self.assertTrue(self.page._settings()["diarize"])
        self.assertFalse(self.page._settings()["archive_mode"])

    def test_intake_quotes_the_startable_text_stage_and_batch(self):
        self.defaults.update(device="cuda", compute_type="float16", auto_batch=True, batch_size=4)
        self.context(selected=self.other)
        self.page._memory_ready(MemoryInfo(True, 8.6, 4.8, 16.4, 6, "RTX"), True)
        self.assertIn("batch 4", self.page._card_context.text())
        self.assertIn("batch 1", self.page._advice.text())
        self.assertIn("автоматически", self.page._advice.text())
        self.assertEqual(self.page._start_one.text(), "Транскрибировать эту запись")
        self.assertTrue(self.page._try.isHidden())
        self.assertIn("5,97", self.page._budget.text())
        self.page._memory_ready(MemoryInfo(True, 8.6, 3.71, 16.4, 6, "RTX"), True)
        self.assertIn("batch 2", self.page._advice.text())
        self.assertIn("отдельным проходом", self.page._advice.text())
        self.assertTrue(self.page._try.isHidden())
        self.page._memory_ready(MemoryInfo(True, 8.6, 2.46, 16.4, 6, "RTX"), True)
        self.assertIn("batch 1", self.page._advice.text())
        self.assertIn("0,98", self.page._advice.text())

    def test_alignment_budget_uses_checkpoint_and_no_whisper_batch(self):
        self.defaults.update(device="cuda", compute_type="float16", auto_batch=True, batch_size=4)
        self.context(selected=self.other, alignment_pending=True)
        self.page._memory_ready(MemoryInfo(True, 8.6, 2.0, 16.4, 6, "RTX"), True)
        self.assertEqual(self.page._start_one.text(), "Продолжить выравнивание")
        self.assertIn("1,95", self.page._budget.text())
        self.assertNotIn("Размер Whisper", self.page._breakdown.text())
        self.assertNotIn("batch", self.page._card_context.text() + self.page._advice.text())
        self.assertIsNone(self.page._suggested_model)
        self.context(selected=self.other, alignment_pending=True, overrides={"defer_speakers_on_memory": False})
        self.assertIn("3,55", self.page._budget.text())
        self.assertIn("В оценку входит разметка спикеров", self.page._card_context.text())

    def test_legacy_cpu_and_auto_batch(self):
        self.defaults.update(device="cuda", compute_type="float16", background_cpu=True, retry_smaller_batch=True)
        self.context()
        self.assertEqual(self.page._device.currentData(),"cpu")
        self.assertTrue(self.page._auto.isChecked())
        self.assertFalse(self.page._precision._buttons["float16"].isEnabled())
        self.assertEqual(self.page._settings()["compute_type"],"int8")

    def test_whole_queue_and_file_start_have_distinct_scopes(self):
        self.context(selected=self.file)
        events = []
        self.page.start_requested.connect(lambda path,force: events.append((path,force)))
        self.page._start_one.click()
        self.page._start_all.click()
        self.assertEqual(events,[(self.file,False),(None,False)])
        self.context(selected=self.file,running=True)
        self.assertFalse(self.page._start_one.isEnabled())
        self.assertFalse(self.page._start_all.isEnabled())

    def test_completed_file_opens_during_processing_and_speaker_job_uses_its_own_stage(self):
        requests = []
        self.page.start_requested.connect(lambda path, force: requests.append((path, force)))
        self.context(selected=self.file, text_ready=True, running=True)
        self.assertEqual(self.page._start_one.text(), "Открыть текст")
        self.page._start_one.click()
        self.assertEqual(requests, [(self.file, False)])
        self.context(selected=self.file, text_ready=True, speakers_pending=True)
        self.assertEqual(self.page._start_one.text(), "Продолжить разметку")
        self.assertIn("разметки спикеров", self.page._card_title.text())
        self.assertNotIn("Размер Whisper", self.page._breakdown.text())
        self.context(selected=self.file, text_ready=True, speakers_pending=True, running=True)
        self.assertFalse(self.page._start_one.isEnabled())

    def test_explicit_range_does_not_inherit_a_later_exact_count(self):
        self.context(selected=self.file)
        self.page._apply(dict(speakers=0, min_speakers=2, max_speakers=4))
        override = dict(self.page._overrides)
        self.defaults["speakers"] = 3
        self.context(selected=self.file, overrides=override)
        self.assertEqual(self.page._speakers.settings(),
                         dict(speakers=0, min_speakers=2, max_speakers=4))

    def test_changed_note_follows_its_file_after_failed_save(self):
        self.context(selected=self.file)
        events = []
        def write(path, text):
            events.append((path,text))
            self.page.set_saved(len(events)>1)
        self.page.note_changed.connect(write)
        self.page._note_edited("example note")
        self.context(selected=self.other)
        self.assertEqual(events,[(self.file,"example note")])
        self.assertFalse(self.page._retry_note.isHidden())
        self.context(selected=self.file)
        self.assertEqual(self.page._note.text(),"example note")
        self.assertTrue(self.page.retry_notes())
        self.assertEqual(len(events),2)

    def test_duration_refresh_does_not_change_focused_draft(self):
        self.context(selected=self.file)
        self.page._note.setText("draft")
        self.page._note_edited("draft")
        self.page.set_durations({})
        self.assertIn("+ аудио",self.page._budget.text())
        self.assertEqual(self.page._note.text(),"draft")

    def test_session_with_many_files_has_bounded_selectors(self):
        self.page.set_context([Path(f"record-{i}.mp4") for i in range(200)],self.defaults)
        self.assertLessEqual(self.page._chips.count(),5)
        self.assertIn("200",self.page._start_all.text())

    def test_refresh_uses_worker_pool(self):
        with patch("ui.intake.QThreadPool") as pool:
            self.page.refresh_memory()
            self.page.refresh_memory()
        pool.globalInstance.return_value.start.assert_called_once()

    def test_selected_mode_keeps_its_deficit_when_text_fits(self):
        self.defaults.update(device="cuda", compute_type="float16", auto_batch=False, batch_size=2)
        self.context(selected=self.other)
        self.page._memory_ready(MemoryInfo(True,8.59,5.41,16.44,4.58,"RTX"), True)
        self.assertIn("5,61", self.page._budget.text())
        self.assertIn("4,55", self.page._breakdown.text())
        self.assertIn("1,06 ГБ видеопамяти", self.page._advice.text())
        self.assertIn("4,01", self.page._advice.text())
        self.assertIn("автоматически", self.page._advice.text())
        self.assertTrue(self.page._try.isHidden())

    def test_start_count_matches_action_and_custom_batch_survives_reload(self):
        self.context(start_count=1)
        self.assertEqual(self.page._start_all.text(), "Транскрибировать 1 запись")
        self.context(start_count=0)
        self.assertFalse(self.page._start_all.isEnabled())
        self.context(selected=self.other, overrides={"batch_size": 9})
        self.assertTrue(self.page._batch._custom_entry)
        self.assertEqual(self.page._batch._number.value(), 9)
        self.page._batch._more.click()
        self.assertEqual(self.page._settings()["batch_size"], 4)
        self.assertFalse(self.page._batch._custom_entry)


if __name__=="__main__":
    unittest.main()
