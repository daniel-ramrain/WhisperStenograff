import os
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from ui.hardware import MemoryInfo, assess_config
from ui.queue_issue_panel import QueueIssuePanel


class IssuePanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.panel = QueueIssuePanel()
        self.path = Path("example.mp4")
        self.settings = dict(device="cuda", model="large-v3-turbo", compute_type="float16",
                             batch_size=3, diarize=True)
        self.memory = MemoryInfo(True, 8.60, 5.81, 16.40, 5.20)

    def tearDown(self):
        self.panel.deleteLater()

    def show(self, **kw):
        estimate = assess_config(self.settings, self.memory, longest_seconds=54.0, suggest=False)
        self.panel.set_issue(self.path, "Отложена", deferred=True, settings=self.settings,
                             recommendation=estimate, model_size=1.7, **kw)

    def test_vram_deficit_after_reserve_matches_bars(self):
        self.show(waiting=True)
        self.assertIn("0,84", self.panel._summary.text())
        self.assertIn("4,95", self.panel._figures[0].text())
        self.assertIn("5,79", self.panel._figures[1].text())
        self.assertLess(self.panel._bars[0].value(), self.panel._bars[1].value())
        self.assertIn("1,01", self.panel._other_budget.text())
        self.assertIn("автоматически", self.panel._policy.text())

    def test_known_ram_deficit_has_priority_over_sufficient_vram(self):
        self.memory.vram_free_gb = 8.00
        self.memory.ram_free_gb = 1.94
        self.show(waiting=False)
        self.assertIn("ОЗУ", self.panel._heading.text())
        self.assertIn("0,71", self.panel._summary.text())
        self.assertIn("Продолжите очередь", self.panel._policy.text())

    def test_missing_gpu_measurement_is_not_zero_capacity(self):
        self.memory.vram_free_gb = None
        self.show()
        self.assertEqual(self.panel._figures[0].text(), "неизвестно")
        self.assertTrue(self.panel._bars[0].isHidden())
        self.assertNotIn("ещё", self.panel._summary.text())

    def test_ordinary_error_has_only_configure_and_retry(self):
        self.show()
        self.panel.set_issue(self.path, "<missing source>", deferred=False)
        self.assertTrue(self.panel._memory.isHidden())
        self.assertTrue(self.panel._force.isHidden())
        self.assertFalse(self.panel._retry.isHidden())
        self.assertEqual(self.panel._reason.text(), "<missing source>")
        actions = []
        self.panel.settings_requested.connect(lambda: actions.append("settings"))
        self.panel.retry_requested.connect(lambda: actions.append("retry"))
        self.panel._configure.click()
        self.panel._retry.click()
        self.assertEqual(actions, ["settings", "retry"])
