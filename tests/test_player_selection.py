"""Verify lazy playback with Qt's media backend and short local PCM files."""

import time
import wave

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication

from ui.audio_player import AudioPlayer, AUDIO_AVAILABLE


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication(["player-tests", "-platform", "offscreen"])


@pytest.fixture(params=["audio output", "no output"])
def transport(request, app):
    if not AUDIO_AVAILABLE:
        pytest.skip("QtMultimedia is unavailable")
    from PySide6.QtMultimedia import QMediaDevices

    if request.param == "audio output" and QMediaDevices.defaultAudioOutput().isNull():
        pytest.skip("No default audio device")
    widget = AudioPlayer()
    if request.param == "no output":
        widget._player.setAudioOutput(None)
    else:
        widget._audio.setMuted(True)
    yield widget
    widget.set_source(None)
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture
def clips(tmp_path):
    paths = [tmp_path / "first.wav", tmp_path / "second.wav"]
    for path in paths:
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(bytes(8 * 16000 * 2))
    return paths


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(15)
    assert predicate()


def test_first_timecode_and_repeat_selection_preserve_playback(transport, clips):
    player = transport._player
    starts = []
    def record_start(state):
        if state == player.PlaybackState.PlayingState:
            starts.append(player.position())

    player.playbackStateChanged.connect(record_start)
    transport.set_source(clips[0])
    assert player.source().isEmpty()
    transport.play_from(2.5)
    wait_for(lambda: bool(starts))
    assert starts[0] == pytest.approx(2500, abs=100)
    wait_for(lambda: player.position() > 2650)

    source_changes = QSignalSpy(player.sourceChanged)
    state_changes = QSignalSpy(player.playbackStateChanged)
    before = player.position()
    transport.set_source(clips[0])
    assert player.position() >= before
    assert state_changes.count() == source_changes.count() == 0

    transport._play_btn.click()
    wait_for(lambda: player.playbackState() == player.PlaybackState.PausedState)
    paused = player.position()
    QTest.qWait(100)
    assert player.position() == paused
    transport._play_btn.click()
    wait_for(lambda: len(starts) == 2)
    assert starts[1] == pytest.approx(paused, abs=100)
    wait_for(lambda: player.position() > paused)


@pytest.mark.parametrize("wait_until_playing", [False, True])
def test_selecting_next_file_waits_for_explicit_play(transport, clips, wait_until_playing):
    player = transport._player
    transport.set_source(clips[0])
    transport.play_from(2)
    if wait_until_playing:
        wait_for(lambda: player.playbackState() == player.PlaybackState.PlayingState)
    transport.set_source(clips[1])
    source_changes = QSignalSpy(player.sourceChanged)
    QTest.qWait(150)
    assert player.playbackState() == player.PlaybackState.StoppedState
    assert player.source().isEmpty()
    assert player.position() == 0
    assert source_changes.count() == 0

    transport._play_btn.click()
    wait_for(lambda: player.playbackState() == player.PlaybackState.PlayingState)
    assert player.source().toLocalFile() == clips[1].as_posix()
    assert player.position() < 1500


def test_failed_preview_explains_the_error_and_next_file_can_play(transport, clips, tmp_path):
    invalid = tmp_path / "invalid.mp3"
    invalid.write_bytes(b"synthetic invalid audio")
    transport.set_source(invalid)
    transport._play_btn.click()
    wait_for(lambda: not transport._error_label.isHidden())
    assert "воспроизвести" in transport._error_label.text()
    transport.set_source(clips[0])
    assert transport._error_label.isHidden()
    transport._play_btn.click()
    wait_for(lambda: transport._player.playbackState() == transport._player.PlaybackState.PlayingState)
