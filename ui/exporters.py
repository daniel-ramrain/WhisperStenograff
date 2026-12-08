"""Export transcription results to TXT, SRT, DOCX, JSON."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

from ui.queue_state import atomic_write_json, read_diarization_pending

if TYPE_CHECKING:
    from transcribe import Segment, TranscribeResult


@contextmanager
def _atomic_output(path: Path):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _ts_short(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def format_segment_text(seg: Segment) -> str:
    return f"[{_ts_short(seg.start)} - {_ts_short(seg.end)}] {seg.speaker}: {seg.text}"


def export_txt(result: TranscribeResult, path: Path, *, user_note: str | None = None) -> Path:
    with _atomic_output(path) as temporary, temporary.open("w", encoding="utf-8") as f:
        if user_note:
            f.write(f"Примечание к записи:\n{user_note}\n\nРасшифровка:\n")
        for seg in result.segments:
            f.write(format_segment_text(seg) + "\n")
    return path


def export_srt(result: TranscribeResult, path: Path) -> Path:
    with _atomic_output(path) as temporary, temporary.open("w", encoding="utf-8") as f:
        for i, seg in enumerate(result.segments, 1):
            f.write(f"{i}\n")
            f.write(f"{_ts(seg.start)} --> {_ts(seg.end)}\n")
            f.write(f"[{seg.speaker}] {seg.text}\n\n")
    return path


def export_json(result: TranscribeResult, path: Path, *, source_path: Path | None = None,
                user_note: str | None = None) -> Path:
    data = _json_payload(result, source_path)
    if user_note:
        data["user_note"] = user_note
    atomic_write_json(path, data, indent=2)
    return path


def save_editor_json(result: TranscribeResult, path: Path, *, source_path: Path, auto_speakers: bool) -> None:
    """Keep the text and its requested next step in the same atomic local write."""
    data = _json_payload(result, source_path)
    if data["diarization_pending"]:
        data["auto_speakers"] = auto_speakers
    atomic_write_json(path, data, indent=2)


def _json_payload(result: TranscribeResult, source_path: Path | None) -> dict:
    no_speech = result.no_speech
    data = {
        "status": "no_speech" if no_speech else "done",
        "diarization_pending": result.diarization_pending and not no_speech,
        "language": result.language,
        "duration_audio": round(result.duration_audio, 2),
        "duration_processing": round(result.duration_processing, 2),
        "speakers": result.speakers,
        "segments": [
            {
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "speaker": seg.speaker,
                "text": seg.text,
            }
            for seg in result.segments
        ],
    }
    if source_path is not None:
        data["source_path"] = str(source_path.resolve())
        data["source_file"] = source_path.name
    return data


def load_json_result(path: Path) -> TranscribeResult:
    from transcribe import Segment, TranscribeResult

    data = json.loads(path.read_text(encoding="utf-8"))
    result = TranscribeResult(
        segments=[Segment(**segment) for segment in data["segments"]],
        language=data["language"],
        duration_audio=data["duration_audio"],
        duration_processing=data["duration_processing"],
    )
    result.diarization_pending = read_diarization_pending(data, no_speech=result.no_speech)
    return result


def export_docx(result: TranscribeResult, path: Path, *, user_note: str | None = None) -> Path:
    from docx import Document
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()

    style = doc.styles["Normal"]
    font = style.font
    font.name = "Segoe UI"
    font.size = Pt(11)

    doc.add_heading("Транскрибация", level=1)

    info = doc.add_paragraph()
    info.add_run(
        f"Язык: {result.language}  |  "
        f"Аудио: {result.duration_audio:.0f}с  |  "
        f"Спикеры: {', '.join(result.speakers)}"
    )
    info.style = doc.styles["Normal"]
    info_run = info.runs[0]
    info_run.font.size = Pt(9)
    info_run.font.color.rgb = RGBColor(128, 128, 128)

    doc.add_paragraph()

    if user_note:
        doc.add_heading("Примечание к записи", level=2)
        doc.add_paragraph(user_note)
        doc.add_heading("Расшифровка", level=2)

    if result.no_speech:
        doc.add_paragraph("Речь не обнаружена.")

    current_speaker = None
    for seg in result.segments:
        if seg.speaker != current_speaker:
            current_speaker = seg.speaker
            speaker_para = doc.add_paragraph()
            speaker_run = speaker_para.add_run(f"\n{current_speaker}")
            speaker_run.bold = True
            speaker_run.font.size = Pt(10)
            speaker_run.font.color.rgb = RGBColor(70, 130, 180)

        para = doc.add_paragraph()
        time_run = para.add_run(f"[{_ts_short(seg.start)}] ")
        time_run.font.size = Pt(9)
        time_run.font.color.rgb = RGBColor(128, 128, 128)
        text_run = para.add_run(seg.text)
        text_run.font.size = Pt(11)

    with _atomic_output(path) as temporary:
        doc.save(str(temporary))
    return path


def export_all(result: TranscribeResult, output_dir: Path, stem: str, *,
               source_path: Path | None = None, user_note: str | None = None) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "txt": export_txt(result, output_dir / f"{stem}.txt", user_note=user_note),
        "srt": export_srt(result, output_dir / f"{stem}.srt"),
        "docx": export_docx(result, output_dir / f"{stem}.docx", user_note=user_note),
        "json": export_json(result, output_dir / f"{stem}.json", source_path=source_path, user_note=user_note),
    }
