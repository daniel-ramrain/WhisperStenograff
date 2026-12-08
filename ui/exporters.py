"""Export transcription results to TXT, SRT, DOCX, JSON."""

from __future__ import annotations

import json
from pathlib import Path

from transcribe import Segment, TranscribeResult
from ui.queue_state import atomic_write_json, read_diarization_pending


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


def export_txt(result: TranscribeResult, path: Path) -> Path:
    with open(path, "w", encoding="utf-8") as f:
        for seg in result.segments:
            f.write(
                f"[{_ts_short(seg.start)} - {_ts_short(seg.end)}] "
                f"{seg.speaker}: {seg.text}\n"
            )
    return path


def export_srt(result: TranscribeResult, path: Path) -> Path:
    with open(path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(result.segments, 1):
            f.write(f"{i}\n")
            f.write(f"{_ts(seg.start)} --> {_ts(seg.end)}\n")
            f.write(f"[{seg.speaker}] {seg.text}\n\n")
    return path


def export_json(result: TranscribeResult, path: Path, *, source_path: Path | None = None) -> Path:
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
    atomic_write_json(path, data, indent=2)
    return path


def load_json_result(path: Path) -> TranscribeResult:
    data = json.loads(path.read_text(encoding="utf-8"))
    result = TranscribeResult(
        segments=[Segment(**segment) for segment in data["segments"]],
        language=data["language"],
        duration_audio=data["duration_audio"],
        duration_processing=data["duration_processing"],
    )
    result.diarization_pending = read_diarization_pending(data, no_speech=result.no_speech)
    return result


def export_docx(result: TranscribeResult, path: Path) -> Path:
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

    doc.save(str(path))
    return path


def export_all(result: TranscribeResult, output_dir: Path, stem: str, *,
               source_path: Path | None = None) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return {
        "txt": export_txt(result, output_dir / f"{stem}.txt"),
        "srt": export_srt(result, output_dir / f"{stem}.srt"),
        "docx": export_docx(result, output_dir / f"{stem}.docx"),
        "json": export_json(result, output_dir / f"{stem}.json", source_path=source_path),
    }
