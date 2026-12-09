"""
OpenAI-compatible `/v1/audio/transcriptions` FastAPI server for Cohere Transcribe 2.0 & Nano.

Adds what raw model weights omit:
- Long audio/video ffmpeg extraction & silence-aware chunking
- `transcript_mode=verbatim|clean`
- Native 10ms SRT, VTT, verbose_json, and text responses
- Optional speaker diarization (`pyannote` or ungated Apache-2.0 `speechbrain`)
"""
from __future__ import annotations

import os
import re
import tempfile
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse

from pipeline import CohereTranscribePipeline, DiarizationBackend

MODEL_ID = os.getenv("COHERE_MODEL_ID", "CohereLabs/cohere-transcribe-2.0")
app = FastAPI(
    title="Cohere Transcribe 2.0 OpenAI-Compatible Server",
    version="1.0.0",
    description="Long-audio SRT/VTT/JSON transcription + speaker diarization for Cohere Transcribe 2.0 & Nano.",
)
_pipeline: CohereTranscribePipeline | None = None


def get_pipeline() -> CohereTranscribePipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = CohereTranscribePipeline(model_id=MODEL_ID)
    return _pipeline


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_ID}


@app.post("/v1/audio/transcriptions")
async def create_transcription(
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
    transcript_mode: Literal["clean", "verbatim"] = Form(default="clean"),
    response_format: Literal["json", "verbose_json", "text", "srt", "vtt"] = Form(default="json"),
    diarize: DiarizationBackend = Form(default="none"),
    num_speakers: int | None = Form(default=None),
):
    raw_suffix = os.path.splitext(file.filename or "audio.wav")[1].lower()
    suffix = raw_suffix if re.fullmatch(r"\.[a-z0-9]{1,8}", raw_suffix) else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        lang = language.strip().lower() if language and language.strip() and language != "auto" else None
        result = get_pipeline().transcribe_file(
            tmp_path,
            language=lang,
            transcript_mode=transcript_mode,
            word_timestamps=response_format in ("srt", "vtt", "verbose_json") or diarize != "none",
            diarize=diarize,
            num_speakers=num_speakers,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    headers = {
        "X-Alignment-Status": str(result.get("alignment_status", "unknown")),
        "X-Alignment-Language": str(result.get("alignment_language", "auto")),
    }
    if response_format == "text":
        return PlainTextResponse(result["text"], headers=headers)
    if response_format == "srt":
        return PlainTextResponse(result["srt"], media_type="application/x-subrip", headers=headers)
    if response_format == "vtt":
        return PlainTextResponse(result["vtt"], media_type="text/vtt", headers=headers)
    if response_format == "json":
        return JSONResponse({"text": result["text"]}, headers=headers)
    return JSONResponse(result, headers=headers)
