"""Replicate Cog predictor for Cohere Transcribe 2.0 + Speaker Diarization + SRT/VTT/JSON."""
from __future__ import annotations

import os
import sys
from typing import Any

from cog import BasePredictor, Input, Path

sys.path.insert(0, os.path.dirname(__file__))
from pipeline import CohereTranscribePipeline  # noqa: E402


class Predictor(BasePredictor):
    def setup(self) -> None:
        self.models: dict[str, CohereTranscribePipeline] = {}
        # Pre-load flagship 2B model into GPU memory for fast cold-to-warm predictions
        self.models["cohere-transcribe-2.0"] = CohereTranscribePipeline(
            model_id="CohereLabs/cohere-transcribe-2.0"
        )

    def _get_model(self, variant: str) -> CohereTranscribePipeline:
        if variant not in self.models:
            repo_id = (
                "CohereLabs/cohere-transcribe-2.0-nano"
                if variant == "cohere-transcribe-2.0-nano"
                else "CohereLabs/cohere-transcribe-2.0"
            )
            self.models[variant] = CohereTranscribePipeline(model_id=repo_id)
        return self.models[variant]

    def predict(
        self,
        audio: Path = Input(description="Audio or video file (MP3, WAV, M4A, OGG, MP4, WebM, etc.)"),
        model_variant: str = Input(
            description="Cohere Transcribe 2.0 (2B, highest accuracy) or Nano (450M, fastest)",
            choices=["cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"],
            default="cohere-transcribe-2.0",
        ),
        language: str = Input(
            description="Spoken language ISO code, or 'auto' for automatic detection across 14 languages",
            choices=[
                "auto", "ar", "de", "el", "en", "es", "fr", "it",
                "ja", "ko", "nl", "pl", "pt", "vi", "zh",
            ],
            default="auto",
        ),
        transcript_mode: str = Input(
            description="'verbatim' keeps fillers/repetitions (uh, um); 'clean' removes them for readable copy",
            choices=["clean", "verbatim"],
            default="clean",
        ),
        word_timestamps: bool = Input(
            description="Return 10ms encoder word timestamps and generate SRT/VTT subtitles",
            default=True,
        ),
        diarize: str = Input(
            description="Speaker diarization backend: 'none', 'speechbrain' (Apache-2.0, no token), or 'pyannote' (requires hf_token)",
            choices=["none", "speechbrain", "pyannote"],
            default="none",
        ),
        num_speakers: int = Input(
            description="Expected number of speakers (0 = automatic estimation)",
            default=0,
            ge=0,
            le=20,
        ),
        hf_token: str = Input(
            description="Optional Hugging Face token (only required when diarize='pyannote')",
            default="",
        ),
    ) -> dict[str, Any]:
        pipe = self._get_model(model_variant)
        return pipe.transcribe_file(
            str(audio),
            language=None if language == "auto" else language,
            transcript_mode=transcript_mode,  # type: ignore[arg-type]
            word_timestamps=word_timestamps,
            diarize=diarize,  # type: ignore[arg-type]
            num_speakers=num_speakers if num_speakers > 0 else None,
            hf_token=hf_token.strip() or None,
        )
