"""
Shared inference pipeline for Cohere Transcribe 2.0 & Nano:
- Long-audio silence-aware chunking (handles multi-hour audio safely on 16-24GB GPUs)
- Verbatim & Clean transcript modes
- Native 10ms word-level timestamps & forced alignment
- SRT, VTT, and structured JSON formatting
- Optional speaker diarization:
    * `pyannote` (pyannote/speaker-diarization-3.1 when HF_TOKEN is provided)
    * `speechbrain` (ungated Apache-2.0 ECAPA-TDNN + cosine clustering fallback)
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import soundfile as sf
import torch

SUPPORTED_LANGUAGES = (
    "ar", "de", "el", "en", "es", "fr", "it",
    "ja", "ko", "nl", "pl", "pt", "vi", "zh",
)

DiarizationBackend = Literal["none", "auto", "pyannote", "speechbrain"]


@dataclass
class WordTiming:
    text: str
    start: float
    end: float
    speaker: str | None = None


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None
    words: list[WordTiming] | None = None


def decode_to_16k_mono(input_path: str) -> np.ndarray:
    """Convert any audio/video file supported by ffmpeg into 16 kHz mono float32 PCM."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", input_path,
                "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", wav_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        audio, _ = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)


def split_audio_at_silence(
    audio: np.ndarray,
    sr: int = 16000,
    target_sec: int = 180,
    search_win_sec: int = 15,
) -> list[tuple[float, np.ndarray]]:
    """Split long audio near quiet frames so VRAM stays bounded on 16-24 GB GPUs."""
    total = len(audio)
    if total <= (target_sec + search_win_sec) * sr:
        return [(0.0, audio)]
    chunks: list[tuple[float, np.ndarray]] = []
    pos = 0
    while pos < total:
        end_target = pos + target_sec * sr
        if end_target >= total - search_win_sec * sr:
            chunks.append((pos / sr, audio[pos:]))
            break
        lo = max(pos + 60 * sr, end_target - search_win_sec * sr)
        hi = min(total, end_target + search_win_sec * sr)
        window = audio[lo:hi]
        frame = int(0.05 * sr)
        n_frames = max(1, len(window) // frame)
        rms = np.array(
            [np.sqrt(np.mean(window[i * frame : (i + 1) * frame] ** 2)) for i in range(n_frames)]
        )
        best = lo + int(np.argmin(rms)) * frame
        chunks.append((pos / sr, audio[pos:best]))
        pos = best
    return chunks


def _format_ts(sec: float, decimal_sep: str) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms == 1000:
        s += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{s:02d}{decimal_sep}{ms:03d}"


def build_segments(
    words: list[WordTiming],
    max_chars: int = 42,
    max_dur: float = 5.0,
) -> list[Segment]:
    """Group timed words into subtitle-friendly segments respecting speaker turns."""
    if not words:
        return []
    segments: list[Segment] = []
    cur: list[WordTiming] = []

    def flush() -> None:
        if not cur:
            return
        segments.append(
            Segment(
                start=cur[0].start,
                end=cur[-1].end,
                text=" ".join(w.text.strip() for w in cur if w.text.strip()),
                speaker=cur[0].speaker,
                words=list(cur),
            )
        )
        cur.clear()

    for w in words:
        if not w.text.strip():
            continue
        if cur:
            speaker_changed = w.speaker != cur[0].speaker
            joined = " ".join(x.text.strip() for x in cur + [w])
            duration = w.end - cur[0].start
            prev_ends_sentence = cur[-1].text.strip().endswith((".", "?", "!"))
            pause = w.start - cur[-1].end
            if (
                speaker_changed
                or len(joined) > max_chars
                or duration > max_dur
                or (prev_ends_sentence and pause > 0.25)
                or pause > 1.2
            ):
                flush()
        cur.append(w)
    flush()
    return segments


def segments_to_srt(segments: list[Segment], include_speakers: bool = True) -> str:
    lines: list[str] = []
    for idx, seg in enumerate(segments, 1):
        prefix = f"[{seg.speaker}] " if (include_speakers and seg.speaker) else ""
        lines.append(
            f"{idx}\n{_format_ts(seg.start, ',')} --> {_format_ts(seg.end, ',')}\n{prefix}{seg.text}\n"
        )
    return "\n".join(lines)


def segments_to_vtt(segments: list[Segment], include_speakers: bool = True) -> str:
    lines = ["WEBVTT\n"]
    for seg in segments:
        prefix = f"<v {seg.speaker}>" if (include_speakers and seg.speaker) else ""
        lines.append(
            f"{_format_ts(seg.start, '.')} --> {_format_ts(seg.end, '.')}\n{prefix}{seg.text}\n"
        )
    return "\n".join(lines)


def segments_to_txt(segments: list[Segment], include_speakers: bool = True) -> str:
    if not include_speakers or not any(s.speaker for s in segments):
        return " ".join(s.text for s in segments)
    merged: list[tuple[str, str]] = []
    for seg in segments:
        spk = seg.speaker or "Speaker 1"
        if merged and merged[-1][0] == spk:
            merged[-1] = (spk, f"{merged[-1][1]} {seg.text}")
        else:
            merged.append((spk, seg.text))
    return "\n".join(f"{spk}: {txt}" for spk, txt in merged)


class CohereTranscribePipeline:
    """Reusable long-audio Cohere Transcribe 2.0 + optional diarization engine."""

    def __init__(
        self,
        model_id: str = "CohereLabs/cohere-transcribe-2.0",
        device: str | None = None,
    ) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
        )
        if self.device != "cuda":
            self.model.to(self.device)
        self.model.eval()
        self._pyannote_pipe: Any = None
        self._ecapa_model: Any = None

    def _assign_speakers_pyannote(
        self,
        wav_path: str,
        words: list[WordTiming],
        hf_token: str,
        num_speakers: int | None = None,
    ) -> list[WordTiming]:
        from pyannote.audio import Pipeline as PyannotePipeline

        if self._pyannote_pipe is None:
            self._pyannote_pipe = PyannotePipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=hf_token,
            )
            if self.device == "cuda":
                self._pyannote_pipe.to(torch.device("cuda"))
        kwargs = {"num_speakers": num_speakers} if num_speakers else {}
        diarization = self._pyannote_pipe(wav_path, **kwargs)
        turns = [(turn.start, turn.end, spk) for turn, _, spk in diarization.itertracks(yield_label=True)]
        label_map: dict[str, str] = {}
        for w in words:
            best_spk = None
            best_overlap = 0.0
            for t_start, t_end, spk in turns:
                overlap = max(0.0, min(w.end, t_end) - max(w.start, t_start))
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_spk = spk
            if best_spk is None and turns:
                mid = 0.5 * (w.start + w.end)
                best_spk = min(turns, key=lambda t: abs(0.5 * (t[0] + t[1]) - mid))[2]
            if best_spk is not None:
                if best_spk not in label_map:
                    label_map[best_spk] = f"Speaker {len(label_map) + 1}"
                w.speaker = label_map[best_spk]
        return words

    def _assign_speakers_speechbrain(
        self,
        audio: np.ndarray,
        words: list[WordTiming],
        num_speakers: int | None = None,
    ) -> list[WordTiming]:
        import torchaudio
        from sklearn.cluster import AgglomerativeClustering
        from speechbrain.inference.speaker import EncoderClassifier

        if not hasattr(torchaudio, "list_audio_backends"):
            torchaudio.list_audio_backends = lambda: ["soundfile"]  # type: ignore[attr-defined]

        if self._ecapa_model is None:
            self._ecapa_model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                savedir=os.path.join(tempfile.gettempdir(), "ecapa_voxceleb"),
                run_opts={"device": self.device},
            )

        utterances: list[list[WordTiming]] = []
        cur: list[WordTiming] = []
        for w in words:
            if cur:
                gap = w.start - cur[-1].end
                if gap > 0.45 or (gap > 0.22 and cur[-1].text.strip().endswith((".", "?", "!"))):
                    utterances.append(cur)
                    cur = [w]
                    continue
            cur.append(w)
        if cur:
            utterances.append(cur)

        if len(utterances) <= 1:
            for w in words:
                w.speaker = "Speaker 1"
            return words

        sr = 16000
        embs = []
        for utt in utterances:
            st = max(0.0, utt[0].start - 0.05)
            en = min(len(audio) / sr, utt[-1].end + 0.05)
            if en - st < 0.35:
                mid = 0.5 * (st + en)
                st = max(0.0, mid - 0.2)
                en = min(len(audio) / sr, mid + 0.2)
            seg = torch.tensor(audio[int(st * sr) : int(en * sr)], dtype=torch.float32).unsqueeze(0)
            with torch.inference_mode():
                emb = self._ecapa_model.encode_batch(seg).squeeze().cpu().numpy()
            embs.append(emb / (np.linalg.norm(emb) + 1e-8))

        X = np.vstack(embs)
        if num_speakers and num_speakers >= 1:
            n_clusters = min(num_speakers, len(utterances))
            clustering = AgglomerativeClustering(n_clusters=n_clusters, metric="cosine", linkage="average")
        else:
            clustering = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=0.55,
                metric="cosine",
                linkage="average",
            )
        labels = clustering.fit_predict(X)
        label_map: dict[int, str] = {}
        for utt, lbl in zip(utterances, labels):
            lbl_int = int(lbl)
            if lbl_int not in label_map:
                label_map[lbl_int] = f"Speaker {len(label_map) + 1}"
            for w in utt:
                w.speaker = label_map[lbl_int]
        return words

    def transcribe_file(
        self,
        input_path: str,
        *,
        language: str | None = None,
        transcript_mode: Literal["clean", "verbatim"] = "clean",
        word_timestamps: bool = True,
        diarize: DiarizationBackend = "none",
        num_speakers: int | None = None,
        hf_token: str | None = None,
        segment_sec: int = 180,
    ) -> dict[str, Any]:
        if language and language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language '{language}'. Supported: {', '.join(SUPPORTED_LANGUAGES)}")
        audio = decode_to_16k_mono(input_path)
        duration_sec = round(len(audio) / 16000.0, 2)
        need_ts = word_timestamps or diarize != "none"
        chunks = split_audio_at_silence(audio, sr=16000, target_sec=segment_sec)

        raw_texts: list[str] = []
        words: list[WordTiming] = []
        for offset_sec, seg in chunks:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                seg_path = tmp.name
                sf.write(seg_path, seg, 16000)
            try:
                inputs = self.processor.apply_transcription_request(
                    seg_path,
                    language=language,
                    transcript_mode=transcript_mode,
                )
            finally:
                if os.path.exists(seg_path):
                    os.unlink(seg_path)
            chunk_idx = inputs.get("audio_chunk_index")
            inputs_dev = inputs.to(self.model.device, dtype=self.model.dtype)
            with torch.inference_mode():
                if need_ts:
                    outputs = self.model.generate(**inputs_dev, return_alignment_logits=True)
                    per_chunk = self.processor.decode(outputs.sequences, skip_special_tokens=True)
                    joined = self.processor.decode(
                        outputs.sequences,
                        skip_special_tokens=True,
                        audio_chunk_index=chunk_idx,
                    )[0]
                    raw_texts.append(joined.strip())
                    aligned = self.processor.align_word_timestamps(
                        per_chunk,
                        outputs.alignment_logits,
                        inputs_dev["attention_mask"],
                        language=language or "en",
                        audio_chunk_index=chunk_idx,
                    )
                    entry = aligned[0] if isinstance(aligned, list) else aligned
                    for w in entry.get("chunks", []):
                        st, en = w["timestamp"]
                        if st is not None and en is not None:
                            words.append(
                                WordTiming(
                                    text=w["text"],
                                    start=round(float(st) + offset_sec, 3),
                                    end=round(float(en) + offset_sec, 3),
                                )
                            )
                else:
                    outputs = self.model.generate(**inputs_dev)
                    joined = self.processor.decode(
                        outputs,
                        skip_special_tokens=True,
                        audio_chunk_index=chunk_idx,
                    )[0]
                    raw_texts.append(joined.strip())

        diarizer_used = "none"
        if diarize != "none" and words:
            token = hf_token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
            use_pyannote = diarize == "pyannote" or (diarize == "auto" and bool(token))
            if use_pyannote:
                if not token:
                    raise ValueError("diarize='pyannote' requires HF_TOKEN with access to pyannote/speaker-diarization-3.1")
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    full_wav = tmp.name
                    sf.write(full_wav, audio, 16000)
                try:
                    words = self._assign_speakers_pyannote(full_wav, words, token, num_speakers=num_speakers)
                    diarizer_used = "pyannote/speaker-diarization-3.1"
                finally:
                    if os.path.exists(full_wav):
                        os.unlink(full_wav)
            else:
                words = self._assign_speakers_speechbrain(audio, words, num_speakers=num_speakers)
                diarizer_used = "speechbrain/spkrec-ecapa-voxceleb"

        segments = build_segments(words) if words else [Segment(start=0.0, end=duration_sec, text="\n".join(raw_texts))]
        has_speakers = any(s.speaker for s in segments)
        return {
            "model": self.model_id,
            "language": language or "auto",
            "transcript_mode": transcript_mode,
            "diarizer": diarizer_used,
            "duration_seconds": duration_sec,
            "text": segments_to_txt(segments, include_speakers=has_speakers) if has_speakers else "\n".join(raw_texts),
            "srt": segments_to_srt(segments, include_speakers=has_speakers) if words else "",
            "vtt": segments_to_vtt(segments, include_speakers=has_speakers) if words else "",
            "segments": [
                {
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    **({"speaker": s.speaker} if s.speaker else {}),
                }
                for s in segments
            ],
            "words": [
                {
                    "word": w.text,
                    "start": w.start,
                    "end": w.end,
                    **({"speaker": w.speaker} if w.speaker else {}),
                }
                for w in words
            ],
        }
