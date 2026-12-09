"""
Shared inference pipeline for Cohere Transcribe 2.0 & Nano:
- Long-audio silence-aware chunking (handles multi-hour audio safely on 16-24GB GPUs)
- Verbatim & Clean transcript modes
- Native 10ms word-level timestamps & forced alignment with lossless unaligned-word recovery
- Auto-language script inference for alignment (preserving CJK token-level timing)
- SRT, VTT, and structured JSON formatting with CJK-aware spacing and fallback cues
- Optional speaker diarization:
    * `pyannote` (pyannote/speaker-diarization-3.1 when HF_TOKEN is provided)
    * `speechbrain` (ungated Apache-2.0 ECAPA-TDNN + cosine clustering fallback)
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Any, Literal

SUPPORTED_LANGUAGES = (
    "ar", "de", "el", "en", "es", "fr", "it",
    "ja", "ko", "nl", "pl", "pt", "vi", "zh",
)

DiarizationBackend = Literal["none", "auto", "pyannote", "speechbrain"]
AlignmentStatus = Literal["aligned", "partial", "fallback", "disabled", "empty"]

_NO_SPACE_LANGS = frozenset({"ja", "zh"})
_SENTENCE_END_CHARS = (".", "?", "!", "。", "？", "！")
_NO_SPACE_BEFORE = frozenset(".,!?;:)]}%'\"，。！？；：、）》」』】")
_NO_SPACE_AFTER = frozenset("([{（《「『【")
_FALLBACK_TOKEN_RE = re.compile(
    r"[\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f]"
    r"|[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*"
    r"|[^\s]"
)


@dataclass
class WordTiming:
    text: str
    start: float
    end: float
    speaker: str | None = None
    estimated: bool = False


@dataclass
class Segment:
    start: float
    end: float
    text: str
    speaker: str | None = None
    words: list[WordTiming] | None = None


def _is_cjk_or_kana_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        (0x4E00 <= cp <= 0x9FFF)
        or (0x3400 <= cp <= 0x4DBF)
        or (0x20000 <= cp <= 0x2CEAF)
        or (0xF900 <= cp <= 0xFAFF)
        or (0x3040 <= cp <= 0x30FF)
        or (0x31F0 <= cp <= 0x31FF)
        or (0xFF66 <= cp <= 0xFF9F)
    )


def _is_cjk_punct(ch: str) -> bool:
    return ch in "，。！？；：、（）《》「」『』【】—"


def infer_alignment_language(text: str) -> str | None:
    """Infer an appropriate alignment language when transcription ran in Auto mode (`language=None`).

    Cohere Transcribe 2.0 does not emit a language token in auto mode, while
    `CohereAsrV2Processor.align_word_timestamps` switches between token-level
    (`zh`/`ja`) and word-level timing based on `language`. Returning `"ja"` for
    kana-bearing text, `"zh"` for Hanzi (including ZH-EN code-switching),
    script-matched codes for `ko`/`ar`/`el`, and `None` for Latin-script text
    avoids hardcoding `"en"` and preserves native CJK alignment.
    """
    if not text or not text.strip():
        return None
    has_kana = False
    has_hanzi = False
    has_hangul = False
    has_arabic = False
    has_greek = False
    for ch in text:
        cp = ord(ch)
        if (0x3040 <= cp <= 0x30FF) or (0x31F0 <= cp <= 0x31FF) or (0xFF66 <= cp <= 0xFF9F):
            has_kana = True
        elif (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0x20000 <= cp <= 0x2CEAF) or (0xF900 <= cp <= 0xFAFF):
            has_hanzi = True
        elif (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F):
            has_hangul = True
        elif (0x0600 <= cp <= 0x06FF) or (0x0750 <= cp <= 0x077F):
            has_arabic = True
        elif (0x0370 <= cp <= 0x03FF) or (0x1F00 <= cp <= 0x1FFF):
            has_greek = True

    if has_kana:
        return "ja"
    if has_hanzi and not has_hangul:
        return "zh"
    if has_hangul:
        return "ko"
    if has_arabic:
        return "ar"
    if has_greek:
        return "el"
    return None


def _join_tokens(tokens: list[str]) -> str:
    """Join word/token strings cleanly for both space-delimited and CJK/code-switched text."""
    out = ""
    for raw in tokens:
        tok = raw.strip()
        if not tok:
            continue
        if not out:
            out = tok
            continue
        prev_ch = out[-1]
        next_ch = tok[0]
        if (
            next_ch in _NO_SPACE_BEFORE
            or prev_ch in _NO_SPACE_AFTER
            or (_is_cjk_or_kana_char(prev_ch) and (_is_cjk_or_kana_char(next_ch) or _is_cjk_punct(next_ch)))
            or (_is_cjk_punct(prev_ch) and _is_cjk_or_kana_char(next_ch))
        ):
            out += tok
        else:
            out += " " + tok
    return out


def _visual_len(text: str) -> float:
    """Approximate visual display width so CJK captions wrap at readable line lengths."""
    return sum(1.8 if (_is_cjk_or_kana_char(ch) or _is_cjk_punct(ch)) else 1.0 for ch in text)


def _tokenize_for_fallback(text: str, language: str | None) -> list[str]:
    """Tokenize decoded text for proportional timing when alignment returns no timestamps."""
    cleaned = text.strip()
    if not cleaned:
        return []
    use_cjk = language in _NO_SPACE_LANGS or any(_is_cjk_or_kana_char(ch) for ch in cleaned)
    if not use_cjk:
        return cleaned.split()
    tokens: list[str] = []
    for tok in _FALLBACK_TOKEN_RE.findall(cleaned):
        if tokens and tok in _NO_SPACE_BEFORE:
            tokens[-1] += tok
        else:
            tokens.append(tok)
    return tokens


def _interpolate_span(
    texts: list[str],
    left: float,
    right: float,
) -> list[tuple[float, float]]:
    """Distribute monotonic `[start, end]` intervals across `[left, right]` by character weight."""
    n = len(texts)
    if n == 0:
        return []
    lo = max(0.0, float(left))
    hi = max(lo, float(right))
    if hi <= lo:
        return [(round(lo, 3), round(lo, 3)) for _ in range(n)]
    weights = [max(1.0, float(len(t.strip()))) for t in texts]
    total_w = sum(weights)
    spans: list[tuple[float, float]] = []
    acc = 0.0
    for idx, w in enumerate(weights):
        st = lo + (hi - lo) * (acc / total_w)
        acc += w
        en = hi if idx == n - 1 else lo + (hi - lo) * (acc / total_w)
        spans.append((round(st, 3), round(max(st, en), 3)))
    return spans


def resolve_chunk_words(
    aligned_entry: dict[str, Any] | None,
    joined_text: str,
    offset_sec: float,
    chunk_end_sec: float,
    align_language: str | None = None,
) -> tuple[list[WordTiming], AlignmentStatus, int, str | None]:
    """Convert a processor alignment result into lossless, monotonic `WordTiming` entries.

    Handles all three real-world failure modes cleanly:
    1. Upstream `unaligned_words` (`{"text", "index"}`) omitted from `chunks`:
       reinserted at their exact original positions and linearly interpolated.
    2. Inline `(None, None)` timestamps inside `chunks`:
       kept in order and linearly interpolated from nearest aligned neighbors.
    3. Total alignment failure (0 timed words despite non-empty `joined_text`):
       falls back to proportional token timestamps spanning `[offset_sec, chunk_end_sec]`
       so SRT, VTT, and diarized text are never silently truncated or 0 bytes.
    """
    cleaned_text = (joined_text or "").strip()
    lo_bound = round(max(0.0, float(offset_sec)), 3)
    hi_bound = round(max(lo_bound, float(chunk_end_sec)), 3)

    entry = aligned_entry if isinstance(aligned_entry, dict) else {}
    raw_chunks = entry.get("chunks") or []
    raw_unaligned = entry.get("unaligned_words") or []
    alignment_error = entry.get("alignment_error")

    # 1. Reconstruct ordered token list combining `chunks` and `unaligned_words`.
    # Per CohereAsrV2Processor docs, `unaligned_words[k]["index"]` is its position
    # among `chunks` + `unaligned_words` combined.
    total_slots = len(raw_chunks) + len(raw_unaligned)
    ordered: list[tuple[str, float | None, float | None]] = [("", None, None)] * total_slots
    overflow_unaligned: list[tuple[str, float | None, float | None]] = []

    for item in raw_unaligned:
        txt = str(item.get("text") or "").strip()
        if not txt:
            continue
        idx = item.get("index")
        if isinstance(idx, int) and 0 <= idx < total_slots and ordered[idx][0] == "":
            ordered[idx] = (txt, None, None)
        else:
            overflow_unaligned.append((txt, None, None))

    chunk_iter = iter(raw_chunks)
    for pos in range(total_slots):
        if ordered[pos][0] != "":
            continue
        try:
            w = next(chunk_iter)
        except StopIteration:
            break
        txt = str(w.get("text") or "").strip()
        ts = w.get("timestamp")
        st_val: float | None = None
        en_val: float | None = None
        if isinstance(ts, (tuple, list)) and len(ts) >= 2 and ts[0] is not None and ts[1] is not None:
            st_f = max(lo_bound, min(hi_bound, round(float(ts[0]) + lo_bound, 3)))
            en_f = max(st_f, min(hi_bound, round(float(ts[1]) + lo_bound, 3)))
            st_val, en_val = st_f, en_f
        ordered[pos] = (txt, st_val, en_val)

    for w in chunk_iter:
        txt = str(w.get("text") or "").strip()
        if not txt:
            continue
        ts = w.get("timestamp")
        st_val = en_val = None
        if isinstance(ts, (tuple, list)) and len(ts) >= 2 and ts[0] is not None and ts[1] is not None:
            st_f = max(lo_bound, min(hi_bound, round(float(ts[0]) + lo_bound, 3)))
            en_f = max(st_f, min(hi_bound, round(float(ts[1]) + lo_bound, 3)))
            st_val, en_val = st_f, en_f
        ordered.append((txt, st_val, en_val))

    ordered.extend(overflow_unaligned)
    ordered = [item for item in ordered if item[0]]

    # 2. Check whether we have any aligned words at all.
    aligned_indices = [i for i, (_, st, en) in enumerate(ordered) if st is not None and en is not None]

    if not aligned_indices:
        if not cleaned_text and not ordered:
            return [], "empty", 0, alignment_error
        fallback_tokens = [t for t, _, _ in ordered] if ordered else _tokenize_for_fallback(cleaned_text, align_language)
        if not fallback_tokens:
            return [], "empty", 0, alignment_error
        spans = _interpolate_span(fallback_tokens, lo_bound, hi_bound)
        words = [
            WordTiming(text=tok, start=st, end=en, estimated=True)
            for tok, (st, en) in zip(fallback_tokens, spans)
        ]
        return words, "fallback", len(words), alignment_error

    # 3. Interpolate any unaligned gaps monotonically between nearest aligned anchors.
    n = len(ordered)
    resolved: list[WordTiming | None] = [None] * n
    for i in aligned_indices:
        tok, st, en = ordered[i]
        assert st is not None and en is not None
        resolved[i] = WordTiming(text=tok, start=st, end=en, estimated=False)

    unaligned_count = 0
    i = 0
    while i < n:
        if resolved[i] is not None:
            i += 1
            continue
        j = i
        while j < n and resolved[j] is None:
            j += 1
        # Gap is [i, j)
        left_t = resolved[i - 1].end if i > 0 and resolved[i - 1] is not None else lo_bound
        right_t = resolved[j].start if j < n and resolved[j] is not None else hi_bound
        if right_t < left_t:
            right_t = left_t
        gap_texts = [ordered[k][0] for k in range(i, j)]
        spans = _interpolate_span(gap_texts, left_t, right_t)
        for k, (st, en) in zip(range(i, j), spans):
            resolved[k] = WordTiming(text=ordered[k][0], start=st, end=en, estimated=True)
            unaligned_count += 1
        i = j

    final_words = [w for w in resolved if w is not None]
    status: AlignmentStatus = "aligned" if unaligned_count == 0 else "partial"
    return final_words, status, unaligned_count, alignment_error


def decode_to_16k_mono(input_path: str) -> Any:
    """Convert any audio/video file supported by ffmpeg into 16 kHz mono float32 PCM."""
    import soundfile as sf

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
    audio: Any,
    sr: int = 16000,
    target_sec: int = 180,
    search_win_sec: int = 15,
) -> list[tuple[float, Any]]:
    """Split long audio near quiet frames so VRAM stays bounded on 16-24 GB GPUs."""
    import numpy as np

    total = len(audio)
    if total <= (target_sec + search_win_sec) * sr:
        return [(0.0, audio)]
    chunks: list[tuple[float, Any]] = []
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
    total_ms = int(round(max(0.0, float(sec)) * 1000))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{decimal_sep}{ms:03d}"


def build_segments(
    words: list[WordTiming],
    max_chars: int = 42,
    max_dur: float = 5.0,
) -> list[Segment]:
    """Group timed words into subtitle-friendly segments respecting speaker turns and CJK spacing."""
    if not words:
        return []
    segments: list[Segment] = []
    cur: list[WordTiming] = []

    def flush() -> None:
        if not cur:
            return
        text = _join_tokens([w.text for w in cur])
        if not text:
            cur.clear()
            return
        segments.append(
            Segment(
                start=cur[0].start,
                end=max(cur[0].start, cur[-1].end),
                text=text,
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
            candidate_text = _join_tokens([x.text for x in cur] + [w.text])
            duration = w.end - cur[0].start
            prev_ends_sentence = cur[-1].text.strip().endswith(_SENTENCE_END_CHARS)
            pause = w.start - cur[-1].end
            if (
                speaker_changed
                or _visual_len(candidate_text) > max_chars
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
    idx = 0
    for seg in segments:
        if not seg.text.strip():
            continue
        idx += 1
        prefix = f"[{seg.speaker}] " if (include_speakers and seg.speaker) else ""
        lines.append(
            f"{idx}\n{_format_ts(seg.start, ',')} --> {_format_ts(seg.end, ',')}\n{prefix}{seg.text}\n"
        )
    return "\n".join(lines)


def segments_to_vtt(segments: list[Segment], include_speakers: bool = True) -> str:
    non_empty = [seg for seg in segments if seg.text.strip()]
    if not non_empty:
        return ""
    lines = ["WEBVTT\n"]
    for seg in non_empty:
        prefix = f"<v {seg.speaker}>" if (include_speakers and seg.speaker) else ""
        lines.append(
            f"{_format_ts(seg.start, '.')} --> {_format_ts(seg.end, '.')}\n{prefix}{seg.text}\n"
        )
    return "\n".join(lines)


def segments_to_txt(segments: list[Segment], include_speakers: bool = True) -> str:
    non_empty = [seg for seg in segments if seg.text.strip()]
    if not non_empty:
        return ""
    if not include_speakers or not any(s.speaker for s in non_empty):
        return _join_tokens([s.text for s in non_empty])
    merged: list[tuple[str, list[str]]] = []
    for seg in non_empty:
        spk = seg.speaker or "Speaker 1"
        if merged and merged[-1][0] == spk:
            merged[-1][1].append(seg.text)
        else:
            merged.append((spk, [seg.text]))
    return "\n".join(f"{spk}: {_join_tokens(parts)}" for spk, parts in merged)


def _aggregate_alignment_status(
    statuses: list[AlignmentStatus],
    has_text: bool,
    need_ts: bool,
) -> AlignmentStatus:
    if not has_text:
        return "empty"
    if not need_ts:
        return "disabled"
    non_empty = [s for s in statuses if s != "empty"]
    if not non_empty:
        return "fallback"
    if all(s == "aligned" for s in non_empty):
        return "aligned"
    if all(s == "fallback" for s in non_empty):
        return "fallback"
    return "partial"


class CohereTranscribePipeline:
    """Reusable long-audio Cohere Transcribe 2.0 + optional diarization engine."""

    def __init__(
        self,
        model_id: str = "CohereLabs/cohere-transcribe-2.0",
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        try:
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
                model_id,
                dtype=dtype,
                device_map="auto" if self.device == "cuda" else None,
            )
        except TypeError:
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
        import torch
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
        audio: Any,
        words: list[WordTiming],
        num_speakers: int | None = None,
    ) -> list[WordTiming]:
        import numpy as np
        import torch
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
                if gap > 0.45 or (gap > 0.22 and cur[-1].text.strip().endswith(_SENTENCE_END_CHARS)):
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
        import soundfile as sf
        import torch

        if language and language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language '{language}'. Supported: {', '.join(SUPPORTED_LANGUAGES)}")
        audio = decode_to_16k_mono(input_path)
        duration_sec = round(len(audio) / 16000.0, 2)
        need_ts = word_timestamps or diarize != "none"
        chunks = split_audio_at_silence(audio, sr=16000, target_sec=segment_sec)

        raw_texts: list[str] = []
        chunk_records: list[tuple[float, float, str]] = []
        words: list[WordTiming] = []
        chunk_statuses: list[AlignmentStatus] = []
        alignment_errors: list[str] = []
        alignment_languages_used: list[str] = []
        unaligned_word_count = 0

        for offset_sec, seg in chunks:
            chunk_end_sec = offset_sec + (len(seg) / 16000.0)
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
                    joined_list = self.processor.decode(
                        outputs.sequences,
                        skip_special_tokens=True,
                        audio_chunk_index=chunk_idx,
                    )
                    joined = (joined_list[0] if isinstance(joined_list, list) else str(joined_list)).strip()
                    if joined:
                        raw_texts.append(joined)
                    chunk_records.append((offset_sec, chunk_end_sec, joined))

                    align_lang = language if language is not None else infer_alignment_language(joined)
                    alignment_languages_used.append(align_lang or "auto")

                    entry: dict[str, Any] | None = None
                    try:
                        aligned = self.processor.align_word_timestamps(
                            per_chunk,
                            outputs.alignment_logits,
                            inputs_dev["attention_mask"],
                            language=align_lang,
                            audio_chunk_index=chunk_idx,
                        )
                        entry = aligned[0] if isinstance(aligned, list) else aligned
                    except Exception as exc:
                        entry = {
                            "chunks": [],
                            "unaligned_words": [],
                            "alignment_error": f"align_word_timestamps failed: {exc}",
                        }

                    chunk_words, chunk_status, chunk_unaligned, chunk_err = resolve_chunk_words(
                        entry,
                        joined_text=joined,
                        offset_sec=offset_sec,
                        chunk_end_sec=chunk_end_sec,
                        align_language=align_lang,
                    )
                    words.extend(chunk_words)
                    chunk_statuses.append(chunk_status)
                    unaligned_word_count += chunk_unaligned
                    if chunk_err:
                        alignment_errors.append(chunk_err)
                else:
                    outputs = self.model.generate(**inputs_dev)
                    joined_list = self.processor.decode(
                        outputs,
                        skip_special_tokens=True,
                        audio_chunk_index=chunk_idx,
                    )
                    joined = (joined_list[0] if isinstance(joined_list, list) else str(joined_list)).strip()
                    if joined:
                        raw_texts.append(joined)
                    chunk_records.append((offset_sec, chunk_end_sec, joined))

        has_text = bool(raw_texts) or bool(words)
        alignment_status = _aggregate_alignment_status(chunk_statuses, has_text=has_text, need_ts=need_ts)
        effective_align_lang = (
            language
            if language is not None
            else (
                next((lang for lang in alignment_languages_used if lang != "auto"), None)
                or infer_alignment_language("\n".join(raw_texts))
                or "auto"
            )
        )

        diarizer_used = "none"
        # Only run speaker diarization when word timestamps are genuinely aligned/partial
        # or fallback words exist with non-zero span.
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

        if words:
            segments = build_segments(words)
        else:
            segments = [
                Segment(start=round(st, 3), end=round(en, 3), text=txt)
                for st, en, txt in chunk_records
                if txt
            ]

        has_speakers = any(s.speaker for s in segments)
        full_text = (
            segments_to_txt(segments, include_speakers=True)
            if has_speakers
            else "\n".join(raw_texts)
        )
        return {
            "model": self.model_id,
            "language": language or "auto",
            "alignment_language": effective_align_lang,
            "alignment_status": alignment_status,
            "unaligned_word_count": unaligned_word_count,
            "alignment_errors": alignment_errors,
            "transcript_mode": transcript_mode,
            "diarizer": diarizer_used,
            "duration_seconds": duration_sec,
            "text": full_text,
            "srt": segments_to_srt(segments, include_speakers=has_speakers),
            "vtt": segments_to_vtt(segments, include_speakers=has_speakers),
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
                    **({"estimated": True} if w.estimated else {}),
                }
                for w in words
            ],
        }
