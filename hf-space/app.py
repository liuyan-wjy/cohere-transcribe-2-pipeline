"""
Hugging Face Space: Cohere Transcribe 2.0 Nano — Verbatim vs Clean + 10ms SRT & Forced Alignment.
Runs cleanly on free HF CPU Basic (no token, no GPU required) and automatically accelerates
when CUDA or ZeroGPU (`spaces`) is available.
"""
from __future__ import annotations

try:
    import spaces  # type: ignore[import-not-found]
    GPU_DECORATOR = spaces.GPU(duration=90)
except Exception:
    def GPU_DECORATOR(fn):  # type: ignore[misc]
        return fn

import difflib
import html
import os
import tempfile
import time

import gradio as gr
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL_ID = os.getenv("COHERE_MODEL_ID", "CohereLabs/cohere-transcribe-2.0-nano")
MAX_CLIP_SECONDS = 60

LANGUAGES = [
    ("Auto-detect (14 languages)", "auto"),
    ("English (en)", "en"),
    ("Portuguese (pt)", "pt"),
    ("Spanish (es)", "es"),
    ("Italian (it)", "it"),
    ("German (de)", "de"),
    ("French (fr)", "fr"),
    ("Chinese / Mandarin (zh)", "zh"),
    ("Japanese (ja)", "ja"),
    ("Korean (ko)", "ko"),
    ("Dutch (nl)", "nl"),
    ("Polish (pl)", "pl"),
    ("Greek (el)", "el"),
    ("Vietnamese (vi)", "vi"),
    ("Arabic (ar)", "ar"),
]

_PROCESSOR = None
_MODEL = None


def get_model():
    global _PROCESSOR, _MODEL
    if _MODEL is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = (
            torch.bfloat16
            if (device == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if device == "cuda" else torch.float32)
        )
        _PROCESSOR = AutoProcessor.from_pretrained(MODEL_ID)
        try:
            _MODEL = AutoModelForSpeechSeq2Seq.from_pretrained(
                MODEL_ID,
                dtype=dtype,
                device_map="auto" if device == "cuda" else None,
            )
        except TypeError:
            _MODEL = AutoModelForSpeechSeq2Seq.from_pretrained(
                MODEL_ID,
                torch_dtype=dtype,
                device_map="auto" if device == "cuda" else None,
            )
        if device != "cuda":
            _MODEL.to(device)
        _MODEL.eval()
    return _PROCESSOR, _MODEL


def load_trimmed_16k(audio_path: str) -> tuple[str, float]:
    import subprocess

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", audio_path,
            "-vn", "-ac", "1", "-ar", "16000",
            "-t", str(MAX_CLIP_SECONDS),
            "-f", "wav", wav_path,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    info = sf.info(wav_path)
    return wav_path, round(float(info.duration), 2)


def _fmt_ts(sec: float, sep: str) -> str:
    total_ms = int(round(max(0.0, float(sec)) * 1000))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _infer_align_lang(text: str) -> str | None:
    if not text or not text.strip():
        return None
    has_kana = has_hanzi = has_hangul = has_arabic = has_greek = False
    for ch in text:
        cp = ord(ch)
        if (0x3040 <= cp <= 0x30FF) or (0x31F0 <= cp <= 0x31FF) or (0xFF66 <= cp <= 0xFF9F):
            has_kana = True
        elif (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
            has_hanzi = True
        elif (0xAC00 <= cp <= 0xD7AF):
            has_hangul = True
        elif (0x0600 <= cp <= 0x06FF):
            has_arabic = True
        elif (0x0370 <= cp <= 0x03FF):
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


def _is_cjk_char(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0x3040 <= cp <= 0x30FF)


def _join_tokens(tokens: list[str]) -> str:
    out = ""
    for raw in tokens:
        tok = raw.strip()
        if not tok:
            continue
        if not out:
            out = tok
        elif tok[0] in ".,!?;:)]}%'\"，。！？；：、）》」』" or (_is_cjk_char(out[-1]) and _is_cjk_char(tok[0])):
            out += tok
        else:
            out += " " + tok
    return out


def words_to_subtitles(
    aligned_entry: dict | list[dict],
    fallback_text: str = "",
    duration_sec: float = 0.0,
    max_chars: int = 42,
    max_dur: float = 5.0,
) -> tuple[str, str, int]:
    entry = aligned_entry if isinstance(aligned_entry, dict) else {"chunks": aligned_entry, "unaligned_words": []}
    raw_chunks = entry.get("chunks") or []
    raw_unaligned = entry.get("unaligned_words") or []
    total_slots = len(raw_chunks) + len(raw_unaligned)
    ordered: list[tuple[str, float | None, float | None]] = [("", None, None)] * total_slots
    overflow: list[tuple[str, float | None, float | None]] = []
    for item in raw_unaligned:
        txt = str(item.get("text") or "").strip()
        if not txt:
            continue
        idx = item.get("index")
        if isinstance(idx, int) and 0 <= idx < total_slots and ordered[idx][0] == "":
            ordered[idx] = (txt, None, None)
        else:
            overflow.append((txt, None, None))
    it = iter(raw_chunks)
    for pos in range(total_slots):
        if ordered[pos][0] != "":
            continue
        w = next(it, None)
        if w is None:
            break
        txt = str(w.get("text") or "").strip()
        ts = w.get("timestamp")
        if isinstance(ts, (tuple, list)) and len(ts) >= 2 and ts[0] is not None and ts[1] is not None:
            ordered[pos] = (txt, max(0.0, float(ts[0])), max(float(ts[0]), float(ts[1])))
        else:
            ordered[pos] = (txt, None, None)
    ordered = [x for x in (ordered + overflow) if x[0]]
    aligned_idx = [i for i, (_, st, en) in enumerate(ordered) if st is not None and en is not None]

    timed: list[tuple[str, float, float]] = []
    hi = max(0.0, float(duration_sec))
    if not aligned_idx:
        clean_fb = fallback_text.strip()
        if not clean_fb:
            return "", "", 0
        cues = [(0.0, hi, clean_fb)]
    else:
        resolved: list[tuple[str, float, float] | None] = [
            (tok, st, en) if (st is not None and en is not None) else None
            for tok, st, en in ordered
        ]
        i = 0
        while i < len(resolved):
            if resolved[i] is not None:
                i += 1
                continue
            j = i
            while j < len(resolved) and resolved[j] is None:
                j += 1
            left_t = resolved[i - 1][2] if i > 0 and resolved[i - 1] is not None else 0.0
            right_t = resolved[j][1] if j < len(resolved) and resolved[j] is not None else max(left_t, hi)
            right_t = max(left_t, right_t)
            step = (right_t - left_t) / max(1, j - i)
            for offset, k in enumerate(range(i, j)):
                st = left_t + step * offset
                en = right_t if k == j - 1 else left_t + step * (offset + 1)
                resolved[k] = (ordered[k][0], st, max(st, en))
            i = j
        timed = [x for x in resolved if x is not None]
        cues: list[tuple[float, float, str]] = []
        cur: list[tuple[str, float, float]] = []
        for item in timed:
            if cur:
                cand = _join_tokens([x[0] for x in cur] + [item[0]])
                if (
                    len(cand) > max_chars
                    or (item[2] - cur[0][1]) > max_dur
                    or cur[-1][0].endswith((".", "?", "!", "。", "？", "！"))
                ):
                    cues.append((cur[0][1], cur[-1][2], _join_tokens([x[0] for x in cur])))
                    cur = [item]
                    continue
            cur.append(item)
        if cur:
            cues.append((cur[0][1], cur[-1][2], _join_tokens([x[0] for x in cur])))

    srt_lines = []
    vtt_lines = ["WEBVTT\n"]
    for idx, (st, en, txt) in enumerate(cues, 1):
        srt_lines.append(f"{idx}\n{_fmt_ts(st, ',')} --> {_fmt_ts(en, ',')}\n{txt}\n")
        vtt_lines.append(f"{_fmt_ts(st, '.')} --> {_fmt_ts(en, '.')}\n{txt}\n")
    return "\n".join(srt_lines), "\n".join(vtt_lines), len(timed)


def render_word_diff_html(verbatim_text: str, clean_text: str) -> str:
    a = verbatim_text.split()
    b = clean_text.split()
    matcher = difflib.SequenceMatcher(None, a, b)
    parts: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            parts.append(html.escape(" ".join(a[i1:i2])))
        elif tag == "delete":
            removed = html.escape(" ".join(a[i1:i2]))
            parts.append(
                f"<mark style='background:#fef3c7;color:#92400e;padding:1px 4px;border-radius:4px;' "
                f"title='Kept in Verbatim, removed in Clean'>{removed}</mark>"
            )
        elif tag == "insert":
            added = html.escape(" ".join(b[j1:j2]))
            parts.append(
                f"<mark style='background:#d1fae5;color:#065f46;padding:1px 4px;border-radius:4px;' "
                f"title='Inserted/normalized in Clean'>{added}</mark>"
            )
        elif tag == "replace":
            old = html.escape(" ".join(a[i1:i2]))
            new = html.escape(" ".join(b[j1:j2]))
            parts.append(
                f"<del style='background:#fee2e2;color:#991b1b;padding:1px 4px;border-radius:4px;'>{old}</del> "
                f"<ins style='background:#dbeafe;color:#1e40af;padding:1px 4px;border-radius:4px;text-decoration:none;'>{new}</ins>"
            )
    return (
        "<div style='line-height:1.8;font-size:15px;padding:14px;border:1px solid #e5e7eb;border-radius:10px;'>"
        "<div style='font-size:12px;color:#6b7280;margin-bottom:8px;'>"
        "<span style='background:#fef3c7;color:#92400e;padding:2px 6px;border-radius:4px;margin-right:8px;'>Yellow = fillers/repetitions kept in Verbatim</span>"
        "<span style='background:#dbeafe;color:#1e40af;padding:2px 6px;border-radius:4px;'>Blue = normalized in Clean</span>"
        "</div>"
        + " ".join(parts)
        + "</div>"
    )


@GPU_DECORATOR
def compare_modes(audio_path: str | None, language: str):
    if not audio_path:
        raise gr.Error("Upload or record an audio clip first (up to 60 seconds).")
    wav_path, dur = load_trimmed_16k(audio_path)
    try:
        processor, model = get_model()
        lang = None if language == "auto" else language
        t0 = time.perf_counter()

        in_verb = processor.apply_transcription_request(wav_path, language=lang, transcript_mode="verbatim")
        idx_v = in_verb.get("audio_chunk_index")
        in_verb_dev = in_verb.to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            out_v = model.generate(**in_verb_dev)
        verbatim_text = processor.decode(out_v, skip_special_tokens=True, audio_chunk_index=idx_v)[0].strip()

        in_clean = processor.apply_transcription_request(wav_path, language=lang, transcript_mode="clean")
        idx_c = in_clean.get("audio_chunk_index")
        in_clean_dev = in_clean.to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            out_c = model.generate(**in_clean_dev, return_alignment_logits=True)
        per_chunk = processor.decode(out_c.sequences, skip_special_tokens=True)
        clean_text = processor.decode(out_c.sequences, skip_special_tokens=True, audio_chunk_index=idx_c)[0].strip()

        align_lang = lang if lang is not None else _infer_align_lang(clean_text)
        aligned = processor.align_word_timestamps(
            per_chunk,
            out_c.alignment_logits,
            in_clean_dev["attention_mask"],
            language=align_lang,
            audio_chunk_index=idx_c,
        )
        entry = aligned[0] if isinstance(aligned, list) else aligned
        srt_text, vtt_text, word_count = words_to_subtitles(
            entry,
            fallback_text=clean_text,
            duration_sec=dur,
        )

        elapsed = round(time.perf_counter() - t0, 2)
        diff_html = render_word_diff_html(verbatim_text, clean_text)

        srt_file = tempfile.NamedTemporaryFile(suffix=".srt", delete=False, mode="w", encoding="utf-8")
        srt_file.write(srt_text)
        srt_file.close()

        vtt_file = tempfile.NamedTemporaryFile(suffix=".vtt", delete=False, mode="w", encoding="utf-8")
        vtt_file.write(vtt_text)
        vtt_file.close()

        meta = (
            f"Processed **{dur}s** audio in **{elapsed}s** on `{model.device}` using `{MODEL_ID}` "
            f"({word_count} timed words, align_lang=`{align_lang or 'auto'}`)."
        )
        return meta, verbatim_text, clean_text, diff_html, srt_text, srt_file.name, vtt_file.name
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)


@GPU_DECORATOR
def run_forced_alignment(audio_path: str | None, script_text: str, language: str):
    if not audio_path or not script_text.strip():
        raise gr.Error("Provide both an audio clip (up to 60s) and the reference transcript text.")
    wav_path, dur = load_trimmed_16k(audio_path)
    try:
        processor, model = get_model()
        lang = _infer_align_lang(script_text) if language == "auto" else language
        t0 = time.perf_counter()
        inputs = processor.apply_transcription_request(wav_path, language=lang)
        idx = inputs.get("audio_chunk_index")
        inputs_dev = inputs.to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            enc = model.model.encoder(
                inputs_dev["input_features"],
                attention_mask=inputs_dev["attention_mask"],
                output_hidden_states=True,
            )
            align_logits = model.get_alignment_logits(
                enc, inputs_dev["input_features"], inputs_dev["attention_mask"]
            )
        aligned = processor.align_word_timestamps(
            script_text.strip(),
            align_logits,
            inputs_dev["attention_mask"],
            language=lang,
            audio_chunk_index=idx,
        )
        entry = aligned[0] if isinstance(aligned, list) else aligned
        srt_text, _, word_count = words_to_subtitles(
            entry,
            fallback_text=script_text.strip(),
            duration_sec=dur,
        )
        srt_file = tempfile.NamedTemporaryFile(suffix=".srt", delete=False, mode="w", encoding="utf-8")
        srt_file.write(srt_text)
        srt_file.close()
        elapsed = round(time.perf_counter() - t0, 2)
        return (
            f"Aligned **{word_count} words** over **{dur}s** audio in **{elapsed}s** (encoder-only pass, no decoding).",
            srt_text,
            srt_file.name,
        )
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)


with gr.Blocks(title="Cohere Transcribe 2.0 Nano — Verbatim vs Clean & 10ms SRT") as demo:
    gr.Markdown(
        """
# 🎙️ Cohere Transcribe 2.0 Nano — Verbatim vs Clean & 10ms SRT Studio

Compare **Verbatim** (preserves spoken fillers like *uh/um* and repetitions) against **Clean** transcripts, generate **10ms encoder-aligned SRT/VTT subtitles**, or run **encoder-only Forced Alignment** on [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M, Apache 2.0).

> **Need multi-hour audio or video files (up to 10 hours)?** This free CPU Space trims clips to 60 seconds. For browser-side video audio extraction, interactive click-to-seek transcript editing, speaker labels, and watermark-free DOCX/SRT exports, try **[VoceText](https://vocetext.com)** — or inspect our **[public Cohere Transcribe 2.0 vs Whisper benchmark](https://vocetext.com/blog/cohere-transcribe-2-vs-whisper-benchmark)**.
"""
    )

    with gr.Tab("Verbatim vs Clean + SRT"):
        with gr.Row():
            audio_in = gr.Audio(type="filepath", label="Upload or Record Audio (trimmed to 60s)")
            lang_in = gr.Dropdown(choices=LANGUAGES, value="auto", label="Language")
        run_btn = gr.Button("Compare Verbatim vs Clean & Generate SRT", variant="primary")
        meta_out = gr.Markdown()
        diff_out = gr.HTML(label="Highlighted Diff")
        with gr.Row():
            verb_out = gr.Textbox(label="Verbatim Mode (keeps fillers & repetitions)", lines=6)
            clean_out = gr.Textbox(label="Clean Mode (dictation-ready)", lines=6)
        srt_out = gr.Code(label="10ms Word-Aligned SRT Preview", language="markdown")
        with gr.Row():
            srt_dl = gr.File(label="Download .SRT")
            vtt_dl = gr.File(label="Download .VTT")

        run_btn.click(
            compare_modes,
            inputs=[audio_in, lang_in],
            outputs=[meta_out, verb_out, clean_out, diff_out, srt_out, srt_dl, vtt_dl],
        )

    with gr.Tab("Forced Alignment (Script → SRT)"):
        with gr.Row():
            fa_audio = gr.Audio(type="filepath", label="Audio Clip (up to 60s)")
            fa_lang = gr.Dropdown(choices=LANGUAGES[1:], value="en", label="Script Language")
        fa_text = gr.Textbox(
            label="Existing Transcript / Script",
            placeholder="Paste the spoken text here to align every word at 10ms resolution without decoding...",
            lines=4,
        )
        fa_btn = gr.Button("Run Encoder Forced Alignment", variant="primary")
        fa_meta = gr.Markdown()
        fa_srt = gr.Code(label="Aligned SRT", language="markdown")
        fa_dl = gr.File(label="Download Aligned .SRT")

        fa_btn.click(
            run_forced_alignment,
            inputs=[fa_audio, fa_text, fa_lang],
            outputs=[fa_meta, fa_srt, fa_dl],
        )

    gr.Markdown(
        "---\n*Open-source Docker/vLLM server, Replicate Cog & Apify Actor templates: "
        "[github.com/liuyan-wjy/cohere-transcribe-2-pipeline](https://github.com/liuyan-wjy/cohere-transcribe-2-pipeline) · "
        "Maintained by [VoceText](https://vocetext.com)*"
    )

if __name__ == "__main__":
    demo.launch()
