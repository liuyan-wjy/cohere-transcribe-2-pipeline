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
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms == 1000:
        s += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def words_to_subtitles(words: list[dict], max_chars: int = 42, max_dur: float = 5.0) -> tuple[str, str]:
    cues: list[tuple[float, float, str]] = []
    cur: list[dict] = []
    for w in words:
        txt = (w.get("text") or "").strip()
        ts = w.get("timestamp")
        if not txt or not ts or ts[0] is None or ts[1] is None:
            continue
        if cur:
            joined = " ".join(x["text"].strip() for x in cur + [w])
            if (
                len(joined) > max_chars
                or (ts[1] - cur[0]["timestamp"][0]) > max_dur
                or cur[-1]["text"].strip().endswith((".", "?", "!"))
            ):
                cues.append((cur[0]["timestamp"][0], cur[-1]["timestamp"][1], " ".join(x["text"].strip() for x in cur)))
                cur = [w]
                continue
        cur.append(w)
    if cur:
        cues.append((cur[0]["timestamp"][0], cur[-1]["timestamp"][1], " ".join(x["text"].strip() for x in cur)))

    srt_lines = []
    vtt_lines = ["WEBVTT\n"]
    for idx, (st, en, txt) in enumerate(cues, 1):
        srt_lines.append(f"{idx}\n{_fmt_ts(st, ',')} --> {_fmt_ts(en, ',')}\n{txt}\n")
        vtt_lines.append(f"{_fmt_ts(st, '.')} --> {_fmt_ts(en, '.')}\n{txt}\n")
    return "\n".join(srt_lines), "\n".join(vtt_lines)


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

        aligned = processor.align_word_timestamps(
            per_chunk,
            out_c.alignment_logits,
            in_clean_dev["attention_mask"],
            language=lang or "en",
            audio_chunk_index=idx_c,
        )
        entry = aligned[0] if isinstance(aligned, list) else aligned
        words = entry.get("chunks", [])
        srt_text, vtt_text = words_to_subtitles(words)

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
            f"({len(words)} timed words)."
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
        lang = "en" if language == "auto" else language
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
        words = entry.get("chunks", [])
        srt_text, _ = words_to_subtitles(words)
        srt_file = tempfile.NamedTemporaryFile(suffix=".srt", delete=False, mode="w", encoding="utf-8")
        srt_file.write(srt_text)
        srt_file.close()
        elapsed = round(time.perf_counter() - t0, 2)
        return (
            f"Aligned **{len(words)} words** over **{dur}s** audio in **{elapsed}s** (encoder-only pass, no decoding).",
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
