---
title: Cohere Transcribe 2.0 Nano — Verbatim vs Clean & 10ms SRT
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.29.0
python_version: "3.12"
app_file: app.py
pinned: false
license: apache-2.0
short_description: Side-by-side Verbatim vs Clean + 10ms word-level SRT & forced alignment
models:
- CohereLabs/cohere-transcribe-2.0-nano
---

# Cohere Transcribe 2.0 Nano — Verbatim vs Clean & 10ms SRT Studio

Interactive demo for [`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (450M parameters, Apache 2.0, 14 languages).

### What you can test here
1. **Verbatim vs Clean Diff** — Run both modes side by side to see exact spoken fillers (`uh`, `um`, repetitions) preserved vs removed.
2. **10ms Word Timestamps & Subtitles** — Generate word-timed **SRT** and **VTT** files directly from the encoder alignment head (no separate WhisperX aligner required).
3. **Forced Alignment** — Paste your own script + audio to generate word-level subtitles without re-decoding.

Built & maintained by the [VoceText](https://vocetext.com) team. Need multi-hour audio/video files (up to 10 hours), browser-side audio extraction, interactive audio playback editing, or watermark-free DOCX/SRT exports? Visit [vocetext.com](https://vocetext.com) or read our [public Cohere Transcribe 2.0 vs Whisper benchmark](https://vocetext.com/blog/cohere-transcribe-2-vs-whisper-benchmark).
