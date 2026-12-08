---
title: Cohere Transcribe 2.0 Nano — In-Browser Verbatim vs Clean
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
license: apache-2.0
short_description: In-browser Cohere Transcribe 2.0 Nano (Verbatim vs Clean)
models:
- CohereLabs/cohere-transcribe-2.0-nano
- Masterx/cohere-transcribe-2.0-nano-ONNX
---

# Cohere Transcribe 2.0 Nano — 100% In-Browser Studio (Zero Server)

Run **Cohere Transcribe 2.0 Nano (450M, INT8 ONNX)** completely inside your own browser using ONNX Runtime Web + Transformers.js v4. Audio never leaves your device.

- **14 languages** + automatic language detection
- **Single-encode, dual-decode Verbatim vs Clean diff** (runs the FastConformer encoder once, then decodes both `verbatim` and `clean` modes to highlight spoken fillers and repetitions)
- **Zero backend / \$0 GPU cost** — cached locally via the browser Cache API

Built by the [VoceText](https://vocetext.com) team. Need multi-hour audio or video files (up to 10 hours), interactive playback editing, speaker identification, and watermark-free SRT/VTT/DOCX exports? Visit [vocetext.com](https://vocetext.com) or read our [reproducible Cohere Transcribe 2.0 vs Whisper benchmark](https://vocetext.com/blog/cohere-transcribe-2-vs-whisper-benchmark).
