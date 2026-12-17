# Cohere Transcribe 2.0 & Nano — Production Long-Audio Pipeline

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Live Browser Demo](https://img.shields.io/badge/🤗_HF_Space-In--Browser_Nano_Demo-yellow)](https://huggingface.co/spaces/hexbuild/cohere-transcribe-2-nano-browser)
[![Benchmark](https://img.shields.io/badge/📊_Benchmark-Dec_2026_T4_Report-orange)](https://vocetext.com/blog/cohere-transcribe-2-vs-whisper-benchmark)

Production wrappers and deployment templates for **`CohereLabs/cohere-transcribe-2.0` (2B)** and **`CohereLabs/cohere-transcribe-2.0-nano` (450M)** (Apache 2.0, 14 languages).

Solves the four gaps teams hit immediately when self-hosting the raw Hugging Face weights:

1. **Multi-hour audio & video support without GPU OOM** — automatic `ffmpeg` 16 kHz mono extraction + silence-aware 180 s chunking.
2. **Native 10 ms SRT / VTT / JSON subtitles & `verbatim` vs. `clean` toggle** — uses Cohere's built-in encoder alignment head (no separate WhisperX aligner).
3. **Speaker diarization out of the box** — supports both **ungated Apache-2.0 `speechbrain/spkrec-ecapa-voxceleb`** (zero token setup) and **`pyannote/speaker-diarization-3.1`**.
4. **Zero-fixed-cost serverless deployment packages** — ready-to-push **Docker / vLLM**, **Replicate Cog**, **Apify Actor**, and a **100% browser-local Static Hugging Face Space**.

---

## Independent NVIDIA T4 (16 GB) Benchmark Summary

Full ear-audited write-ups, methodology, and public JSON:
- **[Cohere Transcribe 2.0 & Nano vs. Whisper T4 Benchmark (8 Dec 2026)](https://vocetext.com/blog/cohere-transcribe-2-vs-whisper-benchmark)** (`benchmark/summary-2026-12-08.json`)
- **[Follow-up: Google Gemini Transcribe 1 vs. Cohere 2.0, Deepgram Nova-3 & Whisper (11 Dec 2026)](https://vocetext.com/blog/gemini-transcribe-1-vs-cohere-whisper-benchmark)** (`0.18%` speaker word error on Lancaster 2-speaker interview; `$0.18–$0.21/hr` list-price estimates)

### 1. Speed & Peak VRAM on 24-minute NASA Audio (Same Tesla T4 · FP16)

| Model | Settings | Time (24m 04s) | Speed | Peak VRAM |
| --- | --- | ---: | ---: | ---: |
| **Cohere 2.0 Nano (450M)** | `clean` + 10 ms word timestamps | **25.9 s** | **55.7×** | **1.85 GB** |
| **Cohere 2.0 (2B)** | `clean` + 10 ms word timestamps | **66.7 s** | **21.7×** | **5.29 GB** |
| **Whisper `large-v3-turbo` (809M)** | `batch_size=16`, no timestamps | 149.2 s | 9.7× | 8.99 GB |

### 2. Accented 2-Speaker Oral History (Lancaster · 3m33s · 556 Audited Words)

| Pipeline | WER | Speaker Word Error | Turns | Time |
| --- | ---: | ---: | ---: | ---: |
| **Cohere 2.0 (`verbatim`)** | **12.77%** | — | — | 14.1 s (T4) |
| **Cohere 2.0 (`clean`) + SpeechBrain ECAPA-TDNN** *(Apache 2.0, n=2)* | **13.67%** | **2.77%** | 9 / 13 | 18.7 s (T4) |
| **Google Gemini Transcribe 1** *(Paid API, auto speaker count, Dec 11 follow-up)* | 14.21% | **0.18%** | **13 / 13** | API |
| **Whisper `large-v3-turbo`** *(same T4)* | 15.11% | — | — | 27.5 s (T4) |
| **Deepgram Nova-3** *(VoceText Pro Nov baseline, `$0.312/hr`)* | 18.35% | 5.45% | 7 / 13 | 11.7 s |

### 3. Multilingual Stress, Code-Switching & CJK

- **5-language stress suite (`en`, `pt`, `es`, `it`, `de` × clean / noisy / phone / fast, 644 words):** Cohere 2.0 **0.00% WER (0 errors)**; Nano **0.16% WER (1 error)**; **0 silence hallucinations**.
- **Mandarin–English code-switching (`CAiRE/ASCEND`, 15 mixed clips, MER):** Cohere 2.0 **22.91% (`lang=zh`) / 24.58% (`auto`)** vs. Whisper `large-v3-turbo` **32.96%**.
- **CJK `FLEURS` (CER):** `zh` **4.32%** vs. 5.65% | `ja` **2.19%** vs. 5.46% | `ko` **1.73%** (Nano **2.31%**) vs. 4.62%.

---

## Repository Layout

| Directory | What it does |
| --- | --- |
| [`server/`](server/) | OpenAI-compatible `POST /v1/audio/transcriptions` FastAPI + Docker server (`SRT`, `VTT`, `verbose_json`, `verbatim`/`clean`, SpeechBrain/pyannote diarization) + `docker-compose.yml` with vLLM profile |
| [`replicate/`](replicate/) | Ready-to-push **Replicate Cog** package (`cog.yaml` + `predict.py`) for pay-per-second serverless GPU API distribution |
| [`apify/`](apify/) | Ready-to-push **Apify Actor** (`.actor/` + `src/main.py`) for batch public audio/video URL transcription → Dataset + Key-Value Store SRT/VTT |
| [`hf-space-static/`](hf-space-static/) | **100% browser-local INT8 ONNX Static Space** (live at [`hexbuild/cohere-transcribe-2-nano-browser`](https://huggingface.co/spaces/hexbuild/cohere-transcribe-2-nano-browser)) — runs directly in visitor browsers with $0 server cost |
| [`hf-space/`](hf-space/) | Optional Gradio GPU/ZeroGPU Space app (with Forced Alignment tab + 10 ms SRT download) |
| [`benchmark/`](benchmark/) | Raw 8 Dec 2026 JSON benchmark scores (`summary-2026-12-08.json`) & reproduction guide |

---

## Quickstart: OpenAI-Compatible Docker Server

```bash
cd server
docker compose up --build
```

Transcribe any audio or video file directly to speaker-labeled SRT subtitles:

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -F file=@interview.mp4 \
  -F language=en \
  -F transcript_mode=verbatim \
  -F response_format=srt \
  -F diarize=speechbrain \
  -F num_speakers=2
```

For maximum batched H100/L4 throughput via vLLM:

```bash
docker compose --profile vllm up cohere-transcribe-vllm
```

---

## Quickstart: Serverless Distribution (Replicate & Apify)

- **Replicate:** `cd replicate && cog login && cog push r8.im/<username>/cohere-transcribe-2-diarize`
- **Apify:** `cd apify && apify login && apify push`

---

## Live Browser Demo & Managed Web App

- **Try 450M Nano locally in your browser (zero upload, $0 cost):** [huggingface.co/spaces/hexbuild/cohere-transcribe-2-nano-browser](https://huggingface.co/spaces/hexbuild/cohere-transcribe-2-nano-browser)
- **Need multi-hour audio/video files (up to 10 hours) without managing GPUs?** [VoceText](https://vocetext.com) extracts audio locally in the browser (no 25–200 MB file-size wall), runs cloud transcription, and exports watermark-free TXT, Word (DOCX), PDF, SRT, VTT, and JSON (**free 30 min/day with no sign-up**, 2×30 min/day with a free account, or a $5 one-time 7-Day Pass).
- **Read the full benchmarks & join the batch API beta waitlist:** [Cohere 2.0 T4 Report](https://vocetext.com/blog/cohere-transcribe-2-vs-whisper-benchmark) · [Gemini Transcribe 1 Report](https://vocetext.com/blog/gemini-transcribe-1-vs-cohere-whisper-benchmark)
