# Replicate Deployment (Cog) — Cohere Transcribe 2.0 + Speaker Diarization + SRT/VTT

Deploy **Cohere Transcribe 2.0 (2B & 450M Nano)** on Replicate with pay-per-second serverless GPU billing — no fixed monthly GPU rental.

## What this Cog wrapper adds
- Accepts audio **and video** files (automatic `ffmpeg` 16 kHz mono extraction)
- Silence-aware chunking for multi-hour recordings without GPU OOM
- Native `verbatim` (keeps fillers/disfluencies) vs `clean` toggle
- Built-in 10 ms word-level timestamps formatted directly into **SRT**, **VTT**, and structured **JSON**
- Optional speaker diarization via ungated Apache-2.0 **SpeechBrain ECAPA-TDNN** (zero token setup) or **pyannote 3.1**

## Push to Replicate

```bash
# 1. Copy shared pipeline into build context
cp ../server/pipeline.py ./pipeline.py

# 2. Authenticate and push (recommended hardware on Replicate: Nvidia L40S or A40/L4 24GB)
cog login
cog push r8.im/<your-username>/cohere-transcribe-2-diarize
```

*(Need a ready-to-use browser transcription editor for up to 10-hour files with interactive audio playback and watermark-free DOCX/SRT exports? See [VoceText](https://vocetext.com/blog/cohere-transcribe-2-vs-whisper-benchmark).)*
