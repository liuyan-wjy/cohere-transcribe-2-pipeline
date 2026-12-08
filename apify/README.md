# Apify Actor — Cohere Transcribe 2.0 + Speaker Diarization & SRT/VTT

Serverless batch transcription Actor for [Apify Store](https://apify.com/store). Accepts any list of public audio/video URLs, extracts 16 kHz mono audio via `ffmpeg`, runs **Cohere Transcribe 2.0** or **450M Nano**, optionally adds speaker labels (**SpeechBrain ECAPA-TDNN** Apache-2.0 or **pyannote 3.1**), and writes structured JSON to the default Dataset plus `.srt`/`.vtt` files to the Key-Value Store.

## Deploy to Apify

```bash
# 1. Copy shared pipeline into Actor build directory
cp ../server/pipeline.py ./pipeline.py

# 2. Authenticate and push
npm i -g apify-cli
apify login
apify push
```

## Monetization model
Publish on Apify Store using **Pay Per Event** (e.g., per transcribed audio minute or per file) so Apify handles compute billing, authentication, retries, and developer discovery with **$0 fixed GPU overhead**.

*(Looking for a browser transcription tool with local video audio extraction, interactive playback editor, and watermark-free DOCX/SRT export for files up to 10 hours? Check out [VoceText](https://vocetext.com).)*
