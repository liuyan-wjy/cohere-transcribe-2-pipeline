# Reproducible Cohere Transcribe 2.0 vs Whisper Benchmark Harness

This directory documents the exact Colab GPU notebook (`cohere_transcribe_2_benchmark.ipynb`) used for the public VoceText benchmark published at:

- **Full write-up & interactive tables:** https://vocetext.com/blog/cohere-transcribe-2-vs-whisper-benchmark
- **Ear-audited reference transcripts & public JSON scores:** `https://vocetext.com/benchmarks/2026-12-08/`

## Recordings evaluated
1. **Sample 1 (Accented 2-speaker oral history, 3m33s, CC BY 4.0):** Lancaster University Jukebox Project — Phil Baker interviewed by Rachael Pirie (`01:23.0–04:56.0`, 556 ear-audited reference words, 13 speaker turns).
2. **Sample 2 (Long-form accented MP4 video, 24m04s, Public Domain):** NASA SpaceX Crew-1 Interviews — Soichi Noguchi (3 ear-audited 2-minute windows, 768 normalized reference words).
3. **5-Language VoceText Stress Suite (20 clips + silence hallucination check):** `en`, `pt`, `es`, `it`, `de` across clean, noisy, narrowband phone, and fast-speech conditions.
4. **Mandarin–English Code-Switching (`CAiRE/ASCEND`, 15 mixed-language clips, CC BY-SA 4.0)** and **CJK (`google/fleurs` `zh`, `ja`, `ko`, 8 clips each)**.
5. **Apache-2.0 Speaker Diarization Replacement Test:** Cohere Transcribe 2.0 (10ms word timestamps) + SpeechBrain ECAPA-TDNN cosine agglomerative clustering on Sample 1, scored head-to-head against Deepgram Nova-3 and TurboScribe Whale.
