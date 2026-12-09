"""Apify Actor: Batch Audio/Video URL Transcription via Cohere Transcribe 2.0 & Nano."""
from __future__ import annotations

import asyncio
import math
import os
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request

from apify import Actor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pipeline import CohereTranscribePipeline

USER_AGENT = "VoceText-Cohere-Transcribe-Actor/1.1"
DOWNLOAD_TIMEOUT_SECONDS = 120


def download_media(url: str, dest_path: str) -> None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Unsupported media URL scheme (only http/https allowed): {url}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT_SECONDS) as resp, open(dest_path, "wb") as out:
        shutil.copyfileobj(resp, out)


async def main() -> None:
    async with Actor:
        actor_input = await Actor.get_input() or {}
        media_urls: list[str] = actor_input.get("mediaUrls") or []
        if not media_urls:
            raise ValueError("Provide at least one public URL in 'mediaUrls'.")

        model_id = actor_input.get("modelVariant", "CohereLabs/cohere-transcribe-2.0-nano")
        language = actor_input.get("language", "auto")
        transcript_mode = actor_input.get("transcriptMode", "clean")
        diarize = actor_input.get("diarize", "none")
        num_speakers = int(actor_input.get("numSpeakers") or 0)
        hf_token = (actor_input.get("hfToken") or "").strip() or None

        Actor.log.info(f"Loading model {model_id}...")
        pipe = CohereTranscribePipeline(model_id=model_id)

        for idx, url in enumerate(media_urls, 1):
            Actor.log.info(f"[{idx}/{len(media_urls)}] Downloading {url}")
            ext = os.path.splitext(url.split("?")[0])[1] or ".mp3"
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
                local_path = tmp.name
            try:
                download_media(url, local_path)
                result = pipe.transcribe_file(
                    local_path,
                    language=None if language == "auto" else language,
                    transcript_mode=transcript_mode,
                    word_timestamps=True,
                    diarize=diarize,
                    num_speakers=num_speakers if num_speakers > 0 else None,
                    hf_token=hf_token,
                )
                srt_key = f"transcript_{idx}.srt"
                vtt_key = f"transcript_{idx}.vtt"
                await Actor.set_value(srt_key, result["srt"], content_type="application/x-subrip")
                await Actor.set_value(vtt_key, result["vtt"], content_type="text/vtt")
                await Actor.push_data(
                    {
                        "sourceUrl": url,
                        "model": result["model"],
                        "language": result["language"],
                        "alignmentLanguage": result["alignment_language"],
                        "alignmentStatus": result["alignment_status"],
                        "unalignedWordCount": result["unaligned_word_count"],
                        "alignmentErrors": result["alignment_errors"],
                        "transcriptMode": result["transcript_mode"],
                        "diarizer": result["diarizer"],
                        "durationSeconds": result["duration_seconds"],
                        "text": result["text"],
                        "srtKey": srt_key,
                        "vttKey": vtt_key,
                        "segmentCount": len(result["segments"]),
                        "wordCount": len(result["words"]),
                    }
                )
                # Pay-Per-Event hook: bills per transcribed audio minute when PPE is enabled in Apify Store.
                try:
                    billed_minutes = max(1, math.ceil(float(result["duration_seconds"] or 0) / 60.0))
                    await Actor.charge(event_name="audio-minute-transcribed", count=billed_minutes)
                except Exception as charge_err:
                    Actor.log.debug(f"PPE charge skipped: {charge_err}")
            finally:
                if os.path.exists(local_path):
                    os.unlink(local_path)


if __name__ == "__main__":
    asyncio.run(main())
