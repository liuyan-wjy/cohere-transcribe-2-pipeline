"""Comprehensive regression & integration tests for Cohere Transcribe 2.0 pipeline.

Runs with Python stdlib `unittest` (zero heavy ML dependencies required) by stubbing
`torch`, `soundfile`, and `numpy` only inside the end-to-end `transcribe_file` tests.
"""
from __future__ import annotations

import contextlib
import pathlib
import sys
import types
import unittest
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "server"))

import pipeline  # noqa: E402


class _FakeTensorDict(dict):
    def to(self, device, dtype=None):  # noqa: ARG002
        return self


class _FakeOutputs:
    def __init__(self, sequences, alignment_logits="logits"):
        self.sequences = sequences
        self.alignment_logits = alignment_logits


class _FakeModel:
    device = "cpu"
    dtype = "float32"

    def __init__(self, seq_per_call: list[list[str]]):
        self._seq_per_call = list(seq_per_call)
        self._idx = 0

    def generate(self, **kwargs):
        seq = self._seq_per_call[min(self._idx, len(self._seq_per_call) - 1)]
        self._idx += 1
        if kwargs.get("return_alignment_logits"):
            return _FakeOutputs(seq)
        return seq


class _FakeProcessor:
    def __init__(self, align_responses: list[dict | Exception]):
        self._align_responses = list(align_responses)
        self._align_idx = 0
        self.captured_apply_languages: list[str | None] = []
        self.captured_align_languages: list[str | None] = []

    def apply_transcription_request(self, seg_path, language=None, transcript_mode="clean"):  # noqa: ARG002
        self.captured_apply_languages.append(language)
        return _FakeTensorDict({"attention_mask": [1, 1, 1], "audio_chunk_index": [(0, None)]})

    def decode(self, sequences, skip_special_tokens=True, audio_chunk_index=None):  # noqa: ARG002
        if isinstance(sequences, list):
            return sequences
        return [str(sequences)]

    def align_word_timestamps(
        self,
        per_chunk,  # noqa: ARG002
        alignment_logits,  # noqa: ARG002
        attention_mask,  # noqa: ARG002
        language=None,
        audio_chunk_index=None,  # noqa: ARG002
    ):
        self.captured_align_languages.append(language)
        resp = self._align_responses[min(self._align_idx, len(self._align_responses) - 1)]
        self._align_idx += 1
        if isinstance(resp, Exception):
            raise resp
        return [resp]


def _make_stub_modules():
    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = contextlib.nullcontext  # type: ignore[attr-defined]

    fake_sf = types.ModuleType("soundfile")
    fake_sf.write = lambda path, data, sr: pathlib.Path(path).write_bytes(b"RIFF")  # type: ignore[attr-defined]
    return {"torch": fake_torch, "soundfile": fake_sf}


def _build_fake_pipeline(seq_per_call: list[list[str]], align_responses: list[dict | Exception]):
    inst = object.__new__(pipeline.CohereTranscribePipeline)
    inst.model_id = "CohereLabs/cohere-transcribe-2.0-nano"
    inst.device = "cpu"
    inst.processor = _FakeProcessor(align_responses)
    inst.model = _FakeModel(seq_per_call)
    inst._pyannote_pipe = None
    inst._ecapa_model = None
    return inst


class TestHelpers(unittest.TestCase):
    def test_format_ts_rollover_and_clamping(self) -> None:
        self.assertEqual(pipeline._format_ts(0.0, ","), "00:00:00,000")
        self.assertEqual(pipeline._format_ts(-2.5, ","), "00:00:00,000")
        self.assertEqual(pipeline._format_ts(59.9999, ","), "00:01:00,000")
        self.assertEqual(pipeline._format_ts(3599.9999, "."), "01:00:00.000")
        self.assertEqual(pipeline._format_ts(65.125, ","), "00:01:05,125")

    def test_infer_alignment_language(self) -> None:
        self.assertEqual(pipeline.infer_alignment_language("哦这么technical的问题"), "zh")
        self.assertEqual(pipeline.infer_alignment_language("no我专业是那个ISM Information Systems Management"), "zh")
        self.assertEqual(pipeline.infer_alignment_language("東京の天気は晴れです。"), "ja")
        self.assertEqual(pipeline.infer_alignment_language("カタカナテスト"), "ja")
        self.assertEqual(pipeline.infer_alignment_language("안녕하세요 반갑습니다"), "ko")
        self.assertEqual(pipeline.infer_alignment_language("مرحبا بالعالم"), "ar")
        self.assertEqual(pipeline.infer_alignment_language("Καλημέρα κόσμε"), "el")
        self.assertIsNone(pipeline.infer_alignment_language("Hello world from NASA"))
        self.assertIsNone(pipeline.infer_alignment_language("   "))

    def test_cjk_and_mixed_token_joining(self) -> None:
        self.assertEqual(pipeline._join_tokens(["alpha", "beta", "gamma"]), "alpha beta gamma")
        self.assertEqual(
            pipeline._join_tokens(["今", "天", "天", "气", "真", "好", "。"]),
            "今天天气真好。",
        )
        self.assertEqual(
            pipeline._join_tokens(["東京", "の", "天気", "は", "晴れ", "です", "。"]),
            "東京の天気は晴れです。",
        )
        self.assertEqual(
            pipeline._join_tokens(["哦", "这", "么", "technical", "的", "问", "题"]),
            "哦这么 technical 的问题",
        )

    def test_resolve_chunk_words_inline_none_never_drops_word(self) -> None:
        entry = {
            "chunks": [
                {"text": "alpha", "timestamp": (0.1, 0.3)},
                {"text": "beta", "timestamp": (None, None)},
                {"text": "gamma", "timestamp": (0.6, 0.8)},
            ],
            "unaligned_words": [],
        }
        words, status, unaligned_cnt, err = pipeline.resolve_chunk_words(
            entry, "alpha beta gamma", offset_sec=0.0, chunk_end_sec=1.0
        )
        self.assertEqual([w.text for w in words], ["alpha", "beta", "gamma"])
        self.assertEqual(status, "partial")
        self.assertEqual(unaligned_cnt, 1)
        self.assertIsNone(err)
        self.assertEqual((words[1].start, words[1].end, words[1].estimated), (0.3, 0.6, True))
        self.assertFalse(words[0].estimated)
        self.assertFalse(words[2].estimated)

    def test_resolve_chunk_words_upstream_unaligned_words_reinsertion(self) -> None:
        entry = {
            "chunks": [
                {"text": "alpha", "timestamp": (0.2, 0.4)},
                {"text": "gamma", "timestamp": (0.8, 1.0)},
            ],
            "unaligned_words": [
                {"text": "beta", "index": 1},
            ],
            "alignment_error": "1 word unaligned",
        }
        words, status, unaligned_cnt, err = pipeline.resolve_chunk_words(
            entry, "alpha beta gamma", offset_sec=10.0, chunk_end_sec=12.0
        )
        self.assertEqual([w.text for w in words], ["alpha", "beta", "gamma"])
        self.assertEqual(status, "partial")
        self.assertEqual(unaligned_cnt, 1)
        self.assertEqual(err, "1 word unaligned")
        self.assertEqual((words[0].start, words[0].end), (10.2, 10.4))
        self.assertEqual((words[1].start, words[1].end), (10.4, 10.8))
        self.assertEqual((words[2].start, words[2].end), (10.8, 11.0))

    def test_resolve_chunk_words_leading_trailing_and_multi_gap(self) -> None:
        entry = {
            "chunks": [
                {"text": "mid", "timestamp": (1.0, 1.5)},
            ],
            "unaligned_words": [
                {"text": "start", "index": 0},
                {"text": "end1", "index": 2},
                {"text": "end2", "index": 3},
            ],
        }
        words, status, unaligned_cnt, _ = pipeline.resolve_chunk_words(
            entry, "start mid end1 end2", offset_sec=0.0, chunk_end_sec=3.0
        )
        self.assertEqual([w.text for w in words], ["start", "mid", "end1", "end2"])
        self.assertEqual(status, "partial")
        self.assertEqual(unaligned_cnt, 3)
        self.assertEqual((words[0].start, words[0].end), (0.0, 1.0))
        self.assertEqual((words[1].start, words[1].end), (1.0, 1.5))
        self.assertEqual((words[2].start, words[2].end), (1.5, 2.25))
        self.assertEqual((words[3].start, words[3].end), (2.25, 3.0))

    def test_resolve_chunk_words_total_failure_produces_fallback_tokens(self) -> None:
        entry = {"chunks": [], "unaligned_words": [], "alignment_error": "CTC failed"}
        words, status, unaligned_cnt, err = pipeline.resolve_chunk_words(
            entry, "alpha beta gamma", offset_sec=0.0, chunk_end_sec=3.0
        )
        self.assertEqual([w.text for w in words], ["alpha", "beta", "gamma"])
        self.assertEqual(status, "fallback")
        self.assertEqual(unaligned_cnt, 3)
        self.assertEqual(err, "CTC failed")
        self.assertEqual(words[0].start, 0.0)
        self.assertEqual(words[-1].end, 3.0)
        self.assertTrue(all(w.estimated for w in words))

    def test_resolve_chunk_words_silence_is_empty(self) -> None:
        words, status, unaligned_cnt, _ = pipeline.resolve_chunk_words(
            {"chunks": [], "unaligned_words": []}, "", offset_sec=0.0, chunk_end_sec=2.0
        )
        self.assertEqual(words, [])
        self.assertEqual(status, "empty")
        self.assertEqual(unaligned_cnt, 0)


class TestTranscribeFileEndToEnd(unittest.TestCase):
    def _run_with_stubs(self, pipe, chunks_override, **kwargs):
        stubs = _make_stub_modules()
        total_len = sum(len(seg) for _, seg in chunks_override)
        full_audio = [0.0] * total_len
        with (
            mock.patch.dict(sys.modules, stubs),
            mock.patch.object(pipeline, "decode_to_16k_mono", return_value=full_audio),
            mock.patch.object(pipeline, "split_audio_at_silence", return_value=chunks_override),
        ):
            return pipe.transcribe_file("dummy.wav", **kwargs)

    def test_single_unaligned_word_preserved_in_srt_vtt_and_diarized_text(self) -> None:
        pipe = _build_fake_pipeline(
            seq_per_call=[["alpha beta gamma"]],
            align_responses=[
                {
                    "chunks": [
                        {"text": "alpha", "timestamp": (0.1, 0.3)},
                        {"text": "beta", "timestamp": (None, None)},
                        {"text": "gamma", "timestamp": (0.6, 0.8)},
                    ],
                    "unaligned_words": [],
                }
            ],
        )

        def fake_diarize(audio, words, num_speakers=None):  # noqa: ARG001
            for w in words:
                w.speaker = "Speaker 1"
            return words

        pipe._assign_speakers_speechbrain = fake_diarize  # type: ignore[method-assign]
        res = self._run_with_stubs(
            pipe,
            [(0.0, [0.0] * 16000)],
            language="en",
            diarize="speechbrain",
        )
        self.assertEqual(res["alignment_status"], "partial")
        self.assertEqual(res["unaligned_word_count"], 1)
        self.assertIn("alpha beta gamma", res["srt"])
        self.assertIn("alpha beta gamma", res["vtt"])
        self.assertEqual(res["text"], "Speaker 1: alpha beta gamma")

    def test_total_alignment_failure_never_returns_empty_srt_or_vtt(self) -> None:
        pipe = _build_fake_pipeline(
            seq_per_call=[["alpha beta gamma"]],
            align_responses=[{"chunks": [], "unaligned_words": [], "alignment_error": "no frames"}],
        )
        res = self._run_with_stubs(pipe, [(0.0, [0.0] * 32000)], language="en")
        self.assertEqual(res["alignment_status"], "fallback")
        self.assertTrue(res["srt"].strip())
        self.assertTrue(res["vtt"].startswith("WEBVTT"))
        self.assertIn("alpha beta gamma", res["srt"])
        self.assertIn("alpha beta gamma", res["vtt"])
        self.assertEqual(res["text"], "alpha beta gamma")
        self.assertEqual(res["alignment_errors"], ["no frames"])

    def test_align_exception_falls_back_cleanly(self) -> None:
        pipe = _build_fake_pipeline(
            seq_per_call=[["alpha beta gamma"]],
            align_responses=[RuntimeError("forced_align input length mismatch")],
        )
        res = self._run_with_stubs(pipe, [(0.0, [0.0] * 32000)], language="en")
        self.assertEqual(res["alignment_status"], "fallback")
        self.assertIn("alpha beta gamma", res["srt"])
        self.assertIn("alpha beta gamma", res["vtt"])
        self.assertEqual(len(res["alignment_errors"]), 1)
        self.assertIn("forced_align input length mismatch", res["alignment_errors"][0])

    def test_silence_returns_empty_subtitles(self) -> None:
        pipe = _build_fake_pipeline(
            seq_per_call=[[""]],
            align_responses=[{"chunks": [], "unaligned_words": []}],
        )
        res = self._run_with_stubs(pipe, [(0.0, [0.0] * 16000)], language=None)
        self.assertEqual(res["alignment_status"], "empty")
        self.assertEqual(res["text"], "")
        self.assertEqual(res["srt"], "")
        self.assertEqual(res["vtt"], "")

    def test_auto_mode_passes_inferred_zh_and_ja_not_hardcoded_en(self) -> None:
        # ZH-EN code-switching under Auto mode
        pipe_zh = _build_fake_pipeline(
            seq_per_call=[["哦这么technical"]],
            align_responses=[
                {
                    "chunks": [
                        {"text": "哦", "timestamp": (0.1, 0.2)},
                        {"text": "这么", "timestamp": (0.2, 0.4)},
                        {"text": "technical", "timestamp": (0.4, 0.9)},
                    ],
                    "unaligned_words": [],
                }
            ],
        )
        res_zh = self._run_with_stubs(pipe_zh, [(0.0, [0.0] * 16000)], language=None)
        self.assertEqual(pipe_zh.processor.captured_apply_languages, [None])
        self.assertEqual(pipe_zh.processor.captured_align_languages, ["zh"])
        self.assertEqual(res_zh["alignment_language"], "zh")
        self.assertIn("哦这么 technical", res_zh["srt"])

        # Japanese under Auto mode
        pipe_ja = _build_fake_pipeline(
            seq_per_call=[["東京の天気は晴れです。"]],
            align_responses=[
                {
                    "chunks": [
                        {"text": "東京", "timestamp": (0.1, 0.3)},
                        {"text": "の", "timestamp": (0.3, 0.4)},
                        {"text": "天気", "timestamp": (0.4, 0.7)},
                        {"text": "は", "timestamp": (0.7, 0.8)},
                        {"text": "晴れ", "timestamp": (0.8, 1.1)},
                        {"text": "です", "timestamp": (1.1, 1.3)},
                        {"text": "。", "timestamp": (1.3, 1.4)},
                    ],
                    "unaligned_words": [],
                }
            ],
        )
        res_ja = self._run_with_stubs(pipe_ja, [(0.0, [0.0] * 32000)], language=None)
        self.assertEqual(pipe_ja.processor.captured_align_languages, ["ja"])
        self.assertEqual(res_ja["alignment_language"], "ja")
        self.assertIn("東京の天気は晴れです。", res_ja["srt"])

        # English under Auto mode passes None (not hardcoded "en")
        pipe_en = _build_fake_pipeline(
            seq_per_call=[["Hello world"]],
            align_responses=[
                {
                    "chunks": [
                        {"text": "Hello", "timestamp": (0.1, 0.4)},
                        {"text": "world", "timestamp": (0.4, 0.8)},
                    ],
                    "unaligned_words": [],
                }
            ],
        )
        res_en = self._run_with_stubs(pipe_en, [(0.0, [0.0] * 16000)], language=None)
        self.assertEqual(pipe_en.processor.captured_align_languages, [None])
        self.assertEqual(res_en["alignment_language"], "auto")

    def test_multi_chunk_partial_failure_keeps_both_chunks(self) -> None:
        pipe = _build_fake_pipeline(
            seq_per_call=[["first chunk ok"], ["second chunk unaligned"]],
            align_responses=[
                {
                    "chunks": [
                        {"text": "first", "timestamp": (0.1, 0.4)},
                        {"text": "chunk", "timestamp": (0.4, 0.7)},
                        {"text": "ok", "timestamp": (0.7, 1.0)},
                    ],
                    "unaligned_words": [],
                },
                {
                    "chunks": [],
                    "unaligned_words": [],
                    "alignment_error": "chunk 2 failed",
                },
            ],
        )
        res = self._run_with_stubs(
            pipe,
            [(0.0, [0.0] * 32000), (2.0, [0.0] * 32000)],
            language="en",
        )
        self.assertEqual(res["alignment_status"], "partial")
        self.assertIn("first chunk ok", res["srt"])
        self.assertIn("second chunk unaligned", res["srt"])
        self.assertGreaterEqual(res["words"][-1]["start"], 2.0)
        self.assertEqual(res["words"][-1]["end"], 4.0)


class TestRepoParity(unittest.TestCase):
    def test_server_apify_replicate_pipelines_stay_identical(self) -> None:
        server_src = (REPO_ROOT / "server" / "pipeline.py").read_text(encoding="utf-8")
        apify_src = (REPO_ROOT / "apify" / "pipeline.py").read_text(encoding="utf-8")
        replicate_src = (REPO_ROOT / "replicate" / "pipeline.py").read_text(encoding="utf-8")
        self.assertEqual(server_src, apify_src)
        self.assertEqual(server_src, replicate_src)


class TestApiAndActorSafety(unittest.TestCase):
    def test_server_app_srt_vtt_headers_and_fallback_body(self) -> None:
        import asyncio
        import importlib.util

        # Minimal FastAPI shim so server/app.py handler runs without pip installs
        fake_fastapi = types.ModuleType("fastapi")
        fake_responses = types.ModuleType("fastapi.responses")

        class _FakeFastAPI:
            def __init__(self, **kwargs):
                pass

            def get(self, path):
                return lambda fn: fn

            def post(self, path):
                return lambda fn: fn

        class _FakeResponse:
            def __init__(self, content, media_type=None, headers=None):
                self.body = content
                self.media_type = media_type
                self.headers = headers or {}

        class _FakeHTTPException(Exception):
            def __init__(self, status_code, detail):
                self.status_code = status_code
                self.detail = detail

        fake_fastapi.FastAPI = _FakeFastAPI  # type: ignore[attr-defined]
        fake_fastapi.File = lambda default=None: default  # type: ignore[attr-defined]
        fake_fastapi.Form = lambda default=None: default  # type: ignore[attr-defined]
        fake_fastapi.HTTPException = _FakeHTTPException  # type: ignore[attr-defined]
        fake_fastapi.UploadFile = object  # type: ignore[attr-defined]
        fake_responses.JSONResponse = _FakeResponse  # type: ignore[attr-defined]
        fake_responses.PlainTextResponse = _FakeResponse  # type: ignore[attr-defined]

        class _FakeUpload:
            filename = "../../evil.mp3"

            async def read(self):
                return b"fake-audio-bytes"

        fake_pipe = _build_fake_pipeline(
            seq_per_call=[["alpha beta gamma"]],
            align_responses=[{"chunks": [], "unaligned_words": [], "alignment_error": "all failed"}],
        )
        stubs = {
            **_make_stub_modules(),
            "fastapi": fake_fastapi,
            "fastapi.responses": fake_responses,
        }
        spec = importlib.util.spec_from_file_location("server_app_under_test", REPO_ROOT / "server" / "app.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        with (
            mock.patch.dict(sys.modules, stubs),
            mock.patch.object(pipeline, "decode_to_16k_mono", return_value=[0.0] * 32000),
            mock.patch.object(pipeline, "split_audio_at_silence", return_value=[(0.0, [0.0] * 32000)]),
        ):
            spec.loader.exec_module(mod)
            mod._pipeline = fake_pipe  # type: ignore[attr-defined]
            srt_resp = asyncio.run(
                mod.create_transcription(
                    file=_FakeUpload(),
                    language="auto",
                    transcript_mode="clean",
                    response_format="srt",
                    diarize="none",
                    num_speakers=None,
                )
            )
            self.assertEqual(srt_resp.media_type, "application/x-subrip")
            self.assertEqual(srt_resp.headers["X-Alignment-Status"], "fallback")
            self.assertIn("alpha beta gamma", srt_resp.body)
            self.assertGreater(len(srt_resp.body), 0)

    def test_apify_download_media_rejects_non_http_schemes(self) -> None:
        import importlib.util

        fake_apify = types.ModuleType("apify")
        fake_apify.Actor = object  # type: ignore[attr-defined]
        spec = importlib.util.spec_from_file_location(
            "apify_main_under_test", REPO_ROOT / "apify" / "src" / "main.py"
        )
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"apify": fake_apify}):
            spec.loader.exec_module(mod)
            with self.assertRaises(ValueError):
                mod.download_media("file:///etc/passwd", "/tmp/should-not-write")
            with self.assertRaises(ValueError):
                mod.download_media("ftp://example.com/a.mp3", "/tmp/should-not-write")


if __name__ == "__main__":
    unittest.main()
