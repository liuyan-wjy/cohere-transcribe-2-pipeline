/**
 * 100% Client-Side In-Browser Cohere Transcribe 2.0 Nano (14 Languages)
 * Uses INT8 ONNX weights from Masterx/cohere-transcribe-2.0-nano-ONNX (Apache 2.0)
 * via onnxruntime-web + @huggingface/transformers v4 CohereAsrFeatureExtractor.
 *
 * Highlights:
 * - Zero backend servers, audio never leaves the visitor's browser.
 * - Single-encode, dual-decode for fast side-by-side Verbatim vs Clean comparison.
 * - Browser Cache API persistence so weights only download once.
 */
import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.min.mjs";
import {
  AutoTokenizer,
  CohereAsrFeatureExtractor,
  env as hfEnv,
} from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

hfEnv.allowLocalModels = false;
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.wasm.numThreads = 1; // Safe on Static Spaces without COOP/COEP headers (SIMD enabled)

const ONNX_REPO = "Masterx/cohere-transcribe-2.0-nano-ONNX";
const BASE_URL = `https://huggingface.co/${ONNX_REPO}/resolve/main/onnx`;
const CACHE_NAME = "vocetext-cohere2-nano-int8-v1";

// Verified token IDs from CohereLabs/cohere-transcribe-2.0-nano tokenizer
const DECODER_START_ID = 13764;
const PREFIX_IDS = [7, 4, 5]; // <|startofcontext|><|startoftranscript|><|pnc|>
const MODE_IDS = { verbatim: 221, clean: 222 };
const EOS_TOKEN_ID = 3;
const UNKNOWN_LANG_ID = 21;

export const LANGUAGE_TOKEN_IDS = {
  auto: UNKNOWN_LANG_ID,
  en: 62,
  pt: 149,
  es: 169,
  it: 97,
  de: 76,
  fr: 69,
  nl: 60,
  pl: 148,
  el: 77,
  zh: 50,
  ja: 98,
  ko: 110,
  vi: 194,
  ar: 28,
};

let tokenizer = null;
let featureExtractor = null;
let encoderSession = null;
let decoderSession = null;
let pastInputNames = [];
let pastShapeMeta = {};
let isLoaded = false;

async function fetchCachedBytes(url, label, onProgress) {
  let cache = null;
  try {
    if ("caches" in window) {
      cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        onProgress?.({ stage: label, pct: 100, note: `${label} (cached)` });
        return new Uint8Array(await cached.arrayBuffer());
      }
    }
  } catch {
    // Private browsing or quota unavailable
  }

  const resp = await fetch(url, { mode: "cors" });
  if (!resp.ok) {
    throw new Error(`Failed to fetch ${label}: HTTP ${resp.status}`);
  }
  const total = Number(resp.headers.get("content-length") || 0);
  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const pct = total > 0 ? Math.min(99, Math.round((loaded / total) * 100)) : 0;
    const mb = (loaded / 1048576).toFixed(1);
    const totalMb = total > 0 ? (total / 1048576).toFixed(0) : "?";
    onProgress?.({ stage: label, pct, note: `${label}: ${mb} / ${totalMb} MB (${pct}%)` });
  }

  const full = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    full.set(c, offset);
    offset += c.byteLength;
  }

  if (cache) {
    try {
      await cache.put(
        url,
        new Response(full, { headers: { "Content-Type": "application/octet-stream" } })
      );
    } catch {
      // Cache quota exceeded
    }
  }
  return full;
}

export function isModelReady() {
  return isLoaded;
}

export async function loadNanoBrowserModel(onProgress) {
  if (isLoaded) return;

  onProgress?.({ stage: "Tokenizer", pct: 4, note: "Loading Cohere 2.0 Nano tokenizer & mel frontend..." });
  tokenizer = await AutoTokenizer.from_pretrained(ONNX_REPO);
  featureExtractor = new CohereAsrFeatureExtractor({
    feature_size: 128,
    sampling_rate: 16000,
    n_fft: 512,
    win_length: 400,
    hop_length: 160,
    preemphasis: 0.97,
    padding_value: 0.0,
    dither: 0.0,
    max_audio_clip_s: 35,
    overlap_chunk_second: 5,
    padding_side: "right",
    return_attention_mask: true,
  });

  const encGraph = await fetchCachedBytes(`${BASE_URL}/encoder_model_int8.onnx`, "Encoder graph", (p) =>
    onProgress?.({ stage: p.stage, pct: 6, note: p.note })
  );
  const encData = await fetchCachedBytes(`${BASE_URL}/encoder_model_int8.onnx_data`, "Encoder INT8 (498 MB)", (p) =>
    onProgress?.({ stage: p.stage, pct: Math.round(6 + p.pct * 0.64), note: p.note })
  );
  onProgress?.({ stage: "Init Encoder", pct: 72, note: "Compiling INT8 FastConformer encoder in WASM..." });
  encoderSession = await ort.InferenceSession.create(encGraph, {
    executionProviders: ["wasm"],
    externalData: [{ path: "encoder_model_int8.onnx_data", data: encData }],
  });

  const decGraph = await fetchCachedBytes(`${BASE_URL}/decoder_model_merged_int8.onnx`, "Decoder graph", (p) =>
    onProgress?.({ stage: p.stage, pct: 75, note: p.note })
  );
  const decData = await fetchCachedBytes(
    `${BASE_URL}/decoder_model_merged_int8.onnx_data`,
    "Decoder INT8 (143 MB)",
    (p) => onProgress?.({ stage: p.stage, pct: Math.round(75 + p.pct * 0.2), note: p.note })
  );
  onProgress?.({ stage: "Init Decoder", pct: 97, note: "Compiling KV-cached INT8 decoder in WASM..." });
  decoderSession = await ort.InferenceSession.create(decGraph, {
    executionProviders: ["wasm"],
    externalData: [{ path: "decoder_model_merged_int8.onnx_data", data: decData }],
  });

  pastInputNames = decoderSession.inputNames.filter((n) => n.startsWith("past_key_values."));
  pastShapeMeta = {};
  for (const name of pastInputNames) {
    // 4-layer GQA decoder: 4 KV heads, head_dim 128
    pastShapeMeta[name] = { heads: 4, headDim: 128 };
  }

  isLoaded = true;
  onProgress?.({ stage: "Ready", pct: 100, note: "Cohere Transcribe 2.0 Nano (INT8) ready in your browser." });
}

export async function decodeAudioTo16kMono(arrayBuffer) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
    const targetRate = 16000;
    const length16k = Math.max(1, Math.ceil(decoded.duration * targetRate));
    const offline = new OfflineAudioContext(1, length16k, targetRate);
    const src = offline.createBufferSource();
    src.buffer = decoded;
    src.connect(offline.destination);
    src.start(0);
    const rendered = await offline.startRendering();
    return {
      samples: rendered.getChannelData(0),
      duration: rendered.duration,
    };
  } finally {
    await ctx.close();
  }
}

async function encodeChunk(chunkSamples) {
  const feats = await featureExtractor._call(chunkSamples);
  const dims = feats.input_features.dims; // [1, T, 128]
  const realFrames = dims[1];
  const inputFeatures = new ort.Tensor("float32", new Float32Array(feats.input_features.data), dims);
  const inputLengths = new ort.Tensor("int64", BigInt64Array.from([BigInt(realFrames)]), [1]);

  const encOutputs = await encoderSession.run({
    input_features: inputFeatures,
    input_lengths: inputLengths,
  });

  const cross = {};
  let sEnc = 0;
  for (const [k, v] of Object.entries(encOutputs)) {
    if (k.startsWith("cross_attn.")) {
      cross[k] = v;
      if (!sEnc) sEnc = v.dims[2];
    }
  }
  if (!sEnc) {
    const firstKey = Object.keys(encOutputs)[0];
    sEnc = encOutputs[firstKey].dims[1];
  }

  let valid = realFrames;
  for (let i = 0; i < 3; i++) {
    valid = Math.floor((valid - 1) / 2) + 1;
  }
  const biasArr = new Float32Array(sEnc);
  for (let i = valid; i < sEnc; i++) biasArr[i] = -1e4;
  const crossBias = new ort.Tensor("float32", biasArr, [1, 1, 1, sEnc]);

  return { cross, crossBias };
}

async function decodeFromEncoded(encoded, { language = "auto", mode = "clean", maxNewTokens = 224, onPartial } = {}) {
  const modeId = MODE_IDS[mode] ?? MODE_IDS.clean;
  const langId = LANGUAGE_TOKEN_IDS[language] ?? UNKNOWN_LANG_ID;
  let feedIds = [DECODER_START_ID, ...PREFIX_IDS, modeId, langId];

  let past = {};
  for (const name of pastInputNames) {
    const meta = pastShapeMeta[name];
    past[name] = new ort.Tensor("float32", new Float32Array(0), [1, meta.heads, 0, meta.headDim]);
  }

  const generated = [];
  let pos = 0;

  for (let step = 0; step < maxNewTokens; step++) {
    const posIds = new BigInt64Array(feedIds.length);
    for (let i = 0; i < feedIds.length; i++) posIds[i] = BigInt(pos + i);

    const feed = {
      input_ids: new ort.Tensor("int64", BigInt64Array.from(feedIds.map(BigInt)), [1, feedIds.length]),
      position_ids: new ort.Tensor("int64", posIds, [1, feedIds.length]),
      cross_bias: encoded.crossBias,
      ...encoded.cross,
      ...past,
    };

    const outs = await decoderSession.run(feed);
    pos += feedIds.length;

    const logits = outs.logits;
    const vocabSize = logits.dims[2];
    const lastOffset = (logits.dims[1] - 1) * vocabSize;
    const data = logits.data;
    let bestId = 0;
    let bestVal = -Infinity;
    for (let v = 0; v < vocabSize; v++) {
      if (data[lastOffset + v] > bestVal) {
        bestVal = data[lastOffset + v];
        bestId = v;
      }
    }

    const nextPast = {};
    for (const [k, v] of Object.entries(outs)) {
      if (k.startsWith("present.")) {
        nextPast[k.replace("present.", "past_key_values.")] = v;
      }
    }
    past = nextPast;

    if (bestId === EOS_TOKEN_ID) break;
    generated.push(bestId);
    feedIds = [bestId];

    if (onPartial && step % 4 === 3) {
      onPartial(tokenizer.decode(generated, { skip_special_tokens: true }).trim());
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  return tokenizer.decode(generated, { skip_special_tokens: true }).trim();
}

export async function compareVerbatimAndCleanInBrowser(
  arrayBuffer,
  { language = "auto", onStatus, onVerbatimPartial, onCleanPartial } = {}
) {
  if (!isLoaded) throw new Error("Load the browser model first.");

  onStatus?.("Decoding audio locally to 16 kHz mono...");
  const { samples, duration } = await decodeAudioTo16kMono(arrayBuffer);
  const chunks = featureExtractor.split_audio(samples);
  const t0 = performance.now();

  const verbParts = [];
  const cleanParts = [];

  for (let i = 0; i < chunks.length; i++) {
    onStatus?.(`Encoding chunk ${i + 1}/${chunks.length} locally in your browser...`);
    const encoded = await encodeChunk(chunks[i]);

    onStatus?.(`Decoding Verbatim mode (${i + 1}/${chunks.length})...`);
    const vPrefix = verbParts.length ? verbParts.join(" ") + " " : "";
    const vText = await decodeFromEncoded(encoded, {
      language,
      mode: "verbatim",
      onPartial: (p) => onVerbatimPartial?.(vPrefix + p),
    });
    if (vText) verbParts.push(vText);
    onVerbatimPartial?.(verbParts.join(" "));

    onStatus?.(`Decoding Clean mode (${i + 1}/${chunks.length}) from cached encoder...`);
    const cPrefix = cleanParts.length ? cleanParts.join(" ") + " " : "";
    const cText = await decodeFromEncoded(encoded, {
      language,
      mode: "clean",
      onPartial: (p) => onCleanPartial?.(cPrefix + p),
    });
    if (cText) cleanParts.push(cText);
    onCleanPartial?.(cleanParts.join(" "));
  }

  return {
    verbatim: verbParts.join(" ").trim(),
    clean: cleanParts.join(" ").trim(),
    duration: Number(duration.toFixed(2)),
    elapsedSec: Number(((performance.now() - t0) / 1000).toFixed(2)),
    chunks: chunks.length,
  };
}
