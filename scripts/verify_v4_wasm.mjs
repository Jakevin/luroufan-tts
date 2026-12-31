#!/usr/bin/env node
// End-to-end Node.js V8 WASM test for luroufan-tts v4/v4.1.
// Supports BOTH FiLM mode (`files.trunk` + `voices[i].film`) and single-file multi-voice mode (`files.voices`).
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const DIST = join(process.cwd(), "web/dist");
const OUT = join(process.cwd(), "outputs/v4/wasm_audit");
mkdirSync(OUT, { recursive: true });

const files = JSON.parse(readFileSync(join(DIST, "files.json"), "utf8"));
const isFilmMode = Boolean(files.trunk);

const TEST_ITEMS = [
  { id: "zh_0", lang: "zh", text: "哈囉！今天星期三，我們一起去台北西門町逛街吃滷肉飯，記得把垃圾拿去丟掉喔！" },
  { id: "zh_1", lang: "zh", text: "這份報告的研究步驟和品質都很重要，記得先儲存，不要和塑膠垃圾混在一起。" },
  { id: "en_0", lang: "en", text: "Good morning, welcome to the live demo of our browser speech synthesizer." },
  { id: "en_1", lang: "en", text: "Please check the Wi-Fi connection before joining the afternoon meeting." },
  { id: "cs_0", lang: "cs", text: "今天下午兩點有 AI meeting，記得開 Wi-Fi 測試 live demo！" },
  { id: "cs_1", lang: "cs", text: "這支 browser TTS 只有 4 MB，完全在 Chrome 裡面離線跑。" },
];

function writeWav(path, audio, sr) {
  const buf = Buffer.alloc(44 + audio.length * 2);
  buf.write("RIFF", 0);
  buf.writeUInt32LE(36 + audio.length * 2, 4);
  buf.write("WAVEfmt ", 8);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(1, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36);
  buf.writeUInt32LE(audio.length * 2, 40);
  for (let i = 0; i < audio.length; i++) {
    const s = Math.max(-1, Math.min(1, audio[i]));
    buf.writeInt16LE(Math.round(s * 32767), 44 + i * 2);
  }
  writeFileSync(path, buf);
}

const sizeRow = (rel) => {
  const bytes = readFileSync(join(DIST, rel));
  return { file: rel, raw: bytes.length, gzip: gzipSync(bytes, { level: 9 }).length };
};

const sizeReport = {
  mode: isFilmMode ? "film" : "multi_voice_single_file",
  yomi: sizeRow(files.yomi.name),
  relaxed_wasm: sizeRow(files.relaxed.wasm.name),
  simd_wasm: sizeRow(files.simd.wasm.name),
};
if (isFilmMode) {
  sizeReport.trunk = sizeRow(files.trunk.name);
  sizeReport.voices = files.voices.map((v) => ({ voice: v.voice, who: v.who, ...sizeRow(v.file.name) }));
  sizeReport.first_load_relaxed = {
    raw: sizeReport.yomi.raw + sizeReport.trunk.raw + sizeReport.relaxed_wasm.raw + sizeReport.voices[0].raw,
    gzip: sizeReport.yomi.gzip + sizeReport.trunk.gzip + sizeReport.relaxed_wasm.gzip + sizeReport.voices[0].gzip,
  };
  sizeReport.first_load_simd = {
    raw: sizeReport.yomi.raw + sizeReport.trunk.raw + sizeReport.simd_wasm.raw + sizeReport.voices[0].raw,
    gzip: sizeReport.yomi.gzip + sizeReport.trunk.gzip + sizeReport.simd_wasm.gzip + sizeReport.voices[0].gzip,
  };
} else {
  const uniqueVoiceFiles = [...new Set(files.voices.map((v) => v.file.name))];
  sizeReport.model = sizeRow(uniqueVoiceFiles[0]);
  sizeReport.voices = files.voices.map((v) => ({ voice: v.voice, who: v.who, file: v.file.name }));
  sizeReport.first_load_relaxed = {
    raw: sizeReport.yomi.raw + sizeReport.model.raw + sizeReport.relaxed_wasm.raw,
    gzip: sizeReport.yomi.gzip + sizeReport.model.gzip + sizeReport.relaxed_wasm.gzip,
  };
  sizeReport.first_load_simd = {
    raw: sizeReport.yomi.raw + sizeReport.model.raw + sizeReport.simd_wasm.raw,
    gzip: sizeReport.yomi.gzip + sizeReport.model.gzip + sizeReport.simd_wasm.gzip,
  };
}

const results = { sizes: sizeReport, builds: {} };

for (const variant of ["relaxed", "simd"]) {
  const { glue, wasm } = files[variant];
  const mod = await import(pathToFileURL(join(DIST, glue)).href);
  const wasmBytes = readFileSync(join(DIST, wasm.name));
  await mod.default({ module_or_path: wasmBytes });
  const engine = new mod.LuroufanEngine();
  engine.load_yomi(readFileSync(join(DIST, files.yomi.name)));

  const loadedModels = new Map();
  const loadModelFile = (rel) => {
    if (!loadedModels.has(rel)) {
      const modelBytes = readFileSync(join(DIST, rel));
      const at = mod.reserve(modelBytes.length);
      new Uint8Array(mod.wasm_memory().buffer, at, modelBytes.length).set(modelBytes);
      loadedModels.set(rel, engine.load_voice());
    }
    return loadedModels.get(rel);
  };

  const trunkIdx = isFilmMode ? loadModelFile(files.trunk.name) : null;
  const sr = engine.sample_rate();

  const variantOut = {};
  for (const v of files.voices) {
    const modelIdx = isFilmMode ? trunkIdx : loadModelFile(v.file.name);
    const fIdx = isFilmMode ? engine.load_film(readFileSync(join(DIST, v.file.name))) : null;
    // warm up
    if (isFilmMode) {
      engine.speak_with_film(["<bos>", "a", "<eos>"], new Uint8Array([0, 1, 0]), modelIdx, fIdx, 1, 0, 0).free();
    } else {
      engine.speak(["<bos>", "a", "<eos>"], new Uint8Array([0, 1, 0]), modelIdx, v.who, 1, 0, 0).free();
    }

    let totSamples = 0, totMs = 0, maxPeak = 0, clips = 0;
    const vdir = join(OUT, `${variant}_${v.voice}`);
    mkdirSync(vdir, { recursive: true });
    for (const item of TEST_ITEMS) {
      const sents = JSON.parse(engine.read(item.text));
      const parts = [];
      for (const s of sents) {
        const t0 = performance.now();
        const effSpeed = Math.max(0.25, Math.min(4.0, s.default_speed ?? 1.0));
        const sp = isFilmMode
          ? engine.speak_with_film(s.symbols, Uint8Array.from(s.tones), modelIdx, fIdx, effSpeed, 0, 42)
          : engine.speak(s.symbols, Uint8Array.from(s.tones), modelIdx, v.who, effSpeed, 0, 42);
        const audio = sp.audio();
        sp.free();
        totMs += performance.now() - t0;
        totSamples += audio.length;
        for (let i = 0; i < audio.length; i++) {
          const a = Math.abs(audio[i]);
          if (a > maxPeak) maxPeak = a;
          if (a > 1.0) clips++;
          if (!Number.isFinite(audio[i])) throw new Error(`NaN/Inf in ${variant}/${v.voice}/${item.id}`);
        }
        parts.push(audio);
      }
      const total = parts.reduce((acc, p) => acc + p.length, 0);
      const joined = new Float32Array(total);
      let off = 0;
      for (const p of parts) { joined.set(p, off); off += p.length; }
      writeWav(join(vdir, `${item.id}.wav`), joined, sr);
    }
    const audioSec = totSamples / sr;
    variantOut[v.voice] = {
      audio_s: Number(audioSec.toFixed(2)),
      synth_ms: Math.round(totMs),
      rtf_x: Number(((audioSec * 1000) / Math.max(totMs, 1)).toFixed(1)),
      max_peak: Number(maxPeak.toFixed(4)),
      clip_samples: clips,
    };
  }
  results.builds[variant] = variantOut;
}

writeFileSync(join(OUT, "summary.json"), JSON.stringify(results, null, 2) + "\n");
console.log(JSON.stringify(results, null, 2));
