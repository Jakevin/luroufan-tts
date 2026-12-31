// Runs the bilingual luroufan-yomi + en_frontend frontend, shared chibi-tts trunk, and ~96 KiB .film.gguf voices off the main thread.

// A function with one relaxed SIMD instruction validates only where the browser has relaxed SIMD.
const relaxed = WebAssembly.validate(new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 15, 1, 13, 0,
  65, 1, 253, 15, 65, 2, 253, 15, 253, 128, 2, 11]));

let engine, module, voices, trunkPlace = null;
let current = 0, chosen = ""; // the request being spoken, and the voice/film file it needs
const models = new Map(); // by file name: model index in wasm (legacy mode)
const films = new Map(); // by file name: film adapter index in wasm (v4 FiLM mode)

/** Nothing in some private windows, and none over plain HTTP. */
const openCache = async () => globalThis.caches?.open("luroufan-tts").catch(() => null);

/** The file's bytes, from this site's cache where it is there. `received` hears the bytes as they arrive. */
async function download(name, received) {
  const cache = await openCache();
  let response = await cache?.match(name);
  if (!response) {
    response = await fetch(name);
    if (!response.ok) throw new Error(`${name}: ${response.status}`);
    cache?.put(name, response.clone()).catch(() => {});
  }
  const chunks = [];
  let length = 0;
  for (const reader = response.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received((length += value.length));
  }
  const bytes = new Uint8Array(length);
  let at = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, at);
    at += chunk.length;
  }
  return bytes;
}

async function forgetOldFiles(names) {
  const cache = await openCache();
  if (!cache) return;
  const wanted = new Set(names.map((name) => new URL(name, location).href));
  for (const request of await cache.keys()) if (!wanted.has(request.url)) await cache.delete(request);
}

function addTrunk(bytes) {
  const at = module.reserve(bytes.length);
  new Uint8Array(module.wasm_memory().buffer, at, bytes.length).set(bytes);
  return engine.load_voice();
}

function addFilm(bytes) {
  const idx = engine.load_film(bytes);
  engine.speak_with_film(["<bos>", "a", "<eos>"], new Uint8Array([0, 1, 0]), trunkPlace, idx, 1, 0, 0).free();
  return idx;
}

/** Legacy standalone voice GGUF loader. */
function add(bytes) {
  const place = addTrunk(bytes);
  engine.speak(["<bos>", "a", "<eos>"], new Uint8Array([0, 1, 0]), place, 0, 1, 0, 0).free();
  return place;
}

async function load() {
  const files = await (await fetch("files.json", { cache: "no-cache" })).json();
  const { glue, wasm } = files[relaxed ? "relaxed" : "simd"];
  voices = files.voices;

  if (files.trunk) {
    const wanted = [wasm, files.yomi, files.trunk, voices[0].file];
    const total = wanted.reduce((sum, file) => sum + file.size, 0);
    const got = wanted.map(() => 0);
    const [code, yomi, trunk, film0] = await Promise.all(wanted.map((file, i) => download(file.name, (length) => {
      got[i] = length;
      postMessage({ type: "progress", done: got.reduce((a, b) => a + b, 0) / total });
    })));
    module = await import(`./${glue}`);
    await module.default({ module_or_path: code });
    engine = new module.LuroufanEngine();
    engine.load_yomi(yomi);
    trunkPlace = addTrunk(trunk);
    films.set(voices[0].file.name, Promise.resolve(addFilm(film0)));
    postMessage({ type: "ready", voices: voices.map((v) => v.voice), sampleRate: engine.sample_rate(), hop: engine.hop() });
    forgetOldFiles([...wanted, ...voices.map((v) => v.file)].map((file) => file.name)).catch(() => {});
  } else {
    const wanted = [wasm, files.yomi, voices[0].file];
    const total = wanted.reduce((sum, file) => sum + file.size, 0);
    const got = wanted.map(() => 0);
    const [code, yomi, voice] = await Promise.all(wanted.map((file, i) => download(file.name, (length) => {
      got[i] = length;
      postMessage({ type: "progress", done: got.reduce((a, b) => a + b, 0) / total });
    })));
    module = await import(`./${glue}`);
    await module.default({ module_or_path: code });
    engine = new module.LuroufanEngine();
    engine.load_yomi(yomi);
    models.set(voices[0].file.name, Promise.resolve(add(voice)));
    postMessage({ type: "ready", voices: voices.map((v) => v.voice), sampleRate: engine.sample_rate(), hop: engine.hop() });
    forgetOldFiles([...wanted, ...voices.map((v) => v.file)].map((file) => file.name)).catch(() => {});
  }
}

function getFilm(file) {
  if (!films.has(file.name)) {
    const received = (length) => chosen === file.name && postMessage({ type: "fetch", id: current, done: length / file.size });
    received(0);
    films.set(file.name, download(file.name, received).then(addFilm).catch((error) => {
      films.delete(file.name);
      throw error;
    }));
  }
  return films.get(file.name);
}

function model(file) {
  if (!models.has(file.name)) {
    const received = (length) => chosen === file.name && postMessage({ type: "fetch", id: current, done: length / file.size });
    received(0);
    models.set(file.name, download(file.name, received).then(add).catch((error) => {
      models.delete(file.name);
      throw error;
    }));
  }
  return models.get(file.name);
}

async function speak({ id, text, voice, speed, pitch }) {
  current = id;
  const entry = voices[voice];
  chosen = entry.file.name;
  const filmIndex = entry.film ? await getFilm(entry.file) : null;
  const place = entry.film ? trunkPlace : await model(entry.file);
  if (current !== id) return;
  const sentences = JSON.parse(engine.read(text));
  postMessage({ type: "read", id, sentences });
  for (const [index, { symbols, tones, default_speed }] of sentences.entries()) {
    const start = performance.now();
    const effSpeed = Math.max(0.25, Math.min(4.0, speed * (default_speed ?? 1.0)));
    const speech = entry.film
      ? engine.speak_with_film(symbols, Uint8Array.from(tones), place, filmIndex, effSpeed, pitch, 0)
      : engine.speak(symbols, Uint8Array.from(tones), place, entry.who, effSpeed, pitch, 0);
    const audio = speech.audio(), durations = speech.durations();
    speech.free();
    postMessage({ type: "audio", id, index, audio, durations, took: performance.now() - start }, [audio.buffer, durations.buffer]);
    await new Promise((resolve) => setTimeout(resolve)); // lets a newer request in
    if (current !== id) return;
  }
  postMessage({ type: "done", id });
}

const failed = (id) => (error) => postMessage({ type: "error", id, message: error?.message ?? String(error) });
onmessage = ({ data }) => {
  if (data.type === "speak") speak(data).catch(failed(data.id));
  if (data.type === "stop") current = 0;
};
load().catch(failed(0));
