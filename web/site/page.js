import { cells, loudness, rest, rested, wav } from "./reading.js";

const $ = (id) => document.getElementById(id);
const form = $("speak"), field = $("text"), button = $("go"), rice = $("rice"), note = $("note"), save = $("save");
const FRAMES_A_GRAIN = 3;
const WORDS = {
  zh: {
    voices: {
      luroufan_girl: "滷肉飯女聲",
      luroufan_boy: "滷肉飯男聲",
      luroufan: "滷肉飯男聲",
      suqing: "蘇晴",
      luchuan: "陸川",
      linxi: "林溪",
    }, // the name on the page of each voice in the model files
    download: (percent) => `下載模型 ${percent}%`, prepare: "正在準備", speak: "朗讀", stop: "停止", failed: "載入失敗", unable: "無法執行",
    ready: "模型準備好了，所有語音都在這台裝置上本地合成。",
    unread: (why) => `無法朗讀：${why}`,
    unloaded: (why) => `模型載入失敗：${why}。請重新整理頁面再試一次。`,
    old: "這個瀏覽器無法執行此示範，請改用較新版的 Chrome、Edge、Firefox 或 Safari。",
    fetching: (percent) => `正在下載此聲音，${percent}%`,
    nothing: "這段文字裡沒有可以朗讀的內容。",
    took: (seconds, ms, times) => `${seconds} 秒的語音，合成耗時 ${ms} 毫秒，約為即時的 ${times} 倍。`,
    speed: (v) => `${v} 倍`, pitch: (v) => (v ? `${v} 半音` : "原聲"),
  },
  en: {
    voices: {
      luroufan_girl: "Luroufan (Female)",
      luroufan_boy: "Luroufan (Male)",
      luroufan: "Luroufan (Male)",
      suqing: "Su Qing",
      luchuan: "Lu Chuan",
      linxi: "Lin Xi",
    },
    download: (percent) => `Downloading ${percent}%`, prepare: "Getting ready", speak: "Read aloud", stop: "Stop", failed: "Not loaded", unable: "Cannot run",
    ready: "The models are ready. All the work happens on this device.",
    unread: (why) => `This could not be read: ${why}`,
    unloaded: (why) => `The models did not load: ${why}. Reload the page to try again.`,
    old: "This browser cannot run the demo. Try a recent Chrome, Edge, Firefox or Safari.",
    fetching: (percent) => `Downloading this voice, ${percent}%`,
    nothing: "There is nothing to read in this text. Enter Chinese or English.",
    took: (seconds, ms, times) => `${seconds} seconds of speech, made in ${ms} ms: ${times} times faster than real time.`,
    speed: (v) => `${v}×`, pitch: (v) => (v ? `${v} st` : "Normal"),
  },
};
const words = WORDS[document.documentElement.lang === "en" ? "en" : "zh"];

const worker = new Worker("worker.js", { type: "module" });
let sampleRate = 24000, hop = 256, ready = false;
let context = null, run = null, runs = 0;

const label = (text, disabled = false) => { button.textContent = text; button.disabled = disabled; };

worker.onmessage = ({ data }) => {
  if (data.type === "progress") label(data.done < 1 ? words.download(Math.floor(data.done * 100)) : words.prepare, true);
  else if (data.type === "ready") {
    ({ sampleRate, hop } = data);
    ready = true;
    offer(data.voices);
    label(words.speak);
    note.textContent = words.ready;
  } else if (data.type === "error") {
    if (data.id && data.id !== run?.id) return;
    if (run) run.fetching = false;
    note.textContent = data.id ? words.unread(data.message) : words.unloaded(data.message);
    if (ready) finish(); else label(words.failed, true);
  } else if (data.id === run?.id) heard(data);
};
worker.onerror = () => { note.textContent = words.old; label(words.unable, true); };

function heard(data) {
  if (data.type === "fetch") { run.fetching = true; note.textContent = words.fetching(Math.floor(data.done * 100)); }
  else if (data.type === "read") {
    if (!data.sentences.length) { note.textContent = words.nothing; return finish(); }
    run.sentences = data.sentences.map((sentence, i) => ({ ...show(sentence), rest: rest(run.text, sentence, data.sentences[i + 1]) / run.speed }));
  } else if (data.type === "audio") {
    run.fetching = false;
    const { index, durations, took } = data, audio = rested(data.audio, run.sentences[index].rest, sampleRate, hop);
    durations[durations.length - 1] += (audio.length - data.audio.length) / hop;
    run.took += took;
    run.made += data.audio.length / sampleRate;
    run.audio.push(audio);
    fill(run.sentences[index], audio, durations);
    play(run.sentences[index], audio);
    const seconds = run.audio.reduce((sum, part) => sum + part.length, 0) / sampleRate;
    note.textContent = words.took(seconds.toFixed(1), Math.round(run.took), Math.round((run.made * 1000) / Math.max(run.took, 1)));
  } else if (data.type === "done") {
    run.complete = true;
    if (save.href) URL.revokeObjectURL(save.href);
    save.href = URL.createObjectURL(wav(run.audio, sampleRate));
    save.hidden = false;
  }
}

/** A choice of voice, where the file has more than one. */
function offer(voices) {
  if (voices.length < 2) return;
  $("voices").append(...voices.map((name, i) => {
    const choice = document.createElement("label"), input = document.createElement("input");
    Object.assign(input, { type: "radio", name: "voice", value: i, checked: i === 0 });
    input.onchange = () => { if (run || rice.firstChild) { if (run) finish(); form.requestSubmit(); } };
    choice.append(input, words.voices[name] ?? name);
    return choice;
  }));
  $("voices").hidden = false;
}

/** Puts a sentence's characters on the page; the grains come with the audio. */
function show(sentence) {
  const line = document.createElement("p");
  const parts = cells(run.text, sentence).map((cell) => {
    const box = document.createElement("span");
    box.className = (cell.pinyin.length || cell.isPhone) ? "cell" : "cell mark";
    const [grains, text] = ["b", "span"].map((tag) => document.createElement(tag));
    text.textContent = cell.text;
    grains.ariaHidden = "true";
    box.append(grains, text);
    line.append(box);
    return { ...cell, box, grains };
  });
  rice.append(line);
  return { parts };
}

function fill(sentence, audio, durations) {
  const loud = loudness(audio, hop * FRAMES_A_GRAIN);
  const until = [0];
  for (const d of durations) until.push(until.at(-1) + d);
  sentence.grains = [];
  let next = 0;
  for (const part of sentence.parts) {
    const end = until[part.tokens[1]] / FRAMES_A_GRAIN;
    part.from = next;
    for (; next < Math.min(end, loud.length); next++) {
      const grain = document.createElement("s");
      grain.style.height = `${Math.round(9 + loud[next] * 55)}px`;
      part.grains.append(grain);
      sentence.grains.push(grain);
    }
    part.to = next;
  }
}

function play(sentence, audio) {
  const buffer = context.createBuffer(1, audio.length, sampleRate);
  buffer.copyToChannel(audio, 0);
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  sentence.start = Math.max(context.currentTime + 0.05, run.end);
  sentence.seconds = buffer.duration;
  run.end = sentence.start + buffer.duration;
  source.start(sentence.start);
  run.sources.push(source);
  if (!run.drawing) { run.drawing = true; requestAnimationFrame(draw); }
}

/** Marks what has been said. */
function draw() {
  if (!run) return;
  const now = context.currentTime - (context.outputLatency || 0);
  for (const sentence of run.sentences) {
    if (sentence.start === undefined) break;
    const at = Math.floor(((now - sentence.start) * sampleRate) / hop / FRAMES_A_GRAIN);
    for (; (sentence.said ??= 0) <= at && sentence.said < sentence.grains.length; sentence.said++) sentence.grains[sentence.said].className = "said";
    for (const part of sentence.parts) part.box.classList.toggle("now", at >= part.from && at < part.to && now < sentence.start + sentence.seconds);
  }
  if (run.complete && now > run.end) return finish();
  requestAnimationFrame(draw);
}

function finish() {
  for (const source of run?.sources ?? []) source.stop();
  for (const box of rice.querySelectorAll(".now")) box.classList.remove("now");
  if (run?.fetching) note.textContent = words.ready; // stopped while the voice was still coming
  worker.postMessage({ type: "stop" });
  run = null;
  label(words.speak);
}

form.onsubmit = async (event) => {
  event.preventDefault();
  if (!ready) return;
  if (run) return finish();
  const text = field.value.trim();
  if (!text) { field.focus(); return; }
  context ??= new AudioContext();
  const id = ++runs, speed = Number($("speed").value);
  run = { id, text, speed, sentences: [], audio: [], sources: [], took: 0, made: 0, end: 0, complete: false };
  rice.replaceChildren();
  save.hidden = true;
  label(words.stop);
  await context.resume();
  if (run?.id === id) worker.postMessage({ type: "speak", id, text, voice: Number(form.elements.voice?.value ?? 0), speed, pitch: (Number($("pitch").value) * Math.LN2) / 12 });
};

for (const sample of document.querySelectorAll("#samples button")) {
  sample.onclick = () => {
    field.value = (sample.querySelector("[lang]") ?? sample).textContent;
    if (run) finish();
    form.requestSubmit();
  };
}
for (const [id, print] of [["speed", (v) => words.speed(v.toFixed(1))], ["pitch", (v) => words.pitch(v && `${v > 0 ? "+" : "−"}${Math.abs(v)}`)]]) {
  const update = () => { $(`${id}-value`).textContent = print(Number($(id).value)); };
  $(id).oninput = update;
  update();
}

// The choice of a language holds for the next visit.
const other = document.querySelector("[data-language]");
other.addEventListener("click", () => { try { localStorage.language = other.dataset.language; } catch { /* no storage in some private windows */ } });
