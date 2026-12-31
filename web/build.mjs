// Builds the demo page into web/dist: the wasm with and without relaxed SIMD, the model files and the site.
// Supports both legacy standalone/multi-voice GGUFs and v4 shared bilingual trunk + ~96 KiB .film.gguf adapters:
//
//   node web/build.mjs <yomi.gguf> <voice.gguf>...
//   node web/build.mjs <yomi.gguf> <trunk.gguf> --film <voice.film.gguf>...
//
// Needs Rust with the wasm32-unknown-unknown target and the wasm-bindgen command of the version Cargo.toml pins.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { cpSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const argv = process.argv.slice(2);
const filmIdx = argv.indexOf("--film");
const positional = filmIdx >= 0 ? argv.slice(0, filmIdx) : argv;
const filmPaths = [];
if (filmIdx >= 0) {
  for (let i = filmIdx; i < argv.length; i++) {
    if (argv[i] === "--film") {
      if (argv[i + 1]) filmPaths.push(argv[++i]);
    } else {
      filmPaths.push(argv[i]);
    }
  }
}
const [yomi, ...models] = positional;
if (!models.length) {
  throw new Error("usage: node web/build.mjs <yomi.gguf> <trunk.gguf> [--film <voice.film.gguf>...]");
}
const ROOT = fileURLToPath(new URL("..", import.meta.url)).replace(/\/$/, "");
const WASM = join(ROOT, "crates/web"), DIST = join(ROOT, "web/dist"), WORK = join(ROOT, "target");
const CARGO = process.env.CARGO_HOME ?? join(homedir(), ".cargo");

rmSync(DIST, { recursive: true, force: true });
cpSync(join(ROOT, "web/site"), DIST, { recursive: true });
for (const picture of ["icon.png", "banner.png", "architecture.png"]) cpSync(join(ROOT, "assets", picture), join(DIST, picture));
cpSync(join(ROOT, "assets/source/fonts/OFL.txt"), join(DIST, "nunito-OFL.txt"));
mkdirSync(join(DIST, "bin"));

/** Copies a file under a name that changes with its contents, so that a cached one is always the right one. */
function add(path, name, extension) {
  const bytes = readFileSync(path);
  const file = `bin/${name}-${createHash("sha256").update(bytes).digest("hex").slice(0, 10)}.${extension}`;
  writeFileSync(join(DIST, file), bytes);
  return { name: file, size: statSync(path).size };
}

/** Reads `chibi-tts.voices` from a GGUF header. */
function voicesIn(path) {
  const bytes = readFileSync(path), key = "chibi-tts.voices", at = bytes.indexOf(key) + key.length;
  if (at < key.length || bytes.readUInt32LE(at) !== 9 || bytes.readUInt32LE(at + 4) !== 8) throw new Error(`${path} names no voices`);
  const names = [];
  for (let i = Number(bytes.readBigUInt64LE(at + 8)), from = at + 16; i > 0; i--) {
    const end = from + 8 + Number(bytes.readBigUInt64LE(from));
    names.push(bytes.toString("utf8", from + 8, end));
    from = end;
  }
  return names;
}

/** Reads `film.voice` (string) and `film.anchor_voice` (u32) from a `.film.gguf` header. */
function filmMeta(path) {
  const bytes = readFileSync(path);
  const vKey = Buffer.from("film.voice");
  let vAt = bytes.indexOf(vKey);
  if (vAt < 0) throw new Error(`${path} has no film.voice`);
  vAt += vKey.length;
  if (bytes.readUInt32LE(vAt) !== 8) throw new Error(`${path} film.voice is not a string`);
  const vLen = Number(bytes.readBigUInt64LE(vAt + 4));
  const voice = bytes.toString("utf8", vAt + 12, vAt + 12 + vLen);

  const aKey = Buffer.from("film.anchor_voice");
  let aAt = bytes.indexOf(aKey);
  if (aAt < 0) throw new Error(`${path} has no film.anchor_voice`);
  aAt += aKey.length;
  if (bytes.readUInt32LE(aAt) !== 4) throw new Error(`${path} film.anchor_voice is not a u32`);
  const who = bytes.readUInt32LE(aAt + 4);
  return { voice, who };
}

const files = {
  yomi: add(yomi, "yomi", "gguf"),
};

if (filmPaths.length > 0) {
  if (models.length !== 1) throw new Error("--film mode expects exactly one shared trunk GGUF");
  const trunkFile = add(models[0], "trunk", "gguf");
  files.trunk = trunkFile;
  files.voices = filmPaths.map((fp) => {
    const { voice, who } = filmMeta(fp);
    const file = add(fp, `film-${voice}`, "gguf");
    return { voice, who, file, film: true };
  });
} else {
  files.voices = models.flatMap((path) => {
    const names = voicesIn(path), file = add(path, names.join("-"), "gguf");
    return names.map((voice, who) => ({ voice, who, file }));
  });
}

const twice = files.voices.find(({ voice }, i) => files.voices.findIndex((v) => v.voice === voice) < i);
if (twice) throw new Error(`two files hold the voice ${twice.voice}`);
for (const [build, features] of Object.entries({ simd: "+simd128", relaxed: "+simd128,+relaxed-simd" })) {
  const target = join(WORK, build), out = join(WORK, `${build}-bindgen`);
  execFileSync("cargo", ["build", "--locked", "--release", "--target", "wasm32-unknown-unknown", "--target-dir", target], {
    cwd: WASM, stdio: "inherit",
    // Panic messages name source files; without this they would name the builder's home folder.
    env: { ...process.env, RUSTFLAGS: `-C target-feature=${features} --remap-path-prefix=${CARGO}=/cargo --remap-path-prefix=${ROOT}=/luroufan-tts` },
  });
  execFileSync("wasm-bindgen", ["--target", "web", "--no-typescript", "--remove-name-section", "--remove-producers-section", "--out-dir", out,
    join(target, "wasm32-unknown-unknown/release/luroufan_web.wasm")], { stdio: "inherit" });
  files[build] = { wasm: add(join(out, "luroufan_web_bg.wasm"), build, "wasm"), glue: add(join(out, "luroufan_web.js"), build, "js").name };
}

// A browser keeps the site's own files for ten minutes. With their contents in the address, a new page never meets an old script.
const own = readdirSync(join(ROOT, "web/site")).filter((name) => /\.(js|css|html)$/.test(name)).sort();
const version = createHash("sha256").update(own.map((name) => readFileSync(join(DIST, name), "utf8")).join("\0")).digest("hex").slice(0, 10);
for (const name of own) {
  const path = join(DIST, name);
  writeFileSync(path, readFileSync(path, "utf8").replace(/(["'])((?:\.\/)?(?:page|reading|worker)\.js|style\.css)\1/g, `$1$2?${version}$1`));
}
writeFileSync(join(DIST, "files.json"), JSON.stringify(files, null, 1));
console.log(files);
