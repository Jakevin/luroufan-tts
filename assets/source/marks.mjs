// The banner and the icon for luroufan-tts (Taiwanese braised pork rice, 魯肉飯).
import { C, grain, loudness, luroufan } from "./brand.mjs";

/** Luroufan speaks the example sentence; every grain's height is the loudness of the real audio there. */
export function banner({ audio }) {
  const width = 1536, height = 512, n = 23, x0 = 962, x1 = 1456;
  const pitch = (x1 - x0) / (n - 1);
  const row = loudness(audio.slice(2400, 34500), n)
    .map((v, i) => grain(x0 + i * pitch, 268, 17, 24 + 196 * v, { fill: i % 8 === 4 ? C.husk : C.grain })).join("");
  return {
    width,
    height,
    svg: `<rect width="${width}" height="${height}" fill="${C.field}"/>
    <text x="76" y="256" font-size="94" font-weight="900" fill="${C.grain}" letter-spacing="-1.5">luroufan-tts</text>
    <text x="82" y="324" font-size="36" font-weight="700" fill="${C.grain}" letter-spacing="1.5">一碗魯肉飯的台灣語音合成</text>
    ${luroufan(768, 286, 268, { turn: -4, steam: true })}
    ${row}`,
  };
}

export function icon() {
  const s = 1024;
  return {
    width: s,
    height: s,
    clear: true,
    svg: `<rect width="${s}" height="${s}" rx="228" fill="${C.field}"/>
    ${luroufan(428, 560, 560, { turn: -4, steam: true })}
    ${[[740, 170], [824, 300], [908, 200]].map(([x, h]) => grain(x, 540, 50, h)).join("")}`,
  };
}
