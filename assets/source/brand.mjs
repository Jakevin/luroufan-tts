// The look shared by the README's pictures and the demo page: flat colours, and grains of rice (mili, 米粒).
export const C = {
  field: "#1c6b4a",
  deep: "#124b34",
  grain: "#fffdf4",
  riceShade: "#efe8d4",
  ink: "#17231d",
  sprout: "#a8d672",
  leafDark: "#7ab54c",
  husk: "#e8b34b",
  radish: "#f6c94c",
  radishEdge: "#dfa528",
  cheek: "#f3b49a",
  bowlRed: "#d6523c",
  porkDark: "#5e2c14",
  porkMid: "#87421e",
  porkLight: "#a95828",
  porkGloss: "#d89562",
  eggShell: "#8a4b22",
  eggWhite: "#f8e7c4",
  yolk: "#eeae38",
};

/** A grain of rice standing upright, centred on (x, y): long sides, tapered ends. */
export function grain(x, y, w, h, { fill = C.grain, turn = 0 } = {}) {
  const a = w / 2, b = h / 2, k = Math.min(b, a * 3.4);
  const d = `M0 ${-b} C${a * 0.6} ${-b} ${a} ${k * 0.42 - b} ${a} ${k - b} L${a} ${b - k} C${a} ${b - k * 0.42} ${a * 0.6} ${b} 0 ${b} ` +
    `C${-a * 0.6} ${b} ${-a} ${b - k * 0.42} ${-a} ${b - k} L${-a} ${k - b} C${-a} ${k * 0.42 - b} ${-a * 0.6} ${-b} 0 ${-b} Z`;
  return `<path d="${d}" fill="${fill}" transform="translate(${x} ${y}) rotate(${turn})"/>`;
}

/** Mili: a plump grain with a sprout, speaking. `s` is its height. */
export function mili(x, y, s, { turn = 8 } = {}) {
  const w = s * 0.62;
  return `<g transform="translate(${x} ${y}) rotate(${turn})">
    <path d="M${w * 0.02} ${-s * 0.47} C${w * 0.02} ${-s * 0.55} ${w * 0.02} ${-s * 0.59} ${w * 0.05} ${-s * 0.64}" stroke="${C.sprout}" stroke-width="${s * 0.035}" fill="none" stroke-linecap="round"/>
    <path d="M${w * 0.04} ${-s * 0.62} C${w * 0.1} ${-s * 0.8} ${w * 0.32} ${-s * 0.84} ${w * 0.5} ${-s * 0.78} C${w * 0.42} ${-s * 0.64} ${w * 0.22} ${-s * 0.57} ${w * 0.04} ${-s * 0.62} Z" fill="${C.sprout}"/>
    <path d="M${w * 0.03} ${-s * 0.62} C${-w * 0.04} ${-s * 0.75} ${-w * 0.18} ${-s * 0.79} ${-w * 0.32} ${-s * 0.75} C${-w * 0.27} ${-s * 0.64} ${-w * 0.12} ${-s * 0.59} ${w * 0.03} ${-s * 0.62} Z" fill="${C.sprout}"/>
    <mask id="germ"><rect x="${-s}" y="${-s}" width="${2 * s}" height="${2 * s}" fill="#fff"/><ellipse cx="${-w * 0.45}" cy="${-s * 0.37}" rx="${s * 0.095}" ry="${s * 0.075}" transform="rotate(-48 ${-w * 0.45} ${-s * 0.37})" fill="#000"/></mask>
    <g mask="url(#germ)">${grain(0, 0, w, s)}</g>
    <ellipse cx="${-w * 0.17}" cy="${s * 0.0}" rx="${s * 0.034}" ry="${s * 0.05}" fill="${C.ink}"/>
    <ellipse cx="${w * 0.23}" cy="${s * 0.0}" rx="${s * 0.034}" ry="${s * 0.05}" fill="${C.ink}"/>
    <ellipse cx="${-w * 0.29}" cy="${s * 0.105}" rx="${s * 0.045}" ry="${s * 0.028}" fill="${C.cheek}"/>
    <ellipse cx="${w * 0.35}" cy="${s * 0.105}" rx="${s * 0.045}" ry="${s * 0.028}" fill="${C.cheek}"/>
    <ellipse cx="${w * 0.03}" cy="${s * 0.115}" rx="${s * 0.034}" ry="${s * 0.042}" fill="${C.ink}"/>
  </g>`;
}

/** Luroufan: a cheerful flat-vector bowl of Taiwanese braised pork rice (魯肉飯), speaking. `s` is its overall scale. */
export function luroufan(x, y, s, { turn = -4, steam = true } = {}) {
  const r = (v) => (v * s).toFixed(2);
  const id = `lrf-${Math.round(x)}-${Math.round(y)}`;
  const pork = [
    [-0.19, -0.14, 0.11, 0.08, -14, C.porkDark],
    [-0.08, -0.20, 0.12, 0.09, 10, C.porkMid],
    [0.04, -0.17, 0.11, 0.08, -8, C.porkLight],
    [-0.14, -0.07, 0.12, 0.085, 8, C.porkMid],
    [-0.01, -0.10, 0.13, 0.09, -6, C.porkDark],
    [0.10, -0.09, 0.11, 0.08, 16, C.porkMid],
    [-0.25, -0.03, 0.095, 0.075, -18, C.porkLight],
    [-0.09, -0.01, 0.11, 0.08, 6, C.porkLight],
    [0.04, -0.01, 0.115, 0.08, -10, C.porkDark],
    [-0.19, 0.01, 0.085, 0.065, 14, C.porkDark],
    [0.15, -0.01, 0.09, 0.068, -12, C.porkLight],
  ].map(([cx, cy, pw, ph, rot, fill]) =>
    `<g transform="translate(${r(cx)} ${r(cy)}) rotate(${rot})">
      <rect x="${r(-pw / 2)}" y="${r(-ph / 2)}" width="${r(pw)}" height="${r(ph)}" rx="${r(0.024)}" fill="${fill}"/>
      <rect x="${r(-pw * 0.28)}" y="${r(-ph * 0.30)}" width="${r(pw * 0.38)}" height="${r(ph * 0.19)}" rx="${r(0.01)}" fill="${C.porkGloss}" opacity="0.55"/>
    </g>`
  ).join("");

  const steamPaths = steam ? `<g stroke="${C.grain}" stroke-width="${r(0.022)}" stroke-linecap="round" fill="none" opacity="0.55">
      <path d="M${r(-0.18)} ${r(-0.34)} C${r(-0.22)} ${r(-0.40)} ${r(-0.13)} ${r(-0.44)} ${r(-0.17)} ${r(-0.50)}"/>
      <path d="M${r(0.00)} ${r(-0.38)} C${r(-0.04)} ${r(-0.44)} ${r(0.05)} ${r(-0.48)} ${r(0.01)} ${r(-0.54)}"/>
      <path d="M${r(0.18)} ${r(-0.34)} C${r(0.14)} ${r(-0.39)} ${r(0.22)} ${r(-0.43)} ${r(0.19)} ${r(-0.49)}"/>
    </g>` : "";

  return `<g transform="translate(${x} ${y}) rotate(${turn})">
    <defs>
      <clipPath id="${id}-bowl">
        <path d="M${r(-0.45)} ${r(0.03)} Q${r(-0.45)} ${r(0.35)} ${r(-0.15)} ${r(0.36)} L${r(0.15)} ${r(0.36)} Q${r(0.45)} ${r(0.35)} ${r(0.45)} ${r(0.03)} Z"/>
      </clipPath>
    </defs>

    ${steamPaths}

    <!-- Bright pickled yellow radish slices (黃蘿蔔) peeking clearly on the left -->
    <g transform="translate(${r(-0.33)} ${r(-0.10)}) rotate(-24)">
      <ellipse cx="0" cy="0" rx="${r(0.135)}" ry="${r(0.105)}" fill="${C.radishEdge}"/>
      <ellipse cx="0" cy="${r(-0.009)}" rx="${r(0.118)}" ry="${r(0.090)}" fill="${C.radish}"/>
      <ellipse cx="${r(-0.032)}" cy="${r(-0.028)}" rx="${r(0.038)}" ry="${r(0.017)}" fill="${C.grain}" opacity="0.45"/>
    </g>

    <!-- Half braised soy egg (滷蛋) peeking clearly with yolk on the right -->
    <g transform="translate(${r(0.30)} ${r(-0.14)}) rotate(20)">
      <ellipse cx="0" cy="0" rx="${r(0.155)}" ry="${r(0.185)}" fill="${C.eggShell}"/>
      <ellipse cx="${r(0.012)}" cy="${r(0.008)}" rx="${r(0.128)}" ry="${r(0.155)}" fill="${C.eggWhite}"/>
      <circle cx="${r(0.028)}" cy="${r(0.018)}" r="${r(0.075)}" fill="${C.yolk}"/>
      <ellipse cx="${r(0.006)}" cy="${r(-0.008)}" rx="${r(0.024)}" ry="${r(0.015)}" fill="${C.grain}" opacity="0.45" transform="rotate(-25 ${r(0.006)} ${r(-0.008)})"/>
    </g>

    <!-- Fluffy white rice mound -->
    <path d="M${r(-0.40)} ${r(0.05)} C${r(-0.40)} ${r(-0.24)} ${r(-0.16)} ${r(-0.30)} ${r(0.00)} ${r(-0.29)} C${r(0.16)} ${r(-0.30)} ${r(0.40)} ${r(-0.22)} ${r(0.40)} ${r(0.05)} Z" fill="${C.riceShade}"/>
    <path d="M${r(-0.39)} ${r(0.04)} C${r(-0.38)} ${r(-0.22)} ${r(-0.15)} ${r(-0.28)} ${r(0.00)} ${r(-0.27)} C${r(0.15)} ${r(-0.28)} ${r(0.38)} ${r(-0.20)} ${r(0.38)} ${r(0.03)} Z" fill="${C.grain}"/>

    <!-- Braised sauce glaze pool over the rice -->
    <path d="M${r(-0.33)} ${r(0.02)} C${r(-0.30)} ${r(-0.18)} ${r(-0.14)} ${r(-0.25)} ${r(0.02)} ${r(-0.23)} C${r(0.16)} ${r(-0.22)} ${r(0.28)} ${r(-0.11)} ${r(0.27)} ${r(0.02)} C${r(0.22)} ${r(0.06)} ${r(0.14)} ${r(-0.01)} ${r(0.08)} ${r(0.04)} C${r(0.02)} ${r(0.08)} ${r(-0.06)} ${r(0.01)} ${r(-0.13)} ${r(0.05)} C${r(-0.21)} ${r(0.08)} ${r(-0.28)} ${r(0.03)} ${r(-0.33)} ${r(0.02)} Z" fill="${C.porkMid}" opacity="0.92"/>

    <!-- Glossy diced braised pork belly cubes (滷肉燥) -->
    ${pork}

    <!-- Signature green cilantro/scallion twin-leaf sprout on top -->
    <g transform="translate(${r(-0.03)} ${r(-0.23)}) rotate(-8)">
      <path d="M0 0 C${r(0.00)} ${r(-0.06)} ${r(0.01)} ${r(-0.08)} ${r(0.02)} ${r(-0.10)}" stroke="${C.leafDark}" stroke-width="${r(0.022)}" fill="none" stroke-linecap="round"/>
      <path d="M${r(0.01)} ${r(-0.08)} C${r(0.05)} ${r(-0.18)} ${r(0.16)} ${r(-0.19)} ${r(0.22)} ${r(-0.12)} C${r(0.17)} ${r(-0.05)} ${r(0.08)} ${r(-0.04)} ${r(0.01)} ${r(-0.08)} Z" fill="${C.sprout}"/>
      <path d="M${r(0.01)} ${r(-0.08)} C${r(-0.04)} ${r(-0.16)} ${r(-0.13)} ${r(-0.17)} ${r(-0.18)} ${r(-0.10)} C${r(-0.13)} ${r(-0.04)} ${r(-0.05)} ${r(-0.04)} ${r(0.01)} ${r(-0.08)} Z" fill="${C.sprout}"/>
    </g>

    <!-- Bowl foot ring -->
    <path d="M${r(-0.21)} ${r(0.32)} L${r(-0.17)} ${r(0.41)} Q${r(0.00)} ${r(0.44)} ${r(0.17)} ${r(0.41)} L${r(0.21)} ${r(0.32)} Z" fill="${C.riceShade}"/>

    <!-- Main ceramic bowl body -->
    <path d="M${r(-0.45)} ${r(0.03)} Q${r(-0.45)} ${r(0.35)} ${r(-0.15)} ${r(0.36)} L${r(0.15)} ${r(0.36)} Q${r(0.45)} ${r(0.35)} ${r(0.45)} ${r(0.03)} Z" fill="${C.grain}"/>
    <!-- Soft bottom shadow curve for plump ceramic volume -->
    <g clip-path="url(#${id}-bowl)">
      <path d="M${r(-0.48)} ${r(0.28)} Q${r(0.00)} ${r(0.38)} ${r(0.48)} ${r(0.24)} L${r(0.48)} ${r(0.42)} L${r(-0.48)} ${r(0.42)} Z" fill="${C.riceShade}"/>
      <!-- Classic Taiwanese red + gold ceramic rim stripes -->
      <rect x="${r(-0.48)}" y="${r(0.03)}" width="${r(0.96)}" height="${r(0.046)}" fill="${C.bowlRed}"/>
      <rect x="${r(-0.48)}" y="${r(0.076)}" width="${r(0.96)}" height="${r(0.018)}" fill="${C.husk}"/>
    </g>
    <!-- Crisp lip rim -->
    <rect x="${r(-0.465)}" y="${r(0.012)}" width="${r(0.93)}" height="${r(0.036)}" rx="${r(0.018)}" fill="${C.grain}"/>

    <!-- Kawaii speaking face on bowl front -->
    <ellipse cx="${r(-0.14)}" cy="${r(0.185)}" rx="${r(0.031)}" ry="${r(0.041)}" fill="${C.ink}"/>
    <ellipse cx="${r(0.14)}" cy="${r(0.185)}" rx="${r(0.031)}" ry="${r(0.041)}" fill="${C.ink}"/>
    <circle cx="${r(-0.15)}" cy="${r(0.171)}" r="${r(0.011)}" fill="${C.grain}"/>
    <circle cx="${r(0.13)}" cy="${r(0.171)}" r="${r(0.011)}" fill="${C.grain}"/>
    <ellipse cx="${r(-0.235)}" cy="${r(0.232)}" rx="${r(0.048)}" ry="${r(0.026)}" fill="${C.cheek}"/>
    <ellipse cx="${r(0.235)}" cy="${r(0.232)}" rx="${r(0.048)}" ry="${r(0.026)}" fill="${C.cheek}"/>
    <ellipse cx="${r(0.00)}" cy="${r(0.242)}" rx="${r(0.036)}" ry="${r(0.042)}" fill="${C.ink}"/>
    <path d="M${r(-0.022)} ${r(0.260)} Q${r(0.00)} ${r(0.278)} ${r(0.022)} ${r(0.260)} Q${r(0.00)} ${r(0.248)} ${r(-0.022)} ${r(0.260)} Z" fill="${C.cheek}"/>
  </g>`;
}

/** Loudness of `audio` in `n` equal steps, the loudest 1. */
export function loudness(audio, n) {
  const step = audio.length / n;
  const out = Array.from({ length: n }, (_, i) => {
    const part = audio.slice(Math.floor(i * step), Math.floor((i + 1) * step));
    return Math.sqrt(part.reduce((sum, v) => sum + v * v, 0) / Math.max(1, part.length));
  });
  const top = Math.max(...out);
  return out.map((v) => v / top);
}
