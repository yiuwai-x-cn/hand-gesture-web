/**
 * GLSL for the cinematic hologram hand pipeline (WebGL2 / GLSL ES 3.00).
 *
 * Layers, back to front, all rendered additively into an HDR RGBA16F buffer:
 *   ATMO   - volumetric backlight + floating dust / bokeh around the hand (L0)
 *   BACK   - chroma-split backshell parallax ghost (L1)
 *   BODY   - SDF-inflated 3D body, upgraded PBR-ish holo material (L3)
 *   ENERGY - bone energy veins, fingertip flares, pinch arcs, point beam, shockwave (L2/L5)
 *   PART   - CPU-simulated GPU particles (instanced, velocity-stretched) (L4)
 * Then a film-style post chain: bright-pass -> bloom mips -> anamorphic streaks ->
 * chromatic aberration + barrel + vignette + ACES + grade + grain (L6).
 */

export const FULLSCREEN_VS = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
`;

const COMMON = `
const float TAU = 6.2831853;
float hash11(float p) { p = fract(p * 0.1031); p *= p + 33.33; p *= p + p; return fract(p); }
float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
vec2 hash22(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
}
float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash12(i), hash12(i + vec2(1.0, 0.0)), u.x),
             mix(hash12(i + vec2(0.0, 1.0)), hash12(i + vec2(1.0, 1.0)), u.x), u.y);
}
float gauss(float x) { return exp(-x * x); }
float fbm(vec2 p) {
  float s = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) {
    s += a * vnoise(p);
    p = p * 2.03 + vec2(19.7, 7.3);
    a *= 0.5;
  }
  return s;
}
`;

const head = `#version 300 es
precision highp float;
${COMMON}
`;

/** L0: volumetric glow + dust motes. */
export const ATMO_FS = `${head}
uniform vec2 uRes;
uniform vec2 uDev;
uniform vec2 uAtmoPos;
uniform vec2 uAtmoSize;
uniform vec2 uPalmRel;
uniform float uScalePx;
uniform float uTime;
uniform vec3 uAccent;
uniform float uSeed;
uniform float uReveal;
uniform vec2 uParallax;
out vec4 outColor;

void main() {
  vec2 css = vec2(gl_FragCoord.x / uDev.x, (uRes.y - gl_FragCoord.y) / uDev.y);
  vec2 rel = css - uAtmoPos;
  if (rel.x < 0.0 || rel.y < 0.0 || rel.x > uAtmoSize.x || rel.y > uAtmoSize.y) discard;

  vec2 c = rel - uPalmRel;
  float r = length(c) / max(uScalePx, 1.0);
  float glow = exp(-r * r * 4.6) * 0.125;
  glow *= 0.72 + 0.28 * fbm(c * 0.007 + vec2(uTime * 0.08, -uTime * 0.12) + uSeed * 3.0);
  vec3 col = uAccent * glow;

  // drifting dust motes (a few are large soft bokeh discs)
  vec2 dp = rel + uParallax;
  float cs = 46.0;
  vec2 gcell = floor(dp / cs);
  float dust = 0.0;
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      vec2 cc = gcell + vec2(float(i), float(j));
      vec2 rnd = hash22(cc + uSeed * 11.3);
      float rnd2 = hash12(cc + 5.7 + uSeed * 2.0);
      vec2 drift = vec2(
        sin(uTime * (0.14 + rnd.x * 0.22) + rnd.y * 20.0),
        cos(uTime * (0.11 + rnd.y * 0.20) + rnd.x * 17.0)
      ) * 0.40;
      vec2 center = (cc + 0.5 + (rnd - 0.5) * 0.7 + drift) * cs;
      float dd = length(dp - center);
      float big = step(0.90, rnd2);
      float rad = mix(0.5 + rnd.x * 1.2, 3.2 + rnd.y * 4.5, big);
      float soft = mix(1.0, 7.0, big);
      float m = gauss(dd / (rad * soft));
      float tw = 0.55 + 0.45 * sin(uTime * (0.8 + rnd2 * 2.2) + rnd2 * 31.0);
      float bright = mix(0.42, 0.07, big);
      float near = gauss(length(center - uPalmRel) / (uScalePx * 1.05));
      dust += m * tw * bright * (0.12 + 0.88 * near);
    }
  }
  col += mix(uAccent, vec3(0.85, 0.95, 1.0), 0.55) * dust * 0.8;
  vec2 auv = rel / uAtmoSize;
  vec2 win = smoothstep(0.0, 0.2, auv) * smoothstep(0.0, 0.2, 1.0 - auv);
  vec2 q = (rel - uPalmRel) / (uAtmoSize * 0.5);
  float rw = 1.0 - smoothstep(0.50, 0.96, length(q));
  col *= win.x * win.y * rw * rw;
  outColor = vec4(col * uReveal, 1.0);
}
`;

/** L1: chroma-split backshell ghost with parallax. */
export const BACK_FS = `${head}
uniform sampler2D uSd;
uniform vec2 uRes;
uniform vec2 uDev;
uniform vec2 uRectPos;
uniform vec2 uRectSize;
uniform float uScalePx;
uniform float uMaskScale;
uniform float uTime;
uniform vec3 uAccent;
uniform float uSeed;
uniform float uReveal;
uniform float uGlitch;
uniform vec2 uVel;
uniform vec2 uPalm;
out vec4 outColor;

void main() {
  vec2 css = vec2(gl_FragCoord.x / uDev.x, (uRes.y - gl_FragCoord.y) / uDev.y);
  vec2 rel = css - uRectPos;
  vec2 uv0 = rel / uRectSize;
  if (uv0.x < -0.002 || uv0.x > 1.002 || uv0.y < -0.002 || uv0.y > 1.002) discard;

  vec2 c = uv0 - uPalm;
  vec2 uvB = uPalm + c * 0.958 - uVel * 0.024
    + vec2(sin(uTime * 0.6 + uSeed * 9.0), cos(uTime * 0.83 + uSeed * 13.0)) * 0.003;
  float sd = texture(uSd, uvB).r;
  float handMask = uScalePx * uMaskScale;
  float n = fbm(uv0 * 5.0 + vec2(uTime * 0.10, -uTime * 0.33) + uSeed * 7.0);

  float body = smoothstep(-1.0, 1.4, sd - 1.0 + n * 3.0);
  float rim = body * (1.0 - smoothstep(0.8, 8.0, sd));

  float band = floor(rel.y / 9.0 + uTime * 1.5 + uSeed * 5.0);
  float slices = step(0.42, hash12(vec2(band, uSeed * 3.0)));
  float amp = body * (0.05 + 0.05 * n) * slices + rim * 0.24;

  float side = sin(rel.x * 0.035 + uTime * 1.1 + uSeed * 6.0) * 0.5 + 0.5;
  vec3 mag = vec3(1.0, 0.12, 0.62);
  vec3 col = mix(uAccent, mag, 0.10 + 0.30 * rim) * (0.45 + 0.55 * side);

  float boundary = uRectSize.y * (1.0 - uReveal * 1.14);
  float rev = smoothstep(boundary - 16.0, boundary + 12.0, rel.y);
  if (uReveal > 0.999) rev = 1.0;
  rev *= smoothstep(0.0, 0.25, uReveal);

  outColor = vec4(col * amp * (0.42 + 0.35 * uGlitch) * rev, 1.0);
}
`;

/** L3: SDF-inflated solid hologram body. */
export const BODY_FS = `${head}
uniform sampler2D uSd;
uniform vec2 uRes;
uniform vec2 uDev;
uniform vec2 uRectPos;
uniform vec2 uRectSize;
uniform vec2 uTexSize;
uniform float uScalePx;
uniform float uMaskScale;
uniform float uTime;
uniform vec3 uAccent;
uniform float uSeed;
uniform float uReveal;
uniform float uPulse;
uniform float uGlitch;
out vec4 outColor;

float profile(float sd, float R) {
  float u = clamp(sd / R, 0.0, 1.0);
  float k = 1.0 - u;
  return R * sqrt(max(0.0, 1.0 - k * k));
}

void main() {
  vec2 css = vec2(gl_FragCoord.x / uDev.x, (uRes.y - gl_FragCoord.y) / uDev.y);
  vec2 rel = css - uRectPos;
  vec2 uv0 = rel / uRectSize;
  if (uv0.x < -0.002 || uv0.x > 1.002 || uv0.y < -0.002 || uv0.y > 1.002) discard;

  // glitch: horizontal screen-space slices shift the sampled silhouette
  float tq = floor(uTime * 22.0);
  float band = floor(css.y / 11.0);
  float bH = hash12(vec2(band * 1.7, tq * 1.31 + uSeed));
  float glOn = step(1.0 - uGlitch * 0.55, bH);
  vec2 uv = uv0;
  uv.x += (hash12(vec2(band + 3.1, tq * 0.73)) - 0.5) * 0.15 * glOn * uGlitch;
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) discard;

  float handMask = uScalePx * uMaskScale;
  float sdRaw = texture(uSd, uv).r;

  vec2 nuv = uv * vec2(uRectSize.x / uRectSize.y, 1.0) * 3.2;
  float nFlow = fbm(nuv * 1.9 + vec2(0.0, -uTime * 0.30) + uSeed * 5.0);
  float nFine = vnoise(nuv * 8.5 + vec2(uTime * 0.22, -uTime * 0.41));

  // noise-eroded boundary while materialising / glitching
  float erode = (1.0 - uReveal) * 0.15 + uGlitch * 0.10;
  float sd = sdRaw - erode * handMask * (nFlow - 0.34) * 2.0;

  // entrance: materialise from the wrist upward behind a scan band
  float lineW = max(2.0, 0.075 * handMask);
  float boundary = uRectSize.y * (1.0 - uReveal * 1.14);
  float revealMask = smoothstep(boundary - lineW * (0.5 + nFine * 1.5), boundary + lineW * 0.55, rel.y);
  if (uReveal > 0.999) revealMask = 1.0;

  float R = max(1.5, 0.058 * handMask);
  vec2 texel = 1.0 / uTexSize;
  float off = 1.35;
  float sdL = texture(uSd, uv - vec2(texel.x * off, 0.0)).r;
  float sdR = texture(uSd, uv + vec2(texel.x * off, 0.0)).r;
  float sdU = texture(uSd, uv - vec2(0.0, texel.y * off)).r;
  float sdD = texture(uSd, uv + vec2(0.0, texel.y * off)).r;
  float hL = profile(sdL, R);
  float hR = profile(sdR, R);
  float hU = profile(sdU, R);
  float hD = profile(sdD, R);
  float gx = (hR - hL) / (2.0 * off) * 1.45;
  float gy = (hD - hU) / (2.0 * off) * 1.45;
  vec3 N = normalize(vec3(-gx, -gy, 1.0));
  N = normalize(N + vec3((nFine - 0.5) * 0.18, (nFlow - 0.5) * 0.12, 0.0));

  vec3 L = normalize(vec3(-0.46, -0.58, 0.67));
  vec3 L2 = normalize(vec3(0.55, 0.62, 0.56));
  vec3 V = vec3(0.0, 0.0, 1.0);
  vec3 Hv = normalize(L + V);

  float diff = pow(clamp((dot(N, L) + 0.16) / 1.16, 0.0, 1.0), 1.9);
  float fill = clamp(dot(N, L2), 0.0, 1.0);
  float rim = 1.0 - clamp(N.z, 0.0, 1.0);
  float fres = pow(rim, 2.4);
  float nh = max(dot(N, Hv), 0.0);
  float spec = pow(nh, 64.0);
  float sheen = pow(nh, 10.0);
  float spec2 = pow(nh, 16.0) * 0.22;

  // thin-film iridescence on grazing angles (kept subtle so cyan stays dominant)
  vec3 irid = 0.5 + 0.5 * cos(TAU * (vec3(0.0, 0.33, 0.67) + rim * 1.15 + nFlow * 0.25 + uTime * 0.03));

  vec3 col = vec3(0.003, 0.011, 0.021);
  col += uAccent * (0.010 + 0.36 * diff * diff * (0.72 + 0.55 * nFlow) + 0.025 * fill);
  col += uAccent * fres * 0.85;
  col += (irid * 0.22 + vec3(0.05, 0.09, 0.12)) * pow(rim, 1.25) * 0.72;
  col += vec3(0.80, 0.96, 1.0) * (spec * 4.2 * (0.35 + 0.85 * nFlow) + sheen * 0.12 + spec2 * N.z);

  col *= 1.0 + uPulse * (0.85 + 1.25 * fres);
  col += vec3(0.32, 0.55, 0.70) * uPulse * fres * 0.9;

  float scan = 0.5 + 0.5 * sin(rel.y * 0.82 - uTime * 2.6);
  col *= 0.93 + 0.07 * scan;
  float sweepPos = fract(uTime * 0.13 + uSeed * 0.37) * 1.5 - 0.25;
  float sweep = gauss((uv.y - sweepPos) / 0.06);
  col += uAccent * sweep * (0.10 + 0.32 * fres) * 0.9;

  // micro sparkle lattice bound to the volume
  vec2 mp = rel * uMaskScale;
  float cellSize = 3.2;
  vec2 cell = floor(mp / cellSize);
  float pDot = 0.0;
  float pHot = 0.0;
  for (int j = -1; j <= 1; j++) {
    for (int i = -1; i <= 1; i++) {
      vec2 c = cell + vec2(float(i), float(j));
      vec2 rnd = hash22(c);
      vec2 center = (c + 0.16 + 0.68 * rnd) * cellSize;
      float rad = mix(0.16, 0.35, hash12(c + 7.31));
      float dd = length(mp - center) / cellSize;
      if (dd < rad) {
        float csd = texture(uSd, center / (uRectSize * uMaskScale)).r;
        float on = smoothstep(0.15, 1.6, csd);
        float r = 1.0 - dd / rad;
        float h = hash12(c + 3.17);
        float tw = 0.74 + 0.26 * sin(uTime * (1.3 + 1.9 * h) + h * 39.0);
        float w = r * r * on * tw;
        if (w > pDot) {
          pDot = w;
          pHot = step(0.86, h);
        }
      }
    }
  }
  vec3 pCol = mix(uAccent, vec3(0.86, 0.98, 1.0), 0.25 + 0.5 * pHot);
  pCol *= 0.34 + 0.55 * diff + 0.30 * fres;
  pCol += vec3(0.88, 1.0, 1.0) * pHot * 0.45;

  float edge = smoothstep(-0.85, 0.85, sd);
  float glowW = max(2.0, 0.032 * handMask);
  float halo = exp(min(sd, 0.0) / glowW) * (1.0 - edge);
  vec3 haloCol = uAccent * halo * (0.08 + 0.16 * fres) * (0.7 + 0.6 * nFlow);
  // fade the halo to zero at the SDF rect border so the quad never shows a seam
  vec2 ruv = rel / uRectSize;
  float rwin = smoothstep(0.0, 0.07, ruv.x) * smoothstep(0.0, 0.07, 1.0 - ruv.x)
             * smoothstep(0.0, 0.07, ruv.y) * smoothstep(0.0, 0.07, 1.0 - ruv.y);
  haloCol *= rwin;

  float rline = gauss((rel.y - boundary) / (lineW * 0.26)) * (1.0 - step(0.999, uReveal));
  vec3 revealCol = (vec3(0.75, 0.97, 1.0) * 0.85 + uAccent * 0.75) * rline;

  vec3 outc = col * edge * revealMask;
  outc += pCol * pDot * edge * revealMask * 0.85;
  outc += haloCol * (0.25 + 0.75 * revealMask);
  outc += revealCol;
  outc *= 1.0 - glOn * 0.3 * uGlitch;
  outColor = vec4(outc, 1.0);
}
`;

/** L2/L5: energy veins, tip flares, pinch arcs, point beam, shockwave ring. Coordinates in `rel` CSS px. */
export const ENERGY_FS = `${head}
uniform sampler2D uSd;
uniform vec2 uRes;
uniform vec2 uDev;
uniform vec2 uRectPos;
uniform vec2 uRectSize;
uniform vec2 uSdPos;
uniform vec2 uSdSize;
uniform float uScalePx;
uniform float uMaskScale;
uniform float uTime;
uniform vec3 uAccent;
uniform float uSeed;
uniform float uReveal;
uniform float uPulse;
uniform vec4 uBones[24];
uniform float uBoneW[24];
uniform int uBoneCount;
uniform vec2 uTips[5];
uniform float uTipGlow[5];
uniform vec4 uArcSeg[8];
uniform float uArcW[8];
uniform vec2 uBeamA;
uniform vec2 uBeamB;
uniform float uBeamI;
uniform vec3 uRing;
uniform float uRingI;
out vec4 outColor;

void main() {
  vec2 css = vec2(gl_FragCoord.x / uDev.x, (uRes.y - gl_FragCoord.y) / uDev.y);
  vec2 rel = css - uRectPos;
  if (rel.x < 0.0 || rel.y < 0.0 || rel.x > uRectSize.x || rel.y > uRectSize.y) discard;

  // energy pass spans the larger atmosphere rect so beams / shockwave are not clipped,
  // while the body mask still comes from the tight SDF rect.
  vec2 suv = (css - uSdPos) / uSdSize;
  float inSd = step(0.0, suv.x) * step(suv.x, 1.0) * step(0.0, suv.y) * step(suv.y, 1.0);
  float sd = texture(uSd, clamp(suv, 0.0, 1.0)).r;
  float handMask = uScalePx * uMaskScale;
  float inside = smoothstep(-1.0, 3.5, sd) * inSd;
  float vis = inside * uReveal;
  vec3 acc = vec3(0.0);

  // --- energy veins along visible bones, pulses travelling toward the fingertips ---
  float veinHot = 0.0;
  float veinSoft = 0.0;
  for (int i = 0; i < 24; i++) {
    if (i >= uBoneCount) break;
    vec4 b = uBones[i];
    vec2 a = b.xy;
    vec2 ab = b.zw - b.xy;
    vec2 pa = rel - a;
    float h = clamp(dot(pa, ab) / max(dot(ab, ab), 1e-4), 0.0, 1.0);
    float d = length(pa - ab * h);
    float w = max(1.1, 0.0075 * handMask);
    float core = gauss(d / w);
    float glow = gauss(d / (w * 4.2));
    float fi = float(i);
    float ft = fract(h * 1.35 - uTime * (0.55 + 0.11 * mod(fi, 4.0)) + uSeed * 0.71);
    float pulse = pow(ft, 7.0) * 3.0 + 0.30;
    float bw = uBoneW[i];
    veinHot += core * pulse * bw;
    veinSoft += glow * pulse * bw;
  }
  vec3 veinCol = mix(uAccent, vec3(0.86, 0.98, 1.0), 0.42);
  acc += veinCol * (veinHot * 0.82 + veinSoft * 0.40) * vis * (0.55 + 0.9 * uPulse);

  // --- fingertip flares ---
  float tips = 0.0;
  for (int j = 0; j < 5; j++) {
    vec2 dv = rel - uTips[j];
    float rr = length(dv) / max(1.0, uScalePx * 0.050);
    tips += exp(-rr * rr * 2.2) * uTipGlow[j];
  }
  acc += vec3(0.82, 0.97, 1.0) * tips * (0.55 + 0.8 * uPulse) * uReveal;

  // --- pinch lightning arcs ---
  float arcCore = 0.0;
  float arcGlow = 0.0;
  for (int k = 0; k < 8; k++) {
    float wk = uArcW[k];
    if (wk <= 0.0) continue;
    vec4 s = uArcSeg[k];
    vec2 pa = rel - s.xy;
    vec2 ba = s.zw - s.xy;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
    float d = length(pa - ba * h);
    arcCore += gauss(d / 1.35) * wk;
    arcGlow += gauss(d / 7.5) * wk;
  }
  float arcFlick = 0.72 + 0.28 * sin(uTime * 47.0 + uSeed * 12.0) * sin(uTime * 23.0 + 1.7);
  acc += (vec3(0.88, 0.98, 1.0) * arcCore * 2.4 + uAccent * (arcCore * 1.2 + arcGlow * 0.55)) * arcFlick;

  // --- pointing energy beam ---
  if (uBeamI > 0.001) {
    vec2 ba = uBeamB - uBeamA;
    vec2 pa = rel - uBeamA;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
    float d = length(pa - ba * h);
    float w = mix(1.6, 5.5, h) + 0.6 * sin(h * 40.0 - uTime * 26.0);
    float core = gauss(d / max(w * 0.55, 0.8));
    float halo = gauss(d / (w * 4.2));
    float prof = mix(1.0, 0.0, smoothstep(0.65, 1.0, h)) * smoothstep(0.0, 0.035, h);
    float flick = 0.72 + 0.28 * sin(h * 34.0 - uTime * 30.0);
    float muzzle = gauss(length(rel - uBeamA) / (uScalePx * 0.07));
    acc += (vec3(0.9, 0.98, 1.0) * (core * 2.2 * flick + muzzle * 1.6)
      + uAccent * (core * 1.0 + halo * 0.75) * (0.6 + 0.4 * flick)) * uBeamI * prof;
  }

  // --- gesture-switch shockwave ring ---
  if (uRingI > 0.001) {
    float d = abs(length(rel - uRing.xy) - uRing.z);
    float w = max(2.0, uScalePx * 0.022);
    float ring = gauss(d / w) + gauss(d / (w * 5.0)) * 0.35;
    float ang = atan(rel.y - uRing.y, rel.x - uRing.x);
    ring *= 0.7 + 0.3 * sin(ang * 9.0 + uTime * 6.0);
    acc += (vec3(0.85, 0.97, 1.0) * ring * 1.1 + uAccent * ring * 0.9) * uRingI;
  }

  outColor = vec4(acc, 1.0);
}
`;

/** L4: instanced particle streaks. */
export const PARTICLE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aVelSize;
layout(location = 2) in vec3 aColor;
uniform vec2 uRes;
uniform vec2 uDev;
out vec2 vUV;
out vec3 vColor;
void main() {
  vec2 corners[6];
  corners[0] = vec2(-1.0, -1.0);
  corners[1] = vec2( 1.0, -1.0);
  corners[2] = vec2(-1.0,  1.0);
  corners[3] = vec2( 1.0,  1.0);
  corners[4] = vec2(-1.0,  1.0);
  corners[5] = vec2( 1.0, -1.0);
  vec2 cr = corners[gl_VertexID];
  vec2 vel = aVelSize.xy;
  float sp = length(vel);
  vec2 dir = sp > 1e-3 ? vel / sp : vec2(0.0, -1.0);
  vec2 nrm = vec2(-dir.y, dir.x);
  float halfLen = aVelSize.z * (0.85 + min(sp * 0.016, 5.0));
  vec2 p = aPos + dir * cr.x * halfLen + nrm * cr.y * aVelSize.z;
  vec2 css = p * uDev;
  gl_Position = vec4(css.x / uRes.x * 2.0 - 1.0, 1.0 - css.y / uRes.y * 2.0, 0.0, 1.0);
  vUV = cr;
  vColor = aColor;
}
`;

export const PARTICLE_FS = `#version 300 es
precision highp float;
in vec2 vUV;
in vec3 vColor;
out vec4 outColor;
void main() {
  float along = max(0.0, 1.0 - vUV.x * vUV.x);
  float across = exp(-vUV.y * vUV.y * 3.4);
  float prof = along * across * 0.85 + pow(along, 3.0) * exp(-vUV.y * vUV.y * 9.0) * 1.15;
  outColor = vec4(vColor * prof, 1.0);
}
`;

/** L6a: bright-pass + downsample. uThreshold < 0 disables prefiltering. */
export const BLOOM_DOWN_FS = `#version 300 es
precision highp float;
uniform sampler2D uTex;
uniform vec2 uStep;
uniform float uThreshold;
uniform float uKnee;
in vec2 vUv;
out vec4 outColor;

vec3 pre(vec3 c) {
  if (uThreshold < 0.0) return c;
  float br = max(c.r, max(c.g, c.b));
  float soft = clamp(br - uThreshold + uKnee, 0.0, 2.0 * uKnee);
  soft = soft * soft / (4.0 * uKnee + 1e-4);
  float contrib = max(soft, br - uThreshold) / max(br, 1e-4);
  return c * contrib;
}

void main() {
  vec3 a = pre(texture(uTex, vUv + uStep * vec2(-1.0, -1.0)).rgb);
  vec3 b = pre(texture(uTex, vUv + uStep * vec2( 1.0, -1.0)).rgb);
  vec3 c = pre(texture(uTex, vUv + uStep * vec2(-1.0,  1.0)).rgb);
  vec3 d = pre(texture(uTex, vUv + uStep * vec2( 1.0,  1.0)).rgb);
  outColor = vec4((a + b + c + d) * 0.25, 1.0);
}
`;

/** L6b: tent upsample (drawn with additive blending onto the coarser-to-finer mip). */
export const BLOOM_UP_FS = `#version 300 es
precision highp float;
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform float uRadius;
in vec2 vUv;
out vec4 outColor;
void main() {
  vec2 d = uTexel * uRadius;
  vec3 c = texture(uTex, vUv).rgb * 4.0;
  c += (texture(uTex, vUv + vec2(-d.x, 0.0)).rgb + texture(uTex, vUv + vec2(d.x, 0.0)).rgb
      + texture(uTex, vUv + vec2(0.0, -d.y)).rgb + texture(uTex, vUv + vec2(0.0, d.y)).rgb) * 2.0;
  c += texture(uTex, vUv + vec2(-d.x, -d.y)).rgb + texture(uTex, vUv + vec2(d.x, -d.y)).rgb
     + texture(uTex, vUv + vec2(-d.x, d.y)).rgb + texture(uTex, vUv + vec2(d.x, d.y)).rgb;
  outColor = vec4(c / 16.0, 1.0);
}
`;

/** L6c: wide horizontal streak blur for the anamorphic flare. */
export const STREAK_FS = `#version 300 es
precision highp float;
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform float uSpread;
uniform float uAtten;
in vec2 vUv;
out vec4 outColor;
void main() {
  vec3 sum = vec3(0.0);
  float wsum = 0.0;
  for (int i = -7; i <= 7; i++) {
    float fi = float(i);
    float w = pow(uAtten, abs(fi));
    sum += texture(uTex, vUv + vec2(fi * uSpread * uTexel.x, 0.0)).rgb * w;
    wsum += w;
  }
  outColor = vec4(sum / wsum, 1.0);
}
`;

/** L6d: final composite -> lens distortion, CA, bloom, streaks, vignette, ACES, grade, grain. */
export const COMPOSITE_FS = `${head}
uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform sampler2D uStreak;
uniform vec2 uRes;
uniform float uTime;
uniform float uCA;
uniform float uBloomI;
uniform float uStreakI;
uniform float uVignette;
uniform float uGrain;
uniform float uExposure;
uniform float uGlitch;
in vec2 vUv;
out vec4 outColor;

vec3 aces(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
  float tq = floor(uTime * 20.0);
  vec2 uv = vUv;
  float band = floor(uv.y * 30.0 + uTime * 7.0);
  float gb = hash12(vec2(band, tq * 1.7));
  uv.x += step(1.0 - uGlitch * 0.30, gb) * (hash12(vec2(band + 2.0, tq * 0.9)) - 0.5) * 0.06 * uGlitch;

  vec2 cc = uv - 0.5;
  float rr = dot(cc, cc);
  vec2 base = 0.5 + cc * (1.0 + 0.012 * rr);
  vec2 caOff = cc * rr * uCA * 0.030;

  vec3 scene;
  scene.r = texture(uScene, base + caOff).r;
  scene.g = texture(uScene, base).g;
  scene.b = texture(uScene, base - caOff).b;

  vec3 bloom = texture(uBloom, base).rgb;
  bloom.r = texture(uBloom, base + caOff * 1.4).r;
  bloom.b = texture(uBloom, base - caOff * 1.4).b;
  vec3 streak = texture(uStreak, base).rgb;

  vec3 col = scene + bloom * uBloomI + streak * vec3(0.42, 0.72, 1.0) * uStreakI;

  float vig = 1.0 - smoothstep(0.30, 0.98, length((vUv - 0.5) * vec2(1.08, 1.0)) * 1.25) * uVignette;
  col *= vig;

  col *= uExposure;
  vec3 g = pow(aces(col), vec3(1.0 / 2.2));

  float lum = dot(g, vec3(0.2126, 0.7152, 0.0722));
  g = mix(g, g * vec3(0.90, 1.0, 1.12), 0.38 * (1.0 - smoothstep(0.0, 0.45, lum)));
  g = mix(g, g * vec3(1.05, 1.0, 0.96), 0.30 * smoothstep(0.55, 1.0, lum));
  g = clamp(g, 0.0, 1.0);
  g = mix(g, g * g * (3.0 - 2.0 * g), 0.20);

  float gr = hash12(gl_FragCoord.xy + fract(uTime) * 371.7) - 0.5;
  g += gr * uGrain * 0.055 * smoothstep(0.03, 0.16, lum);
  g *= 1.0 - 0.12 * uGlitch * step(0.72, hash12(vec2(band, 7.7)));
  outColor = vec4(g, 1.0);
}
`;
