/**
 * GLSL for the holographic hand pipeline (WebGL2 / GLSL ES 3.00).
 *
 * Layers, back to front, all rendered additively into an HDR RGBA16F buffer:
 *   BODY   - SDF-inflated 3D hologram body (L3)
 *   ENERGY - bone energy veins inside the silhouette (L2)
 *   PART   - CPU-simulated GPU particles (instanced, velocity-stretched) (L4)
 * Then lens/grade pass: barrel + chromatic aberration + vignette + ACES + grade + grain.
 *
 * Light overlays (atmosphere, back-shell ghost, rim halo, tip flares, arcs, beam,
 * shockwave, bloom, anamorphic streak) are intentionally not part of this stack.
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
  col += vec3(0.80, 0.96, 1.0) * (spec * 3.0 * (0.35 + 0.85 * nFlow) + sheen * 0.10 + spec2 * N.z);

  col *= 1.0 + uPulse * (0.85 + 1.25 * fres);
  col += vec3(0.32, 0.55, 0.70) * uPulse * fres * 0.9;

  float scan = 0.5 + 0.5 * sin(rel.y * 0.82 - uTime * 2.6);
  col *= 0.93 + 0.07 * scan;
  float sweepPos = fract(uTime * 0.13 + uSeed * 0.37) * 1.5 - 0.25;
  float sweep = gauss((uv.y - sweepPos) / 0.06);
  col += uAccent * sweep * (0.08 + 0.24 * fres) * 0.9;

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

  float rline = gauss((rel.y - boundary) / (lineW * 0.26)) * (1.0 - step(0.999, uReveal));
  vec3 revealCol = (vec3(0.75, 0.97, 1.0) * 0.6 + uAccent * 0.55) * rline;

  vec3 outc = col * edge * revealMask;
  outc += pCol * pDot * edge * revealMask * 0.85;
  outc += revealCol;
  outc *= 1.0 - glOn * 0.3 * uGlitch;
  outColor = vec4(outc, 1.0);
}
`;

/** L2: energy veins pulsing along visible bones inside the body. Coordinates in `rel` CSS px. */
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
out vec4 outColor;

void main() {
  vec2 css = vec2(gl_FragCoord.x / uDev.x, (uRes.y - gl_FragCoord.y) / uDev.y);
  vec2 rel = css - uRectPos;
  if (rel.x < 0.0 || rel.y < 0.0 || rel.x > uRectSize.x || rel.y > uRectSize.y) discard;

  // the energy pass spans the larger rect so veins near the outline aren't clipped,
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
  acc += veinCol * (veinHot * 1.05 + veinSoft * 0.42) * vis * (0.55 + 0.9 * uPulse);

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

/** Final grade pass -> lens distortion, CA, vignette, ACES, grade, grain. */
export const COMPOSITE_FS = `${head}
uniform sampler2D uScene;
uniform vec2 uRes;
uniform float uTime;
uniform float uCA;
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

  vec3 col = scene;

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
