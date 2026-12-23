/**
 * GLSL for MOD-02 "Stellar Forge" (WebGL2 / GLSL ES 3.00).
 *
 * Pipeline:
 *   GPGPU sim (RGBA32F/16F ping-pong, NEAREST):
 *     SIM_VEL_FS  -> velocity from formation target + hand forces + turbulence + shock shell
 *     SIM_POS_FS  -> position integration
 *     COPY_FS     -> snapshot current positions as morph source
 *     METRICS_FS  -> 1x1 readback (capture mass, kinetic energy, spread)
 *   Scene (RGBA16F HDR, additive):
 *     BACKDROP_FS -> deep-space nebula wash
 *     STAR_VS/FS  -> distant star field (GL_POINTS)
 *     PARTICLE_VS/FS -> velocity-stretched soft quads (no vertex buffers, gl_VertexID)
 *     CORE_VS/FS  -> accretion core flare billboard
 *     SHOCK_VS/FS -> expanding shock ring billboard
 *   Post:
 *     POST_BRIGHT_FS -> soft-knee bright pass + downsample
 *     POST_UP_FS     -> tent upsample (additive)
 *     STREAK_FS      -> horizontal anamorphic streak
 *     COMPOSITE_FS   -> barrel, chromatic aberration, bloom/streak add, vignette,
 *                       flash/alert, ACES, cool/warm grade, S-curve, grain
 */

const NOISE = `
float hash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
`;

export const PF_FS_VS = `#version 300 es
out vec2 vUV;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0;
  vUV = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

export const PF_SIM_VEL_FS = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uPos;
uniform sampler2D uVel;
uniform sampler2D uSeed;
uniform sampler2D uFrom;
uniform sampler2D uTo;
uniform float uDt;
uniform float uTime;
uniform float uMorph;
uniform float uStiff;
uniform float uCurl;
uniform float uDamp;
uniform float uPull;
uniform float uSwirl;
uniform float uPush;
uniform vec3 uHand;
uniform vec3 uShockC;
uniform float uShockR;
uniform float uShockW;
uniform float uShockStr;
out vec4 o;

void main() {
  ivec2 cell = ivec2(gl_FragCoord.xy);
  vec3 pos = texelFetch(uPos, cell, 0).xyz;
  vec3 vel = texelFetch(uVel, cell, 0).xyz;
  vec4 sd = texelFetch(uSeed, cell, 0);

  // staggered per-particle morph from snapshot -> target formation
  float delay = sd.w * 0.32;
  float mt = clamp((uMorph - delay) / 0.68, 0.0, 1.0);
  mt = mt * mt * (3.0 - 2.0 * mt);
  vec3 home = mix(texelFetch(uFrom, cell, 0).xyz, texelFetch(uTo, cell, 0).xyz, mt);

  // compression toward the palm / expansion away from it
  vec3 hope = mix(home, uHand, uPull);
  hope = uHand + (hope - uHand) * (1.0 + uPush * 0.9);
  vec3 acc = (hope - pos) * uStiff;

  // harmonic turbulence (cheap swirling flow, boosted while morphing)
  vec3 q = pos * 0.58 + sd.xyz * 1.9;
  float tm = uTime * 0.55;
  vec3 flow = vec3(
    sin(q.y * 1.31 + tm + q.z * 0.37) + cos(q.z * 1.07 - tm * 0.8),
    sin(q.z * 1.19 - tm * 0.7 + q.x * 0.41) + cos(q.x * 0.93 + tm * 0.6),
    sin(q.x * 1.23 + tm * 0.9 + q.y * 0.31) + cos(q.y * 1.11 - tm * 0.5)
  );
  float morphBoost = 1.0 + 1.7 * sin(mt * 3.14159265);
  acc += flow * (uCurl * morphBoost);

  vec3 rel = pos - uHand;
  float d = length(rel) + 0.06;
  if (uPull > 0.001) {
    // accretion swirl around the vertical axis + modest extra gravity
    vec3 tang = cross(vec3(0.0, 1.0, 0.0), rel);
    acc += tang * (uSwirl * uPull / (0.55 + d * 0.32));
    acc -= rel / d * (uPull * 3.2 / (0.35 + d * d * 0.30));
  }
  if (uPush > 0.001) {
    float fall = smoothstep(5.2, 0.5, d);
    acc += rel / d * (uPush * (6.0 * fall + 2.0));
  }
  if (uShockStr > 0.0001) {
    vec3 sr = pos - uShockC;
    float sdist = length(sr) + 0.05;
    float sb = (sdist - uShockR) / uShockW;
    float band = exp(-sb * sb);
    acc += sr / sdist * (uShockStr * band);
  }

  vel += acc * uDt;
  vel *= exp(-uDamp * uDt);
  float sp = length(vel);
  if (sp > 46.0) vel *= 46.0 / sp;
  o = vec4(vel, 1.0);
}`;

export const PF_SIM_POS_FS = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uPos;
uniform sampler2D uVel;
uniform float uDt;
out vec4 o;
void main() {
  ivec2 cell = ivec2(gl_FragCoord.xy);
  vec3 pos = texelFetch(uPos, cell, 0).xyz;
  vec3 vel = texelFetch(uVel, cell, 0).xyz;
  vec3 np = pos + vel * uDt;
  float r = length(np);
  if (r > 14.0) np *= 14.0 / r;
  o = vec4(np, 1.0);
}`;

export const PF_COPY_FS = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uSrc;
out vec4 o;
void main() {
  o = texelFetch(uSrc, ivec2(gl_FragCoord.xy), 0);
}`;

export const PF_METRICS_FS = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uPos;
uniform sampler2D uVel;
uniform ivec2 uSim;
uniform vec3 uHand;
out vec4 o;
void main() {
  float ke = 0.0;
  float dist = 0.0;
  int n = 0;
  for (int y = 0; y < uSim.y; y += 2) {
    for (int x = 0; x < uSim.x; x += 2) {
      vec3 p = texelFetch(uPos, ivec2(x, y), 0).xyz;
      vec3 v = texelFetch(uVel, ivec2(x, y), 0).xyz;
      dist += distance(p, uHand);
      ke += dot(v, v);
      n++;
    }
  }
  float inv = 1.0 / float(max(n, 1));
  float meanD = dist * inv;
  float v = clamp(meanD / 10.0, 0.0, 1.0);
  float hi = floor(v * 255.0);
  float lo = v * 255.0 - hi;
  o = vec4(hi / 255.0, lo, clamp(ke * inv * 0.030, 0.0, 1.0), 1.0);
}`;

export const PF_BACKDROP_FS = `#version 300 es
precision highp float;
uniform vec2 uRes;
uniform float uTime;
uniform vec3 uTintA;
uniform vec3 uTintB;
uniform float uReveal;
uniform float uAlert;
in vec2 vUV;
out vec4 o;
float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float vnoise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
float fbm2(vec2 p) {
  float s = 0.0;
  float a = 0.5;
  for (int i = 0; i < 3; i++) {
    s += a * vnoise2(p);
    p = p * 2.07 + vec2(13.1, 7.7);
    a *= 0.5;
  }
  return s;
}
void main() {
  float aspect = uRes.x / max(uRes.y, 1.0);
  vec2 p = (vUV - 0.5) * vec2(aspect, 1.0) * 2.0;
  float t = uTime * 0.016;
  float n1 = fbm2(p * 1.25 + vec2(t, -t * 0.55) + 2.0);
  float n2 = fbm2(p * 2.4 - vec2(t * 0.8, t * 0.35) + 9.0);
  float cloud = smoothstep(0.44, 0.92, n1 * 0.78 + n2 * 0.42);
  vec3 neb = mix(uTintA, uTintB, clamp(n2 * 1.4, 0.0, 1.0)) * cloud * 0.10;
  float rad = length(vUV - 0.5) * 1.55;
  neb *= smoothstep(1.0, 0.12, rad);
  vec3 alertGlow = mix(vec3(0.024, 0.003, 0.006), vec3(0.006, 0.0, 0.002), rad) * uAlert;
  vec3 col = vec3(0.0025, 0.005, 0.012) + neb + alertGlow;
  o = vec4(col * uReveal, 1.0);
}`;

export const PF_STAR_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aCol;
layout(location = 2) in vec3 aParam;
uniform mat4 uViewProj;
uniform mat4 uStarModel;
uniform float uTime;
uniform float uPixelScale;
out vec3 vCol;
out float vAlpha;
void main() {
  gl_Position = uViewProj * uStarModel * vec4(aPos, 1.0);
  float tw = 0.62 + 0.38 * sin(uTime * (0.5 + aParam.z * 1.8) + aParam.z * 37.0);
  vCol = aCol;
  vAlpha = aParam.x * tw;
  gl_PointSize = aParam.y * uPixelScale;
}`;

export const PF_STAR_FS = `#version 300 es
precision highp float;
in vec3 vCol;
in float vAlpha;
out vec4 o;
void main() {
  vec2 d = gl_PointCoord - 0.5;
  float r = length(d) * 2.0;
  if (r > 1.0) discard;
  float a = exp(-r * r * 4.5) * smoothstep(1.0, 0.45, r);
  o = vec4(vCol * a * vAlpha, 1.0);
}`;

export const PF_PARTICLE_VS = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D uPos;
uniform sampler2D uVel;
uniform sampler2D uSeed;
uniform sampler2D uColFrom;
uniform sampler2D uColTo;
uniform mat4 uViewProj;
uniform mat4 uModel;
uniform vec2 uSim;
uniform vec2 uRes;
uniform float uTime;
uniform float uMorph;
uniform float uFocal;
uniform float uSizeWorld;
uniform float uBright;
uniform float uHeat;
uniform float uPull;
out vec2 vUV;
out vec3 vColor;
out float vAlpha;
out float vCore;

void main() {
  int idx = gl_VertexID / 6;
  int corner = gl_VertexID - idx * 6;
  int gw = int(uSim.x);
  ivec2 cell = ivec2(idx - (idx / gw) * gw, idx / gw);

  vec4 sd = texelFetch(uSeed, cell, 0);
  vec3 pos = texelFetch(uPos, cell, 0).xyz;
  vec3 vel = texelFetch(uVel, cell, 0).xyz;

  float delay = sd.w * 0.32;
  float mt = clamp((uMorph - delay) / 0.68, 0.0, 1.0);
  mt = mt * mt * (3.0 - 2.0 * mt);
  vec4 cf = texelFetch(uColFrom, cell, 0);
  vec4 ct = texelFetch(uColTo, cell, 0);
  vec4 cc = mix(cf, ct, mt);

  vec4 clip1 = uViewProj * (uModel * vec4(pos, 1.0));
  vec4 clip2 = uViewProj * (uModel * vec4(pos + vel * 0.055, 1.0));
  float w1 = max(clip1.w, 0.35);
  float w2 = max(clip2.w, 0.35);
  vec2 dpx = (clip2.xy / w2 - clip1.xy / w1) * uRes * 0.5;
  float spx = length(dpx);
  vec2 dir = spx > 0.01 ? dpx / spx : vec2(1.0, 0.0);
  vec2 nrm = vec2(-dir.y, dir.x);

  float persp = uFocal / w1;
  float sizePx = clamp(uSizeWorld * cc.a * (0.55 + sd.w * 0.95) * persp, 1.1, 64.0);
  float stretch = 1.0 + min(spx * 0.80, 3.2);

  float px = (corner == 0 || corner == 2 || corner == 5) ? -1.0 : 1.0;
  float py = (corner == 0 || corner == 1 || corner == 4) ? -1.0 : 1.0;
  vec2 quad = dir * (px * sizePx * stretch) + nrm * (py * sizePx);
  clip1.xy += quad * 2.0 / uRes * clip1.w;
  gl_Position = clip1;

  vUV = vec2(px, py);
  vec3 baseCol = mix(cc.rgb, vec3(1.0, 0.72, 0.42), clamp(uPull * 0.5 * (0.4 + 0.6 * sd.z), 0.0, 0.56));
  vColor = baseCol * (0.86 + 0.28 * sd.y);
  float tw = 0.74 + 0.26 * sin(uTime * (1.3 + sd.x * 2.4) + sd.y * 31.0);
  vAlpha = (0.55 + sd.z * 0.85) * (0.58 + 0.55 * cc.a) * tw * uBright;
  vCore = clamp(spx * 0.004 + uHeat * 0.75, 0.0, 1.0);
}`;

export const PF_PARTICLE_FS = `#version 300 es
precision highp float;
in vec2 vUV;
in vec3 vColor;
in float vAlpha;
in float vCore;
out vec4 o;
void main() {
  float r2 = dot(vUV, vUV);
  if (r2 > 1.0) discard;
  float r = sqrt(r2);
  float win = smoothstep(1.0, 0.55, r);
  float core = exp(-r2 * 7.0);
  float halo = exp(-r2 * 2.2) * 0.30;
  vec3 col = vColor * (core + halo) + vec3(1.0, 0.93, 0.84) * (core * core * (0.26 + vCore * 1.05));
  o = vec4(col * win * vAlpha, 1.0);
}`;

const QUAD_CORNERS = `
  int c = gl_VertexID % 6;
  float qx = (c == 0 || c == 2 || c == 5) ? -1.0 : 1.0;
  float qy = (c == 0 || c == 1 || c == 4) ? -1.0 : 1.0;
`;

export const PF_CORE_VS = `#version 300 es
precision highp float;
uniform mat4 uViewProj;
uniform vec3 uCenter;
uniform float uHalf;
out vec2 vUV;
void main() {
${QUAD_CORNERS}
  vec3 wp = uCenter + vec3(qx, qy, 0.0) * uHalf;
  gl_Position = uViewProj * vec4(wp, 1.0);
  vUV = vec2(qx, qy);
}`;

export const PF_CORE_FS = `#version 300 es
precision highp float;
uniform float uTime;
uniform float uIntensity;
uniform vec3 uTint;
uniform vec3 uHot;
in vec2 vUV;
out vec4 o;
void main() {
  float r = length(vUV);
  if (r > 1.0) discard;
  float win = smoothstep(1.0, 0.42, r);
  float core = exp(-r * r * 30.0) * 1.7 + exp(-r * r * 7.0) * 0.36;
  vec2 dp = vec2(vUV.x, vUV.y * 2.4);
  float dr = length(dp);
  float da = atan(dp.y, dp.x);
  float sw = 0.5 + 0.5 * sin(da * 3.0 + uTime * 1.7 + sin(da * 2.0 - uTime * 0.8) * 1.5);
  float x1 = (dr - (0.44 + 0.03 * sw)) / 0.06;
  float ring = exp(-x1 * x1) * (0.3 + 0.7 * sw);
  float x2 = (dr - 0.58) / 0.10;
  float ring2 = exp(-x2 * x2) * 0.22;
  vec3 col = uHot * (core * 1.5) + mix(uTint, uHot, 0.4) * (ring * 1.05 + ring2) * 0.9;
  float breathe = 0.84 + 0.16 * sin(uTime * 4.4);
  o = vec4(col * win * uIntensity * breathe, 1.0);
}`;

export const PF_SHOCK_VS = `#version 300 es
precision highp float;
uniform mat4 uViewProj;
uniform vec3 uCenter;
uniform float uHalf;
out vec2 vUV;
void main() {
${QUAD_CORNERS}
  vec3 wp = uCenter + vec3(qx, qy, 0.0) * uHalf;
  gl_Position = uViewProj * vec4(wp, 1.0);
  vUV = vec2(qx, qy);
}`;

export const PF_SHOCK_FS = `#version 300 es
precision highp float;
uniform vec3 uTint;
uniform vec3 uHot;
uniform float uIntensity;
in vec2 vUV;
out vec4 o;
void main() {
  float r = length(vUV);
  if (r > 1.0) discard;
  float x = (r - 0.62) / 0.026;
  float ring = exp(-x * x);
  float x2 = (r - 0.62) / 0.11;
  float haze = exp(-x2 * x2) * 0.15;
  float win = smoothstep(1.0, 0.85, r);
  o = vec4(mix(uTint, uHot, 0.45) * (ring + haze) * uIntensity * win, 1.0);
}`;

export const PF_POST_BRIGHT_FS = `#version 300 es
precision highp float;
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform float uThreshold;
uniform float uKnee;
in vec2 vUV;
out vec4 o;
vec3 tap(vec2 uv) {
  return texture(uTex, uv).rgb;
}
void main() {
  vec3 c = tap(vUV + uTexel * vec2(-1.0, -1.0))
         + tap(vUV + uTexel * vec2(1.0, -1.0))
         + tap(vUV + uTexel * vec2(-1.0, 1.0))
         + tap(vUV + uTexel * vec2(1.0, 1.0));
  c *= 0.25;
  c = min(c, vec3(24.0));
  if (uThreshold >= 0.0) {
    float br = max(c.r, max(c.g, c.b));
    float soft = clamp(br - uThreshold + uKnee, 0.0, 2.0 * uKnee);
    soft = soft * soft / (4.0 * uKnee + 0.0001);
    float contrib = max(soft, br - uThreshold) / max(br, 0.0001);
    c *= contrib;
  }
  o = vec4(c, 1.0);
}`;

export const PF_POST_UP_FS = `#version 300 es
precision highp float;
uniform sampler2D uTex;
uniform vec2 uTexel;
in vec2 vUV;
out vec4 o;
void main() {
  vec3 c = texture(uTex, vUV).rgb * 4.0;
  c += texture(uTex, vUV + vec2(uTexel.x, 0.0)).rgb * 2.0;
  c += texture(uTex, vUV - vec2(uTexel.x, 0.0)).rgb * 2.0;
  c += texture(uTex, vUV + vec2(0.0, uTexel.y)).rgb * 2.0;
  c += texture(uTex, vUV - vec2(0.0, uTexel.y)).rgb * 2.0;
  c += texture(uTex, vUV + uTexel).rgb;
  c += texture(uTex, vUV - uTexel).rgb;
  c += texture(uTex, vUV + vec2(uTexel.x, -uTexel.y)).rgb;
  c += texture(uTex, vUV + vec2(-uTexel.x, uTexel.y)).rgb;
  o = vec4(c / 16.0, 1.0);
}`;

export const PF_STREAK_FS = `#version 300 es
precision highp float;
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform float uSpread;
uniform float uAtten;
in vec2 vUV;
out vec4 o;
void main() {
  vec3 sum = vec3(0.0);
  float wsum = 0.0;
  for (int i = -6; i <= 6; i++) {
    float fi = float(i);
    float wgt = exp(-fi * fi * uAtten * 0.16);
    sum += texture(uTex, vUV + vec2(uTexel.x * fi * uSpread, 0.0)).rgb * wgt;
    wsum += wgt;
  }
  o = vec4(sum / max(wsum, 0.0001), 1.0);
}`;

export const PF_COMPOSITE_FS = `#version 300 es
precision highp float;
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
uniform float uFlash;
uniform float uAlert;
uniform vec3 uTint;
uniform vec3 uFlashCol;
in vec2 vUV;
out vec4 o;
${NOISE}
vec3 aces(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}
void main() {
  vec2 uv = vUV;
  vec2 cc = uv - 0.5;
  float k = dot(cc, cc);
  vec2 base = 0.5 + cc * (1.0 + 0.018 * k);
  vec2 caOff = cc * (0.0022 + 0.011 * k) * uCA;
  vec3 scene = vec3(
    texture(uScene, base + caOff).r,
    texture(uScene, base).g,
    texture(uScene, base - caOff).b
  );
  vec3 bloom = vec3(
    texture(uBloom, base + caOff).r,
    texture(uBloom, base).g,
    texture(uBloom, base - caOff).b
  );
  vec3 streak = min(texture(uStreak, base).rgb, vec3(1.8));
  bloom = min(bloom, vec3(2.2));
  vec3 col = scene + bloom * uBloomI + streak * uTint * uStreakI;

  float rad = length(cc) * 1.25;
  col *= 1.0 - uVignette * smoothstep(0.32, 0.86, rad);
  col *= uExposure * (1.0 + uFlash * 0.34);
  col += uFlashCol * (uFlash * 0.11 * smoothstep(0.95, 0.05, length(cc) * 1.9));
  col += vec3(0.030, 0.004, 0.007) * uAlert * smoothstep(0.35, 0.98, rad);
  col *= 1.0 - 0.42 * uAlert * smoothstep(0.18, 0.9, rad);

  vec3 c = aces(col * 0.95);
  c = pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
  float lum = dot(c, vec3(0.299, 0.587, 0.114));
  c = mix(c, c * vec3(0.90, 1.0, 1.12), 0.30 * (1.0 - smoothstep(0.0, 0.42, lum)));
  c = mix(c, c * vec3(1.06, 1.0, 0.95), 0.32 * smoothstep(0.52, 1.0, lum));
  c = mix(c, c * c * (3.0 - 2.0 * c), 0.22);
  float gr = hash12(floor(uv * uRes) + fract(uTime) * 61.0) - 0.5;
  c += gr * uGrain * 0.045 * smoothstep(0.02, 0.15, lum);
  o = vec4(c, 1.0);
}`;
