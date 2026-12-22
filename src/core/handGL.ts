import { GESTURE_META, type HandFrame, type TrackedHand } from '../types/hand';
import { getHandCloud, computeHandPose, HAND_BONE_COUNT } from './handModel';

/**
 * WebGL2 renderer for the skinned particle hand.
 *
 * Pipeline:
 *   1. Vertex-skin the canonical surface point cloud on the GPU (16 bone matrices per hand).
 *   2. Shade each point with diffuse + rim light + depth cue and splat it as a soft additive dot.
 *   3. HDR bloom (threshold -> separable gaussian at half res, two widening rounds).
 *   4. Filmic tonemap composite onto an opaque black canvas blended with `mix-blend-mode: screen`.
 */

const POINT_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aBones;
layout(location = 3) in float aWeight;
layout(location = 4) in vec3 aRand;

uniform mat4 uBones[${HAND_BONE_COUNT}];
uniform vec2 uViewport;
uniform float uMirror;
uniform float uTime;
uniform float uPointSize;
uniform float uHandPx;
uniform float uSweepY;
uniform float uPass;
uniform vec3 uPalmCenter;
uniform vec3 uColor;
uniform vec3 uColorDeep;
uniform vec3 uColorHot;

out vec3 vColor;
out float vAlpha;

void main() {
  vec3 p = vec3(aPos.x * uMirror, aPos.y, aPos.z);
  vec3 n = vec3(aNormal.x * uMirror, aNormal.y, aNormal.z);

  int ba = int(aBones.x + 0.5);
  int bb = int(aBones.y + 0.5);
  mat4 M = uBones[ba] * aWeight + uBones[bb] * (1.0 - aWeight);
  vec4 wp = M * vec4(p, 1.0);
  vec3 wn = normalize(mat3(M) * n);

  float ph = aRand.y;
  // Microscopic breathing along the surface normal keeps the form alive without blurring it
  float wave = sin(uTime * 1.7 + p.y * 16.0 + ph * 6.2831) * 0.5 + 0.5;
  wp.xyz += wn * ((wave - 0.5) * 0.0035 * uHandPx);

  vec2 ndc = vec2(wp.x / uViewport.x, wp.y / uViewport.y) * 2.0 - 1.0;
  gl_Position = vec4(ndc, 0.0, 1.0);

  float depth = clamp((wp.z - uPalmCenter.z) / max(1.0, uHandPx * 0.22), -1.0, 1.0);
  vec3 L = normalize(vec3(-0.42, 0.55, 0.78));
  float diff = max(dot(wn, L), 0.0);
  float rim = pow(1.0 - abs(wn.z), 2.1);
  float core = clamp(wn.z, 0.0, 1.0);

  float pulse = 0.92 + 0.08 * sin(uTime * 2.3 + ph * 19.0);
  float glint = step(0.985, fract(aRand.z * 7.131 + aRand.x * 3.71 + 0.11));
  // Slow holographic sweep band rising through the hand
  float sweep = exp(-pow((wp.y - uSweepY) / max(1.0, uHandPx * 0.16), 2.0));

  float size;
  if (uPass > 0.5) {
    // Soft volumetric veil: a sparse subset of points rendered as wide, faint splats
    float keep = step(0.78, aRand.x);
    float veil = (0.045 + 0.04 * rim + 0.03 * sweep) * keep * (0.7 + 0.6 * aRand.z);
    vAlpha = veil * pulse;
    vColor = mix(uColorDeep, uColor, 0.42 + 0.38 * rim);
    size = uPointSize * 4.6 * (0.8 + 0.45 * aRand.x);
  } else {
    float bright = 0.18 + 0.48 * diff + 0.62 * rim + 0.16 * core;
    bright *= mix(0.76, 1.18, depth * 0.5 + 0.5);
    bright *= pulse * (0.74 + 0.52 * aRand.z) * (1.0 + 0.6 * sweep);
    bright += glint * 0.6;
    vAlpha = bright;

    vec3 body = mix(uColorDeep, uColor, clamp(0.42 + 0.55 * diff + 0.35 * rim + 0.22 * depth, 0.0, 1.0));
    vColor = mix(body, uColorHot, clamp(rim * 0.55 + glint * 0.9, 0.0, 1.0));

    size = uPointSize * (0.68 + 0.62 * aRand.x);
    size *= mix(0.84, 1.16, depth * 0.5 + 0.5);
    size *= 1.0 + 0.32 * rim;
  }
  gl_PointSize = clamp(size, 1.0, 24.0);
}
`;

const POINT_FS = `#version 300 es
precision highp float;

in vec3 vColor;
in float vAlpha;
out vec4 outColor;

void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  // Tight splat: crisp core + thin halo keeps the silhouette readable instead of blooming
  float halo = max(exp(-r2 * 5.2) - 0.0055, 0.0);
  float core = exp(-r2 * 15.0);
  float a = halo * 0.56 + core * 0.62;
  outColor = vec4(vColor * vAlpha * a, 1.0);
}
`;

const FULLSCREEN_VS = `#version 300 es
precision highp float;
out vec2 vUv;
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  vUv = p;
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
`;

const BLUR_FS = `#version 300 es
precision highp float;
uniform sampler2D uTex;
uniform vec2 uTexel;
uniform vec2 uDir;
uniform float uThreshold;
in vec2 vUv;
out vec4 outColor;

void main() {
  vec3 sum = vec3(0.0);
  float wsum = 0.0;
  for (int i = -4; i <= 4; i++) {
    float fi = float(i);
    float w = exp(-fi * fi * 0.21);
    vec3 c = texture(uTex, vUv + uDir * uTexel * fi * 1.75).rgb;
    float lum = max(c.r, max(c.g, c.b));
    float k = uThreshold > 0.0 ? smoothstep(uThreshold, uThreshold + 0.45, lum) : 1.0;
    sum += c * k * w;
    wsum += w;
  }
  outColor = vec4(sum / wsum, 1.0);
}
`;

const COMPOSITE_FS = `#version 300 es
precision highp float;
uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform float uBloomStrength;
uniform float uExposure;
in vec2 vUv;
out vec4 outColor;

void main() {
  vec3 scene = texture(uScene, vUv).rgb;
  vec3 bloom = texture(uBloom, vUv).rgb;
  vec3 c = (scene + bloom * uBloomStrength) * uExposure;
  c = 1.0 - exp(-c);
  // gentle contrast shoulder so dense highlights keep hue instead of clipping to flat white
  c = mix(c, c * c * (3.0 - 2.0 * c), 0.18);
  outColor = vec4(c, 1.0);
}
`;

function compileProgram(
  gl: WebGL2RenderingContext,
  vsSrc: string,
  fsSrc: string
): WebGLProgram | null {
  const vs = gl.createShader(gl.VERTEX_SHADER);
  const fs = gl.createShader(gl.FRAGMENT_SHADER);
  if (!vs || !fs) return null;
  gl.shaderSource(vs, vsSrc);
  gl.compileShader(vs);
  gl.shaderSource(fs, fsSrc);
  gl.compileShader(fs);
  if (!gl.getShaderParameter(vs, gl.COMPILE_STATUS)) {
    console.error('[handGL] vertex shader error:', gl.getShaderInfoLog(vs));
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return null;
  }
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS)) {
    console.error('[handGL] fragment shader error:', gl.getShaderInfoLog(fs));
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return null;
  }
  const prog = gl.createProgram();
  if (!prog) return null;
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    console.error('[handGL] link error:', gl.getProgramInfoLog(prog));
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

interface RenderTarget {
  fbo: WebGLFramebuffer;
  tex: WebGLTexture;
  w: number;
  h: number;
}

function parseHex(hex: string): [number, number, number] {
  const clean = hex.replace('#', '');
  const full = clean.length === 3 ? clean.replace(/./g, (c) => c + c) : clean;
  const n = parseInt(full, 16) || 0;
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

export class HandPointRenderer {
  private canvas: HTMLCanvasElement;
  private gl: WebGL2RenderingContext | null = null;

  private pointProg: WebGLProgram | null = null;
  private blurProg: WebGLProgram | null = null;
  private compositeProg: WebGLProgram | null = null;

  private cloudVao: WebGLVertexArrayObject | null = null;
  private cloudCount = 0;
  private emptyVao: WebGLVertexArrayObject | null = null;

  private sceneRT: RenderTarget | null = null;
  private bloomA: RenderTarget | null = null;
  private bloomB: RenderTarget | null = null;
  private useFloat = false;

  private cssW = 1;
  private cssH = 1;
  private dpr = 1;

  // Cached uniform locations
  private uPoint: Record<string, WebGLUniformLocation | null> = {};
  private uBlur: Record<string, WebGLUniformLocation | null> = {};
  private uComp: Record<string, WebGLUniformLocation | null> = {};

  private lastColorKey = '';
  private lastTimestamp = 0;
  private colorLinear: [number, number, number] = [0, 0.9, 1];
  private colorDeep: [number, number, number] = [0, 0.45, 0.95];
  private colorHot: [number, number, number] = [1, 1, 1];

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      alpha: false,
      antialias: false,
      premultipliedAlpha: false,
      preserveDrawingBuffer: false,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      console.warn('[handGL] WebGL2 unavailable — particle hand disabled');
      return;
    }
    this.gl = gl;
    this.initResources();
  }

  private initResources(): void {
    const gl = this.gl;
    if (!gl) return;
    this.pointProg = compileProgram(gl, POINT_VS, POINT_FS);
    this.blurProg = compileProgram(gl, FULLSCREEN_VS, BLUR_FS);
    this.compositeProg = compileProgram(gl, FULLSCREEN_VS, COMPOSITE_FS);
    if (!this.pointProg || !this.blurProg || !this.compositeProg) return;

    const names = [
      'uBones', 'uViewport', 'uMirror', 'uTime', 'uPointSize', 'uHandPx', 'uSweepY',
      'uPass', 'uPalmCenter', 'uColor', 'uColorDeep', 'uColorHot',
    ];
    for (const n of names) this.uPoint[n] = gl.getUniformLocation(this.pointProg, n);
    for (const n of ['uTex', 'uTexel', 'uDir', 'uThreshold']) {
      this.uBlur[n] = gl.getUniformLocation(this.blurProg, n);
    }
    for (const n of ['uScene', 'uBloom', 'uBloomStrength', 'uExposure']) {
      this.uComp[n] = gl.getUniformLocation(this.compositeProg, n);
    }

    this.emptyVao = gl.createVertexArray();

    // Build canonical hand cloud (lazy on first use is also fine; do it here once)
    const cloud = getHandCloud();
    this.cloudCount = cloud.count;
    const vao = gl.createVertexArray();
    const vbo = gl.createBuffer();
    if (!vao || !vbo) return;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);

    const strideFloats = 12;
    const total = cloud.count * strideFloats;
    const interleaved = new Float32Array(total);
    for (let i = 0; i < cloud.count; i++) {
      const o = i * strideFloats;
      interleaved[o] = cloud.position[i * 3];
      interleaved[o + 1] = cloud.position[i * 3 + 1];
      interleaved[o + 2] = cloud.position[i * 3 + 2];
      interleaved[o + 3] = cloud.normal[i * 3];
      interleaved[o + 4] = cloud.normal[i * 3 + 1];
      interleaved[o + 5] = cloud.normal[i * 3 + 2];
      interleaved[o + 6] = cloud.bones[i * 2];
      interleaved[o + 7] = cloud.bones[i * 2 + 1];
      interleaved[o + 8] = cloud.weight[i];
      interleaved[o + 9] = cloud.rand[i * 3];
      interleaved[o + 10] = cloud.rand[i * 3 + 1];
      interleaved[o + 11] = cloud.rand[i * 3 + 2];
    }
    gl.bufferData(gl.ARRAY_BUFFER, interleaved, gl.STATIC_DRAW);

    const stride = strideFloats * 4;
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, stride, 24);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 1, gl.FLOAT, false, stride, 32);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 3, gl.FLOAT, false, stride, 36);
    gl.bindVertexArray(null);

    this.cloudVao = vao;
    this.useFloat = !!gl.getExtension('EXT_color_buffer_float');
  }

  public resize(cssW: number, cssH: number): void {
    if (!this.gl) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const bw = Math.max(1, Math.round(cssW * dpr));
    const bh = Math.max(1, Math.round(cssH * dpr));
    this.cssW = cssW;
    this.cssH = cssH;
    this.dpr = dpr;
    if (this.canvas.width === bw && this.canvas.height === bh && this.sceneRT) return;
    this.canvas.width = bw;
    this.canvas.height = bh;
    this.setupTargets(bw, bh);
  }

  private createTarget(w: number, h: number): RenderTarget | null {
    const gl = this.gl;
    if (!gl) return null;
    const tex = gl.createTexture();
    const fbo = gl.createFramebuffer();
    if (!tex || !fbo) return null;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    if (this.useFloat) {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
    } else {
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    }
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      // Retry once with LDR if HDR attachments are unsupported
      if (this.useFloat) {
        this.useFloat = false;
        gl.deleteFramebuffer(fbo);
        gl.deleteTexture(tex);
        return this.createTarget(w, h);
      }
      gl.deleteFramebuffer(fbo);
      gl.deleteTexture(tex);
      return null;
    }
    return { fbo, tex, w, h };
  }

  private destroyTarget(rt: RenderTarget | null): void {
    if (!rt || !this.gl) return;
    this.gl.deleteFramebuffer(rt.fbo);
    this.gl.deleteTexture(rt.tex);
  }

  private setupTargets(bw: number, bh: number): void {
    const gl = this.gl;
    if (!gl) return;
    this.destroyTarget(this.sceneRT);
    this.destroyTarget(this.bloomA);
    this.destroyTarget(this.bloomB);
    const hw = Math.max(1, Math.round(bw / 2));
    const hh = Math.max(1, Math.round(bh / 2));
    this.sceneRT = this.createTarget(bw, bh);
    this.bloomA = this.createTarget(hw, hh);
    this.bloomB = this.createTarget(hw, hh);
  }

  public clear(): void {
    const gl = this.gl;
    if (!gl) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.disable(gl.BLEND);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
  }

  private runBlur(
    src: RenderTarget,
    dst: RenderTarget,
    dirX: number,
    dirY: number,
    threshold: number
  ): void {
    const gl = this.gl;
    if (!gl || !this.blurProg) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, dst.fbo);
    gl.viewport(0, 0, dst.w, dst.h);
    gl.useProgram(this.blurProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, src.tex);
    gl.uniform1i(this.uBlur.uTex, 0);
    gl.uniform2f(this.uBlur.uTexel, 1 / src.w, 1 / src.h);
    gl.uniform2f(this.uBlur.uDir, dirX, dirY);
    gl.uniform1f(this.uBlur.uThreshold, threshold);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  public render(frame: HandFrame): void {
    const gl = this.gl;
    if (
      !gl || !this.pointProg || !this.cloudVao || !this.sceneRT || !this.bloomA || !this.bloomB
    ) {
      return;
    }

    const hands = frame.hands;
    if (hands.length === 0) {
      this.clear();
      return;
    }

    const bw = this.canvas.width;
    const bh = this.canvas.height;
    const time = frame.timestamp * 0.001;
    this.lastTimestamp = time;

    // ---- Pass 1: additive point splats into HDR scene target ----
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneRT.fbo);
    gl.viewport(0, 0, bw, bh);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendEquation(gl.FUNC_ADD);
    gl.blendFunc(gl.ONE, gl.ONE);

    gl.useProgram(this.pointProg);
    gl.bindVertexArray(this.cloudVao);
    gl.uniform2f(this.uPoint.uViewport, this.cssW, this.cssH);
    gl.uniform1f(this.uPoint.uTime, time);

    for (const hand of hands) {
      this.drawHand(hand);
    }

    gl.disable(gl.BLEND);
    gl.bindVertexArray(null);

    // ---- Pass 2: bloom (half resolution, two widening rounds) ----
    this.runBlur(this.sceneRT, this.bloomA, 1, 0, 0.42);
    this.runBlur(this.bloomA, this.bloomB, 0, 1, 0);
    this.runBlur(this.bloomB, this.bloomA, 1, 0, 0);
    this.runBlur(this.bloomA, this.bloomB, 0, 1, 0);

    // ---- Pass 3: composite to canvas ----
    if (!this.compositeProg) return;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, bw, bh);
    gl.useProgram(this.compositeProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.sceneRT.tex);
    gl.uniform1i(this.uComp.uScene, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.bloomB.tex);
    gl.uniform1i(this.uComp.uBloom, 1);
    gl.uniform1f(this.uComp.uBloomStrength, 0.78);
    gl.uniform1f(this.uComp.uExposure, 1.36);
    gl.bindVertexArray(this.emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindVertexArray(null);
  }

  private drawHand(hand: TrackedHand): void {
    const gl = this.gl;
    if (!gl) return;

    const pose = computeHandPose(hand.landmarks, this.cssW, this.cssH);

    if (hand.gesture) {
      const hex = gestureColor(hand.gesture);
      if (hex !== this.lastColorKey) {
        this.lastColorKey = hex;
        const [r, g, b] = parseHex(hex);
        this.colorLinear = [r, g, b];
        this.colorDeep = [r * 0.25, g * 0.5, Math.min(1, b * 0.95 + 0.06)];
        this.colorHot = [
          r + (1 - r) * 0.75,
          g + (1 - g) * 0.75,
          b + (1 - b) * 0.75,
        ];
      }
    }

    const scaleDpr = this.dpr;
    const pointPx =
      2.45 *
      Math.max(0.68, Math.min(1.9, pose.palmScale / 280)) *
      scaleDpr;

    gl.uniformMatrix4fv(this.uPoint.uBones, false, pose.matrices);
    gl.uniform1f(this.uPoint.uMirror, pose.mirror);
    gl.uniform1f(this.uPoint.uPointSize, pointPx * 0.8);
    gl.uniform1f(this.uPoint.uHandPx, pose.palmScale);
    gl.uniform3f(
      this.uPoint.uPalmCenter,
      pose.palmWorld[0],
      pose.palmWorld[1],
      pose.palmWorld[2]
    );
    gl.uniform3f(this.uPoint.uColor, this.colorLinear[0], this.colorLinear[1], this.colorLinear[2]);
    gl.uniform3f(this.uPoint.uColorDeep, this.colorDeep[0], this.colorDeep[1], this.colorDeep[2]);
    gl.uniform3f(this.uPoint.uColorHot, this.colorHot[0], this.colorHot[1], this.colorHot[2]);

    // Rising scan sweep: one pass every 3.8 s from wrist to fingertips
    const sweepPhase = (this.lastTimestamp % 3.8) / 3.8;
    const sweepY = pose.palmWorld[1] + (-0.85 + 2.0 * sweepPhase) * pose.palmScale;
    gl.uniform1f(this.uPoint.uSweepY, sweepY);

    gl.uniform1f(this.uPoint.uPass, 0);
    gl.drawArrays(gl.POINTS, 0, this.cloudCount);
    gl.uniform1f(this.uPoint.uPass, 1);
    gl.drawArrays(gl.POINTS, 0, this.cloudCount);
  }
}

function gestureColor(gesture: TrackedHand['gesture']): string {
  return GESTURE_META[gesture]?.color ?? '#00f0ff';
}
