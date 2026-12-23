import * as THREE from 'three';
import { soundSynth } from '../core/soundSynth';
import type { ExperimentModule, GestureGuideItem, HandFrame, TelemetryItem } from '../types/hand';

interface FormationDef {
  id: string;
  label: string;
  code: string;
}

const FORMATIONS: FormationDef[] = [
  { id: 'galaxy', label: '旋涡星系', code: 'GALAXY' },
  { id: 'sphere', label: '量子星云', code: 'NEBULA' },
  { id: 'torus', label: '拓扑环面', code: 'TORUS' },
  { id: 'helix', label: '双螺旋链', code: 'DNA-HX' },
  { id: 'cube', label: '超立方阵', code: 'LATTICE' },
];

const PARTICLE_COUNT = 3400;

function createGlowTexture(): THREE.CanvasTexture {
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d')!;
  const grad = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0, 'rgba(255, 255, 255, 1)');
  grad.addColorStop(0.24, 'rgba(180, 248, 255, 0.85)');
  grad.addColorStop(0.55, 'rgba(0, 210, 255, 0.28)');
  grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function generateFormationTargets(id: string, count: number): { positions: Float32Array; colors: Float32Array } {
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const color = new THREE.Color();

  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    const t = i / count;
    let x = 0;
    let y = 0;
    let z = 0;

    if (id === 'galaxy') {
      const arms = 4;
      const arm = i % arms;
      const radius = Math.pow(Math.random(), 0.72) * 5.2;
      const spin = radius * 1.45;
      const angle = (arm / arms) * Math.PI * 2 + spin + (Math.random() - 0.5) * 0.45;
      const spread = (Math.random() - 0.5) * (0.28 + radius * 0.1);
      x = Math.cos(angle) * radius;
      z = Math.sin(angle) * radius;
      y = spread * (1.2 - radius * 0.12);
      color.setHSL(0.52 + (radius / 5.2) * 0.22, 0.95, 0.62 - (radius / 5.2) * 0.12);
    } else if (id === 'sphere') {
      const u = Math.random();
      const v = Math.random();
      const theta = u * 2.0 * Math.PI;
      const phi = Math.acos(2.0 * v - 1.0);
      const layer = i % 5 === 0 ? 1.55 : 3.35 + (Math.random() - 0.5) * 0.35;
      x = layer * Math.sin(phi) * Math.cos(theta);
      y = layer * Math.sin(phi) * Math.sin(theta);
      z = layer * Math.cos(phi);
      color.setHSL(i % 5 === 0 ? 0.44 : 0.54 + Math.cos(phi) * 0.08, 0.92, 0.62);
    } else if (id === 'torus') {
      const p = 2;
      const q = 3;
      const u = t * Math.PI * 2 * 18;
      const rMajor = 2.6 + 0.85 * Math.cos(q * u);
      const jitter = 0.28;
      x = rMajor * Math.cos(p * u) + (Math.random() - 0.5) * jitter;
      y = 0.85 * Math.sin(q * u) * 1.7 + (Math.random() - 0.5) * jitter;
      z = rMajor * Math.sin(p * u) + (Math.random() - 0.5) * jitter;
      color.setHSL(0.5 + Math.sin(u) * 0.16, 0.95, 0.6);
    } else if (id === 'helix') {
      const strand = i % 2;
      const h = (t - 0.5) * 7.6;
      const angle = h * 1.65 + strand * Math.PI;
      const isRung = i % 9 === 0;
      const rad = isRung ? (Math.random() - 0.5) * 3.4 : 1.75 + (Math.random() - 0.5) * 0.22;
      x = Math.cos(angle) * rad;
      y = h;
      z = Math.sin(angle) * rad;
      color.setHSL(isRung ? 0.13 : strand === 0 ? 0.52 : 0.78, 0.95, 0.62);
    } else {
      // Tesseract lattice cube
      const side = Math.cbrt(count);
      const step = Math.max(2, Math.floor(side));
      const ix = i % step;
      const iy = Math.floor(i / step) % step;
      const iz = Math.floor(i / (step * step)) % step;
      const span = 4.6;
      x = (ix / (step - 1) - 0.5) * span;
      y = (iy / (step - 1) - 0.5) * span;
      z = (iz / (step - 1) - 0.5) * span;
      const dist = Math.hypot(x, y, z) / 4.2;
      color.setHSL(0.56 - dist * 0.16, 0.9, 0.58);
    }

    positions[i3] = x;
    positions[i3 + 1] = y;
    positions[i3 + 2] = z;

    colors[i3] = color.r;
    colors[i3 + 1] = color.g;
    colors[i3 + 2] = color.b;
  }

  return { positions, colors };
}

export class ParticleFieldModule implements ExperimentModule {
  public readonly id = 'particles-3d';
  public readonly code = 'MOD-02';
  public readonly title = '3D量子粒子';
  public readonly subtitle = '3D PARTICLE FIELD';

  private root: HTMLElement | null = null;
  private dockButtons: HTMLButtonElement[] = [];
  private renderer: THREE.WebGLRenderer | null = null;
  private scene: THREE.Scene | null = null;
  private camera: THREE.PerspectiveCamera | null = null;
  private points: THREE.Points | null = null;
  private pointMat: THREE.PointsMaterial | null = null;
  private halfW = 9.5;
  private halfH = 5.35;
  private maxScale = 2.15;
  private coreMesh: THREE.LineSegments | null = null;
  private fieldHalo: THREE.Mesh | null = null;
  private glowTex: THREE.CanvasTexture | null = null;

  private positions = new Float32Array(PARTICLE_COUNT * 3);
  private velocities = new Float32Array(PARTICLE_COUNT * 3);
  private targetPositions = new Float32Array(PARTICLE_COUNT * 3);
  private targetColors = new Float32Array(PARTICLE_COUNT * 3);
  private colors = new Float32Array(PARTICLE_COUNT * 3);

  private formationIndex = 0;
  private rotX = 0.25;
  private rotY = 0;
  private targetScale = 1;
  private currentScale = 1;
  private prevPinchPos: { x: number; y: number } | null = null;
  private wasFist = false;
  private lastVictorySwitch = 0;
  private fieldStateLabel = 'IDLE ORBIT';

  public mount(container: HTMLElement): void {
    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;

    const stage = document.createElement('div');
    stage.className = 'particle-stage';
    this.root = stage;

    // Three.js WebGL setup (capped pixel ratio for smooth FPS alongside MediaPipe)
    const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: true, powerPreference: 'high-performance' });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.25));
    renderer.setSize(width, height);
    renderer.setClearColor(0x000000, 0);
    stage.appendChild(renderer.domElement);
    this.renderer = renderer;

    const scene = new THREE.Scene();
    this.scene = scene;

    const camera = new THREE.PerspectiveCamera(54, width / Math.max(1, height), 0.1, 100);
    camera.position.set(0, 0.2, 10.5);
    this.camera = camera;

    // Initial formation
    const initial = generateFormationTargets(FORMATIONS[this.formationIndex].id, PARTICLE_COUNT);
    this.targetPositions.set(initial.positions);
    this.targetColors.set(initial.colors);
    this.positions.set(initial.positions);
    this.colors.set(initial.colors);
    this.velocities.fill(0);

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(this.positions, 3));
    geom.setAttribute('color', new THREE.BufferAttribute(this.colors, 3));

    this.glowTex = createGlowTexture();
    const mat = new THREE.PointsMaterial({
      size: 0.19,
      map: this.glowTex,
      vertexColors: true,
      transparent: true,
      opacity: 0.92,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    const points = new THREE.Points(geom, mat);
    scene.add(points);
    this.points = points;
    this.pointMat = mat;

    // Inner holographic wireframe core
    const ico = new THREE.IcosahedronGeometry(1.15, 1);
    const wire = new THREE.WireframeGeometry(ico);
    const wireMat = new THREE.LineBasicMaterial({
      color: 0x00f0ff,
      transparent: true,
      opacity: 0.22,
    });
    const coreMesh = new THREE.LineSegments(wire, wireMat);
    scene.add(coreMesh);
    this.coreMesh = coreMesh;
    ico.dispose();

    // Hand force-field halo ring in 3D space
    const ringGeo = new THREE.RingGeometry(0.45, 0.56, 36);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x00ff9d,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0,
      blending: THREE.AdditiveBlending,
    });
    const halo = new THREE.Mesh(ringGeo, ringMat);
    scene.add(halo);
    this.fieldHalo = halo;

    // Right-side formation selector dock
    const dock = document.createElement('div');
    dock.className = 'particle-dock';
    dock.setAttribute('data-hud-control', 'true');
    dock.innerHTML = `<div class="dock-title">FORMATION // MORPH</div>`;
    const btnGroup = document.createElement('div');
    btnGroup.className = 'dock-btn-group';
    this.dockButtons = FORMATIONS.map((f, idx) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `dock-btn${idx === this.formationIndex ? ' active' : ''}`;
      btn.textContent = `${String(idx + 1).padStart(2, '0')} ${f.label}`;
      btn.addEventListener('click', () => this.selectFormation(idx));
      btnGroup.appendChild(btn);
      return btn;
    });
    dock.appendChild(btnGroup);
    stage.appendChild(dock);

    container.appendChild(stage);
  }

  private selectFormation(idx: number): void {
    this.formationIndex = (idx + FORMATIONS.length) % FORMATIONS.length;
    const def = FORMATIONS[this.formationIndex];
    const generated = generateFormationTargets(def.id, PARTICLE_COUNT);
    this.targetPositions.set(generated.positions);
    this.targetColors.set(generated.colors);
    this.dockButtons.forEach((b, i) => b.classList.toggle('active', i === this.formationIndex));
    soundSynth.playModeSwitch();
  }

  private triggerShockwave(cx: number, cy: number, cz: number): void {
    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const i3 = i * 3;
      const dx = this.positions[i3] - cx;
      const dy = this.positions[i3 + 1] - cy;
      const dz = this.positions[i3 + 2] - cz;
      const d = Math.max(0.25, Math.hypot(dx, dy, dz));
      const impulse = 14 / (0.6 + d * 0.45);
      this.velocities[i3] += (dx / d) * impulse;
      this.velocities[i3 + 1] += (dy / d) * impulse;
      this.velocities[i3 + 2] += (dz / d) * impulse;
    }
    soundSynth.playPulse();
  }

  public update(frame: HandFrame): void {
    if (!this.renderer || !this.scene || !this.camera || !this.points) return;

    const dt = Math.min(0.05, frame.dt);
    const primary = frame.hands[0];

    // Map primary hand screen position [0..1] to 3D scene plane
    let handActive = false;
    let hx = 0;
    let hy = 0;
    let hz = 0;
    let isFist = false;
    let isPinch = false;

    if (primary) {
      handActive = true;
      hx = (primary.palmCenter.x - 0.5) * (this.halfW * 1.1);
      hy = -(primary.palmCenter.y - 0.5) * (this.halfH * 1.27);
      hz = 0;
      isFist = primary.gesture === 'FIST';
      isPinch = primary.isPinching;

      // Victory cycles 3D formation
      if (primary.gesture === 'VICTORY' && frame.timestamp - this.lastVictorySwitch > 1200) {
        this.lastVictorySwitch = frame.timestamp;
        this.selectFormation(this.formationIndex + 1);
      }

      // Direct pinch rotation
      if (isPinch) {
        if (this.prevPinchPos) {
          this.rotY += (primary.cursor.x - this.prevPinchPos.x) * 4.8;
          this.rotX += (primary.cursor.y - this.prevPinchPos.y) * 3.8;
        }
        this.prevPinchPos = { ...primary.cursor };
        this.fieldStateLabel = 'PINCH ROTATE';
      } else {
        this.prevPinchPos = null;
        // Subtle parallax orbit when open palm moves
        const targetRotX = (primary.palmCenter.y - 0.5) * 0.85;
        this.rotX += (targetRotX - this.rotX) * dt * 2.4;
        this.rotY += dt * (isFist ? 0.95 : 0.34);
        this.fieldStateLabel = isFist ? 'SINGULARITY PULL' : 'REPULSOR SWEEP';
      }

      // Releasing a fist triggers supernova expansion
      if (this.wasFist && !isFist) {
        this.triggerShockwave(hx, hy, hz);
      }
      this.wasFist = isFist;
    } else {
      this.prevPinchPos = null;
      this.wasFist = false;
      this.rotY += dt * 0.24;
      this.rotX += (0.22 - this.rotX) * dt * 1.5;
      this.fieldStateLabel = 'AUTO ORBIT';
    }

    // Two-hand pinch/span zoom
    if (frame.hands.length >= 2 && frame.dualHandDistance !== null) {
      this.targetScale = Math.max(0.45, Math.min(this.maxScale, frame.dualHandDistance * 3.2));
      this.fieldStateLabel = 'DUAL-HAND SCALE';
    } else {
      this.targetScale += (1.0 - this.targetScale) * dt * 0.45;
    }
    this.currentScale += (this.targetScale - this.currentScale) * Math.min(1, dt * 6);

    // Update container group transforms
    this.points.rotation.set(this.rotX, this.rotY, 0);
    this.points.scale.setScalar(this.currentScale);
    if (this.coreMesh) {
      this.coreMesh.rotation.set(-this.rotX * 0.8, -this.rotY * 1.3, frame.timestamp * 0.0004);
      const pulse = 1 + Math.sin(frame.timestamp * 0.004) * 0.08 + (isFist ? -0.25 : 0);
      this.coreMesh.scale.setScalar(this.currentScale * pulse);
    }

    // Convert world hand position into points' local space so force aligns visually with hand!
    const localHand = new THREE.Vector3(hx, hy, hz);
    if (handActive) {
      this.points.updateMatrixWorld();
      this.points.worldToLocal(localHand);
    }

    // Update 3D hand halo indicator
    if (this.fieldHalo) {
      const mat = this.fieldHalo.material as THREE.MeshBasicMaterial;
      if (handActive) {
        this.fieldHalo.position.set(hx, hy, 0.4);
        this.fieldHalo.scale.setScalar(isFist ? 0.65 : isPinch ? 0.85 : 1.35);
        mat.color.setHex(isFist ? 0xff3366 : isPinch ? 0x00ff9d : 0x00f0ff);
        mat.opacity = 0.65;
      } else {
        mat.opacity = 0;
      }
    }

    // Particle physics integration
    const posAttr = this.points.geometry.getAttribute('position') as THREE.BufferAttribute;
    const colAttr = this.points.geometry.getAttribute('color') as THREE.BufferAttribute;
    const springK = isFist ? 1.4 : 4.6;
    const damping = Math.pow(0.075, dt);

    for (let i = 0; i < PARTICLE_COUNT; i++) {
      const i3 = i * 3;
      const px = this.positions[i3];
      const py = this.positions[i3 + 1];
      const pz = this.positions[i3 + 2];

      // Spring force back toward current formation target
      let ax = (this.targetPositions[i3] - px) * springK;
      let ay = (this.targetPositions[i3 + 1] - py) * springK;
      let az = (this.targetPositions[i3 + 2] - pz) * springK;

      if (handActive && !isPinch) {
        const dx = px - localHand.x;
        const dy = py - localHand.y;
        const dz = pz - localHand.z;
        const distSq = dx * dx + dy * dy + dz * dz + 0.12;
        const dist = Math.sqrt(distSq);

        if (isFist) {
          // Singularity gravitational pull + tangential vortex swirl
          const pull = 26 / (0.8 + dist * 0.55);
          ax -= (dx / dist) * pull + (-dy / dist) * 5.2;
          ay -= (dy / dist) * pull + (dx / dist) * 5.2;
          az -= (dz / dist) * pull;
        } else if (dist < 2.8) {
          // Open palm repulsor wave
          const push = (2.8 - dist) * 11.5;
          ax += (dx / dist) * push;
          ay += (dy / dist) * push;
          az += (dz / dist) * push * 0.6;
        }
      }

      this.velocities[i3] = (this.velocities[i3] + ax * dt) * damping;
      this.velocities[i3 + 1] = (this.velocities[i3 + 1] + ay * dt) * damping;
      this.velocities[i3 + 2] = (this.velocities[i3 + 2] + az * dt) * damping;

      this.positions[i3] = px + this.velocities[i3] * dt;
      this.positions[i3 + 1] = py + this.velocities[i3 + 1] * dt;
      this.positions[i3 + 2] = pz + this.velocities[i3 + 2] * dt;

      // Smooth color morph
      const colorLerp = Math.min(1, dt * 3.5);
      this.colors[i3] += (this.targetColors[i3] - this.colors[i3]) * colorLerp;
      this.colors[i3 + 1] += (this.targetColors[i3 + 1] - this.colors[i3 + 1]) * colorLerp;
      this.colors[i3 + 2] += (this.targetColors[i3 + 2] - this.colors[i3 + 2]) * colorLerp;
    }

    posAttr.needsUpdate = true;
    colAttr.needsUpdate = true;

    this.renderer.render(this.scene, this.camera);
  }

  public resize(width: number, height: number): void {
    if (!this.renderer || !this.camera) return;
    const w = Math.max(1, width);
    const h = Math.max(1, height);
    const aspect = w / h;
    this.camera.aspect = aspect;
    const tanHalf = Math.tan((this.camera.fov * Math.PI) / 360);
    // Portrait / narrow screens: pull the camera back so the whole formation stays in view.
    const fitZ = 5.6 / Math.max(0.22, tanHalf * aspect);
    const z = Math.max(10.5, Math.min(26, fitZ));
    this.camera.position.z = z;
    this.camera.updateProjectionMatrix();
    this.halfH = tanHalf * z;
    this.halfW = this.halfH * aspect;
    this.maxScale = aspect < 0.8 ? 1.15 : 2.15;
    if (this.pointMat) {
      this.pointMat.size = 0.19 * Math.max(1, z / 10.5);
    }
    this.renderer.setSize(w, h);
  }

  public unmount(): void {
    if (this.points) {
      this.points.geometry.dispose();
      (this.points.material as THREE.Material).dispose();
    }
    if (this.coreMesh) {
      this.coreMesh.geometry.dispose();
      (this.coreMesh.material as THREE.Material).dispose();
    }
    if (this.fieldHalo) {
      this.fieldHalo.geometry.dispose();
      (this.fieldHalo.material as THREE.Material).dispose();
    }
    this.glowTex?.dispose();
    this.renderer?.dispose();
    this.root?.remove();

    this.renderer = null;
    this.scene = null;
    this.camera = null;
    this.points = null;
    this.pointMat = null;
    this.coreMesh = null;
    this.fieldHalo = null;
    this.glowTex = null;
    this.root = null;
  }

  public getGuide(): GestureGuideItem[] {
    return [
      { gesture: '张开手掌', action: '挥手驱散粒子并产生电磁排斥波' },
      { gesture: '紧握拳头', action: '黑洞引力坍缩；松手触发超新星爆发' },
      { gesture: '捏合拖拽', action: '直接抓取并 360° 旋转 3D 粒子星云' },
      { gesture: '双手开合', action: '双手拉远放大、靠拢缩小整个星场' },
      { gesture: '剪刀手', action: '切换下一个 3D 拓扑粒子形态' },
    ];
  }

  public getTelemetry(): TelemetryItem[] {
    return [
      { label: '当前形态', value: FORMATIONS[this.formationIndex].code },
      { label: '粒子数量', value: `${PARTICLE_COUNT}` },
      { label: '力场模式', value: this.fieldStateLabel },
      { label: '空间缩放', value: `${this.currentScale.toFixed(2)}x` },
    ];
  }
}
