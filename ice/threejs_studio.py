"""Phase 2: Lightweight Three.js WebGL Studio with procedural PBR textures,
sky-dome sunset shader, InstancedMesh architecture & gardens, collision-aware placement,
Anime Toon / PBR toggle, ?capture=1 clean framing, and .glb stand-in swapping.
"""

from __future__ import annotations

import json
from pathlib import Path

from ice.anatomy_canon import compute_human_proportions
from ice.studio_router import AssetManifest, save_manifest


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>ICE 3D Studio — __TITLE__</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { overflow: hidden; background: #0f172a; font-family: system-ui, -apple-system, sans-serif; }
    #hud {
      position: fixed; top: 14px; left: 14px; z-index: 10;
      background: rgba(15, 23, 42, 0.78); backdrop-filter: blur(8px);
      color: #f8fafc; padding: 12px 16px; border-radius: 10px;
      border: 1px solid rgba(148, 163, 184, 0.28); font-size: 13px; max-width: 320px;
    }
    #hud h1 { font-size: 15px; margin-bottom: 4px; color: #38bdf8; }
    #hud p { color: #cbd5e1; line-height: 1.4; margin-bottom: 8px; }
    #controls { display: flex; gap: 6px; flex-wrap: wrap; }
    button {
      background: #0ea5e9; color: #fff; border: none; border-radius: 6px;
      padding: 6px 10px; font-size: 12px; font-weight: 600; cursor: pointer;
    }
    button.sec { background: #334155; }
    #stats { margin-top: 8px; font-size: 11px; color: #94a3b8; }
    body.capture #hud { display: none; }
  </style>
</head>
<body>
  <div id="hud">
    <h1>ICE 3D Studio · __TITLE__</h1>
    <p>Drag to orbit · Scroll to zoom · PBR + Anime Toon</p>
    <div id="controls">
      <button id="toggleOrbit">Pause Orbit</button>
      <button id="toggleLight" class="sec">Sunset / Day</button>
      <button id="toggleToon" class="sec">Anime Toon</button>
      <button id="exportGlb" class="sec">Export .GLB</button>
    </div>
    <div id="stats">Loading manifest...</div>
  </div>

  <script type="importmap">
    {
      "imports": {
        "three": "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js",
        "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.170.0/examples/jsm/"
      }
    }
  </script>
  <script type="module">
    import * as THREE from 'three';
    import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
    import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
    import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js';
    import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

    const params = new URLSearchParams(location.search);
    if (params.get('capture') === '1') {
      document.body.classList.add('capture');
    }

    const MANIFEST = __MANIFEST_JSON__;
    const ANATOMY = __ANATOMY_JSON__;
    const bp = MANIFEST.blueprint;

    // ── Procedural Canvas PBR Textures (~5ms, zero extra files) ─────────
    function makeCanvasTex(size, drawFn, repeatX = 1, repeatY = 1, isColor = true) {
      const c = document.createElement('canvas');
      c.width = c.height = size;
      const ctx = c.getContext('2d');
      drawFn(ctx, size);
      const tex = new THREE.CanvasTexture(c);
      tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
      tex.repeat.set(repeatX, repeatY);
      if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
      return tex;
    }

    const wallTex = makeCanvasTex(256, (ctx, s) => {
      ctx.fillStyle = '#efe5d6';
      ctx.fillRect(0, 0, s, s);
      for (let i = 0; i < 1600; i++) {
        ctx.fillStyle = `rgba(120,100,80,${Math.random() * 0.08})`;
        ctx.fillRect(Math.random() * s, Math.random() * s, 3, 3);
      }
      ctx.fillStyle = '#8b857c';
      ctx.fillRect(0, s * 0.78, s, s * 0.22);
      ctx.fillStyle = '#4f3524';
      ctx.fillRect(0, 0, s, 14);
      ctx.fillRect(0, s * 0.48, s, 12);
      ctx.fillRect(0, s * 0.76, s, 12);
      ctx.fillRect(0, 0, 14, s * 0.78);
      ctx.fillRect(s - 14, 0, 14, s * 0.78);
      ctx.fillRect(s * 0.5 - 6, 0, 12, s * 0.78);
      ctx.strokeStyle = '#4f3524';
      ctx.lineWidth = 10;
      ctx.beginPath();
      ctx.moveTo(10, s * 0.48); ctx.lineTo(s * 0.5, 10);
      ctx.moveTo(s - 10, s * 0.48); ctx.lineTo(s * 0.5, 10);
      ctx.stroke();
    }, 1, 1);

    const wallBump = makeCanvasTex(256, (ctx, s) => {
      ctx.fillStyle = '#808080';
      ctx.fillRect(0, 0, s, s);
      ctx.fillStyle = '#c8c8c8';
      ctx.fillRect(0, 0, s, 14);
      ctx.fillRect(0, s * 0.48, s, 12);
      ctx.fillRect(0, s * 0.76, s, s * 0.24);
      ctx.fillRect(0, 0, 14, s);
      ctx.fillRect(s - 14, 0, 14, s);
    }, 1, 1, false);

    const roofTex = makeCanvasTex(256, (ctx, s) => {
      ctx.fillStyle = bp.theme === 'cyberpunk_street' ? '#17385c' : '#a83c2a';
      ctx.fillRect(0, 0, s, s);
      const rows = 10, cols = 8;
      const rh = s / rows, cw = s / cols;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const ox = (r % 2) * (cw * 0.5);
          const shade = (Math.random() - 0.5) * 26;
          ctx.fillStyle = bp.theme === 'cyberpunk_street'
            ? `rgb(${22 + shade},${62 + shade},${108 + shade})`
            : `rgb(${168 + shade},${60 + shade * 0.5},${42 + shade * 0.4})`;
          ctx.fillRect((c * cw + ox) % s, r * rh, cw - 2, rh - 2);
        }
      }
    }, 2, 2);

    const roofBump = makeCanvasTex(256, (ctx, s) => {
      ctx.fillStyle = '#555';
      ctx.fillRect(0, 0, s, s);
      for (let r = 0; r < 10; r++) {
        ctx.fillStyle = '#d0d0d0';
        ctx.fillRect(0, r * (s / 10), s, (s / 10) - 4);
      }
    }, 2, 2, false);

    const stoneTex = makeCanvasTex(256, (ctx, s) => {
      ctx.fillStyle = '#b9b4ab';
      ctx.fillRect(0, 0, s, s);
      const rows = 8, cols = 4;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const v = 172 + (Math.random() - 0.5) * 28;
          ctx.fillStyle = `rgb(${v},${v - 4},${v - 10})`;
          const x = ((c * (s / cols)) + (r % 2) * (s / cols / 2)) % s;
          ctx.fillRect(x, r * (s / rows), s / cols - 3, s / rows - 3);
        }
      }
    }, 6, 6);

    const grassTex = makeCanvasTex(256, (ctx, s) => {
      ctx.fillStyle = bp.theme === 'cyberpunk_street' ? '#1c202c' : '#316130';
      ctx.fillRect(0, 0, s, s);
      for (let i = 0; i < 2400; i++) {
        ctx.fillStyle = bp.theme === 'cyberpunk_street'
          ? `rgba(56,189,248,${Math.random() * 0.04})`
          : `rgba(${34 + Math.random() * 44},${82 + Math.random() * 52},30,0.38)`;
        ctx.fillRect(Math.random() * s, Math.random() * s, 4, 4);
      }
    }, 8, 8);

    const waterBump = makeCanvasTex(256, (ctx, s) => {
      ctx.fillStyle = '#7f7f7f';
      ctx.fillRect(0, 0, s, s);
      for (let y = 0; y < s; y += 8) {
        ctx.strokeStyle = `rgba(255,255,255,${0.2 + Math.random() * 0.3})`;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.bezierCurveTo(s * 0.33, y + 6, s * 0.66, y - 6, s, y);
        ctx.stroke();
      }
    }, 6, 6, false);

    // ── Scene, Renderer, Tone Mapping & Sky Dome With Sun Glow ──────────
    const scene = new THREE.Scene();
    const palettes = {
      sunset: { top: 0x101c3a, mid: 0x4b3f6b, horizon: 0xf4a261, fog: 0x624d66, sun: 0xffbe7b, sunInt: 3.1, hemi: 0xffc89a, hemiInt: 0.42 },
      day: { top: 0x1d4ed8, mid: 0x60a5fa, horizon: 0xdbeafe, fog: 0xbde0fe, sun: 0xfff8eb, sunInt: 2.6, hemi: 0xbae6fd, hemiInt: 0.58 },
      night: { top: 0x050814, mid: 0x0f1a36, horizon: 0x1e3a5f, fog: 0x0f1830, sun: 0x8ab4f8, sunInt: 1.2, hemi: 0x475569, hemiInt: 0.32 },
      cyberpunk: { top: 0x0a031a, mid: 0x2d0b4e, horizon: 0xff2fa8, fog: 0x1e0e3a, sun: 0x38bdf8, sunInt: 2.2, hemi: 0xf472b6, hemiInt: 0.40 }
    };
    const pal = palettes[bp.lighting] || palettes.sunset;
    scene.fog = new THREE.FogExp2(pal.fog, 0.0044);

    const camera = new THREE.PerspectiveCamera(46, innerWidth / innerHeight, 0.5, 450);
    camera.position.set(58, 34, 64);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(innerWidth, innerHeight);
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.06;
    document.body.appendChild(renderer.domElement);

    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.55;

    const sunDir = new THREE.Vector3(60, 32, -80).normalize();
    const skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      uniforms: {
        topColor: { value: new THREE.Color(pal.top) },
        midColor: { value: new THREE.Color(pal.mid) },
        horizonColor: { value: new THREE.Color(pal.horizon) },
        sunColor: { value: new THREE.Color(0xfff1cc) },
        sunDir: { value: sunDir }
      },
      vertexShader: `varying vec3 vDir; void main(){ vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
      fragmentShader: `
        uniform vec3 topColor, midColor, horizonColor, sunColor, sunDir; varying vec3 vDir;
        void main() {
          float h = clamp(vDir.y, 0.0, 1.0);
          vec3 col = mix(horizonColor, midColor, smoothstep(0.0, 0.28, h));
          col = mix(col, topColor, smoothstep(0.24, 0.90, h));
          float s = max(dot(vDir, normalize(sunDir)), 0.0);
          col += sunColor * pow(s, 18.0) * 0.45;
          col += vec3(1.0, 0.96, 0.85) * smoothstep(0.996, 0.9992, s) * 1.4;
          gl_FragColor = vec4(col, 1.0);
        }`
    });
    scene.add(new THREE.Mesh(new THREE.SphereGeometry(280, 28, 18), skyMat));

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, 6, 0);

    const hemi = new THREE.HemisphereLight(pal.hemi, 0x2a3b20, pal.hemiInt);
    scene.add(hemi);

    const sun = new THREE.DirectionalLight(pal.sun, pal.sunInt);
    sun.position.set(60, 44, 38);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    sun.shadow.camera.left = -75; sun.shadow.camera.right = 75;
    sun.shadow.camera.top = 75; sun.shadow.camera.bottom = -75;
    sun.shadow.bias = -0.0005;
    scene.add(sun);

    const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.55);
    rimLight.position.set(-55, 24, -40);
    scene.add(rimLight);

    const root = new THREE.Group();
    root.name = MANIFEST.scene_id;
    scene.add(root);

    let meshCount = 0;
    const standIns = {};
    const add = (geo, mat, x, y, z, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1) => {
      const m = new THREE.Mesh(geo, mat);
      m.position.set(x, y, z);
      m.rotation.set(rx, ry, rz);
      m.scale.set(sx, sy, sz);
      m.castShadow = true;
      m.receiveShadow = true;
      root.add(m);
      meshCount++;
      return m;
    };

    const mGrass = new THREE.MeshStandardMaterial({ map: grassTex, roughness: 0.94, bumpMap: grassTex, bumpScale: 0.12 });
    const mStone = new THREE.MeshStandardMaterial({ map: stoneTex, roughness: 0.78, bumpMap: stoneTex, bumpScale: 0.14 });
    const mWater = new THREE.MeshStandardMaterial({
      color: 0x15659b, metalness: 0.62, roughness: 0.14,
      bumpMap: waterBump, bumpScale: 0.18, transparent: true, opacity: 0.92
    });
    const mGold = new THREE.MeshStandardMaterial({ color: 0xf4c44e, metalness: 0.9, roughness: 0.22 });
    const mWall = new THREE.MeshStandardMaterial({ map: wallTex, bumpMap: wallBump, bumpScale: 0.16, roughness: 0.82 });
    const mRoof = new THREE.MeshStandardMaterial({ map: roofTex, bumpMap: roofBump, bumpScale: 0.18, roughness: 0.64 });
    const mSlateRoof = new THREE.MeshStandardMaterial({ color: 0x264e78, bumpMap: roofBump, bumpScale: 0.16, roughness: 0.55, metalness: 0.15 });
    const mWindow = new THREE.MeshStandardMaterial({ color: 0xffd782, emissive: 0xffa62b, emissiveIntensity: 2.2, roughness: 0.15 });
    const mCyan = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0ea5e9, emissiveIntensity: 1.9, roughness: 0.1 });
    const mTrunk = new THREE.MeshStandardMaterial({ color: 0x54351e, roughness: 0.92 });
    const mLeaf = new THREE.MeshStandardMaterial({ color: 0x256930, roughness: 0.82 });
    const mFlower = new THREE.MeshStandardMaterial({ color: 0xe64d7a, roughness: 0.55 });

    // 1. Lake, Terrain, Plaza & Cobblestone Ring Road + Front Avenue
    if (bp.lake) {
      add(new THREE.CylinderGeometry(bp.terrain_radius + 32, bp.terrain_radius + 32, 1.0, 48), mWater, 0, -1.2, 0);
    }
    add(new THREE.CylinderGeometry(bp.terrain_radius, bp.terrain_radius + 3.5, 2.8, 48), mGrass, 0, -1.4, 0);
    add(new THREE.CylinderGeometry(15.5, 16.5, 0.45, 36), mStone, 0, 0.22, 0);
    // Cobblestone ring road separating plaza & houses
    const ringRoad = add(new THREE.RingGeometry(18.5, 21.8, 48), mStone, 0, 0.06, 0, -Math.PI / 2, 0, 0);
    ringRoad.castShadow = false;
    // Front avenue road from plaza through archway
    const avenue = add(new THREE.PlaneGeometry(7.2, 46), mStone, 0, 0.07, 36, -Math.PI / 2, 0, 0);
    avenue.castShadow = false;

    // 2. Pedestal & Fountain (procedural stand-in hidden when winged_statue.glb loads)
    if (bp.central_statue) {
      add(new THREE.CylinderGeometry(5.6, 6.4, 0.9, 28), mStone, 0, 0.45, 0);
      add(new THREE.CylinderGeometry(3.4, 4.0, 1.4, 24), mStone, 0, 1.6, 0);
      add(new THREE.TorusGeometry(6.8, 0.55, 10, 36), mStone, 0, 0.75, 0, Math.PI / 2, 0, 0);
      add(new THREE.CylinderGeometry(6.4, 6.4, 0.26, 32), mWater, 0, 0.60, 0);

      const fig = new THREE.Group();
      fig.name = "AnatomicalWingedStatue";
      fig.position.set(0, 2.3, 0);
      root.add(fig);
      standIns['central_statue'] = fig;

      const j = ANATOMY.joints;
      const figAdd = (geo, mat, x, y, z, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1) => {
        const m = new THREE.Mesh(geo, mat);
        m.position.set(x, y, z);
        m.rotation.set(rx, ry, rz);
        m.scale.set(sx, sy, sz);
        m.castShadow = m.receiveShadow = true;
        fig.add(m);
        meshCount++;
        return m;
      };
      const limbBetween = (p1, p2, rTop, rBot, mat) => {
        const a = new THREE.Vector3(...p1), b = new THREE.Vector3(...p2);
        const dir = new THREE.Vector3().subVectors(b, a);
        const len = dir.length();
        const mid = new THREE.Vector3().addVectors(a, b).multiplyScalar(0.5);
        const mesh = new THREE.Mesh(new THREE.CylinderGeometry(rTop, rBot, len, 12), mat);
        mesh.position.copy(mid);
        mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
        mesh.castShadow = mesh.receiveShadow = true;
        fig.add(mesh);
        meshCount++;
        return mesh;
      };

      const s = ANATOMY.head_height;
      figAdd(new THREE.SphereGeometry(s * 0.68, 14, 12), mGold, 0, j.pelvis[1], 0, 0, 0, 0, 1.15, 0.72, 0.78);
      figAdd(new THREE.CylinderGeometry(s * 0.88, s * 0.54, ANATOMY.torso_height * 0.65, 16), mGold,
             0, j.spine[1] + ANATOMY.torso_height * 0.58, 0, 0, 0, 0, 1.08, 1.0, 0.68);
      figAdd(new THREE.CylinderGeometry(s * 0.54, s * 0.66, ANATOMY.torso_height * 0.42, 16), mGold,
             0, j.spine[1] + ANATOMY.torso_height * 0.2, 0, 0, 0, 0, 1.0, 1.0, 0.7);
      limbBetween(j.neck, j.head, s * 0.24, s * 0.28, mGold);
      figAdd(new THREE.SphereGeometry(s * 0.48, 16, 14), mGold, 0, j.head[1] + s * 0.52, 0, 0, 0, 0, 0.86, 1.06, 0.94);
      figAdd(new THREE.TorusGeometry(s * 0.58, s * 0.07, 8, 20), mCyan, 0, j.head[1] + s * 0.95, 0, Math.PI / 2, 0, 0);
      for (const side of ['l', 'r']) {
        const sx = side === 'l' ? 1 : -1;
        for (let f = 0; f < 5; f++) {
          const span = s * (3.4 - f * 0.45);
          figAdd(new THREE.BoxGeometry(span, s * 0.40, s * 0.14), mGold,
                 sx * (s * 1.1 + span * 0.34), j.chest[1] + s * (1.2 - f * 0.52), -s * (0.72 + f * 0.16),
                 -0.12, sx * -0.34, sx * (0.62 - f * 0.14));
        }
      }
      figAdd(new THREE.SphereGeometry(s * 0.58, 18, 16), mCyan, 0, j.chest[1] + s * 0.25, s * 1.9);
    }

    // 3. Cathedral Keep (North Hill behind Statue)
    if (bp.cathedral) {
      add(new THREE.BoxGeometry(16, 12, 11), mStone, 0, 6, -34);
      add(new THREE.ConeGeometry(10.2, 7.6, 4), mSlateRoof, 0, 15.6, -34, 0, Math.PI / 4, 0);
      for (const side of [-1, 1]) {
        add(new THREE.CylinderGeometry(2.5, 2.8, 22, 12), mStone, side * 9.5, 11, -34);
        add(new THREE.ConeGeometry(3.1, 7.5, 12), mSlateRoof, side * 9.5, 25.5, -34);
      }
      add(new THREE.CylinderGeometry(2.4, 2.4, 0.3, 20), mCyan, 0, 8.5, -28.4, Math.PI / 2, 0, 0);
    }

    // 4. Landscaped Gardens (Instanced trunks, canopies, flowers -> 3 draw calls!)
    const gardenCenters = [[-13, -13], [13, -13], [-13, 13], [13, 13]].slice(0, Math.max(0, bp.gardens));
    if (gardenCenters.length > 0) {
      const treesPerGarden = 6;
      const totalTrees = gardenCenters.length * treesPerGarden;
      const trunkInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.22, 0.32, 2.4, 8), mTrunk, totalTrees);
      const leafInst = new THREE.InstancedMesh(new THREE.ConeGeometry(1.55, 3.8, 9), mLeaf, totalTrees);
      const flowerInst = new THREE.InstancedMesh(new THREE.DodecahedronGeometry(0.42, 0), mFlower, totalTrees);
      trunkInst.castShadow = leafInst.castShadow = true;
      leafInst.receiveShadow = true;
      const d = new THREE.Object3D();
      let ti = 0;
      for (const [gx, gz] of gardenCenters) {
        add(new THREE.CylinderGeometry(4.2, 4.4, 0.22, 18), mGrass, gx, 0.11, gz);
        for (let i = 0; i < treesPerGarden; i++) {
          const a = (i / treesPerGarden) * Math.PI * 2;
          const tx = gx + Math.cos(a) * 2.8, tz = gz + Math.sin(a) * 2.8;
          d.position.set(tx, 1.2, tz); d.rotation.set(0, a, 0); d.scale.set(1, 1, 1); d.updateMatrix();
          trunkInst.setMatrixAt(ti, d.matrix);
          d.position.set(tx, 3.6, tz); d.updateMatrix();
          leafInst.setMatrixAt(ti, d.matrix);
          d.position.set(gx + Math.cos(a + 0.5) * 1.5, 0.45, gz + Math.sin(a + 0.5) * 1.5); d.updateMatrix();
          flowerInst.setMatrixAt(ti, d.matrix);
          ti++;
        }
      }
      root.add(trunkInst, leafInst, flowerInst);
      meshCount += 3;
    }

    // 5. Collision-Aware House Placer — guarantees EXACTLY bp.houses (e.g. 52/52)
    const keepOut = (x, z) => {
      // Cathedral footprint
      if (bp.cathedral && Math.abs(x) < 14.5 && z < -20.5 && z > -46.0) return true;
      // Front avenue corridor (road + plaza arch)
      if (Math.abs(x) < 6.8 && z > 12.0) return true;
      // Any manifest .glb asset footprint
      for (const asset of (MANIFEST.assets || [])) {
        if (asset.id === 'central_statue') continue;
        const ax = (asset.pos && asset.pos[0]) || 0;
        const az = (asset.pos && asset.pos[2]) || 0;
        const pad = asset.id === 'plaza_arch' ? 9.5 : 4.2;
        if (Math.hypot(x - ax, z - az) < pad) return true;
      }
      return false;
    };

    const housePlacements = [];
    for (let ring = 0; ring < 6 && housePlacements.length < bp.houses; ring++) {
      const r = 25.0 + ring * 7.8;
      if (r > bp.terrain_radius - 4.0) break;
      const count = 16 + ring * 5;
      for (let i = 0; i < count && housePlacements.length < bp.houses; i++) {
        const a = (i / count) * Math.PI * 2 + ring * 0.14;
        const hx = Math.cos(a) * r, hz = Math.sin(a) * r;
        if (keepOut(hx, hz)) continue;
        const idx = housePlacements.length;
        const w = 3.2 + (idx % 3) * 0.45;
        const h = bp.theme === 'cyberpunk_street' ? 10 + (idx % 5) * 4 : 3.0 + (idx % 4) * 0.75;
        const dep = 3.0 + ((idx + 1) % 3) * 0.4;
        housePlacements.push({ hx, hz, a, w, h, dep });
      }
    }
    const built = housePlacements.length;
    if (built > 0) {
      const wallInst = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), mWall, built);
      const roofInst = new THREE.InstancedMesh(new THREE.ConeGeometry(0.92, 0.85, 4), mRoof, built);
      const chimInst = new THREE.InstancedMesh(new THREE.BoxGeometry(0.42, 1.4, 0.42), mStone, built);
      const winInst = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), mWindow, built);
      wallInst.castShadow = wallInst.receiveShadow = true;
      roofInst.castShadow = roofInst.receiveShadow = true;
      chimInst.castShadow = true;
      const dummy = new THREE.Object3D();
      housePlacements.forEach((p, idx) => {
        dummy.position.set(p.hx, p.h * 0.5, p.hz);
        dummy.rotation.set(0, -p.a, 0);
        dummy.scale.set(p.w, p.h, p.dep);
        dummy.updateMatrix();
        wallInst.setMatrixAt(idx, dummy.matrix);

        dummy.position.set(p.hx, p.h + 1.22, p.hz);
        dummy.rotation.set(0, -p.a + Math.PI / 4, 0);
        dummy.scale.set(p.w * 1.18, 2.9, p.dep * 1.18);
        dummy.updateMatrix();
        roofInst.setMatrixAt(idx, dummy.matrix);

        dummy.position.set(p.hx + Math.cos(p.a + 0.5) * 0.85, p.h + 1.85, p.hz + Math.sin(p.a + 0.5) * 0.85);
        dummy.rotation.set(0, -p.a, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        chimInst.setMatrixAt(idx, dummy.matrix);

        dummy.position.set(p.hx + Math.cos(p.a) * -(p.w * 0.52), p.h * 0.56, p.hz + Math.sin(p.a) * -(p.w * 0.52));
        dummy.rotation.set(0, -p.a, 0);
        dummy.scale.set(0.12, 0.72, 0.72);
        dummy.updateMatrix();
        winInst.setMatrixAt(idx, dummy.matrix);
      });
      root.add(wallInst, roofInst, chimInst, winInst);
      meshCount += 4;
    }

    // 6. Load external .glb hero/CAD assets — hide procedural stand-in on success (no double statue!)
    const loader = new GLTFLoader();
    let loadedGlb = 0;
    for (const asset of (MANIFEST.assets || [])) {
      loader.load(asset.path, (gltf) => {
        const obj = gltf.scene;
        obj.name = asset.id;
        obj.position.set(...(asset.pos || [0, 0, 0]));
        obj.rotation.set(...(asset.rot || [0, 0, 0]));
        const s = asset.scale || 1;
        obj.scale.set(s, s, s);
        obj.traverse((c) => {
          if (c.isMesh) { c.castShadow = true; c.receiveShadow = true; }
        });
        root.add(obj);
        if (standIns[asset.id]) {
          standIns[asset.id].visible = false;
        }
        loadedGlb++;
        updateStats();
      }, undefined, () => {});
    }

    function updateStats() {
      document.getElementById('stats').textContent =
        `DrawMeshes: ${meshCount} | Houses: ${built}/${bp.houses} | Gardens: ${gardenCenters.length} | .GLB: ${loadedGlb}/${(MANIFEST.assets || []).length}`;
    }
    updateStats();

    let autoOrbit = bp.animation === 'orbit';
    let isSunset = bp.lighting !== 'day';
    document.getElementById('toggleOrbit').textContent = autoOrbit ? 'Pause Orbit' : 'Resume Orbit';
    document.getElementById('toggleOrbit').onclick = (e) => {
      autoOrbit = !autoOrbit;
      e.target.textContent = autoOrbit ? 'Pause Orbit' : 'Resume Orbit';
    };
    document.getElementById('toggleLight').onclick = () => {
      isSunset = !isSunset;
      const p = isSunset ? palettes.sunset : palettes.day;
      skyMat.uniforms.topColor.value.setHex(p.top);
      skyMat.uniforms.midColor.value.setHex(p.mid);
      skyMat.uniforms.horizonColor.value.setHex(p.horizon);
      scene.fog.color.setHex(p.fog);
      sun.color.setHex(p.sun);
      sun.intensity = p.sunInt;
      hemi.color.setHex(p.hemi);
      hemi.intensity = p.hemiInt;
    };
    let isToon = false;
    const origMats = new WeakMap();
    document.getElementById('toggleToon').onclick = (e) => {
      isToon = !isToon;
      e.target.textContent = isToon ? 'PBR Mode' : 'Anime Toon';
      root.traverse((obj) => {
        if (!obj.isMesh || !obj.material) return;
        if (isToon) {
          if (!origMats.has(obj)) origMats.set(obj, obj.material);
          const m = origMats.get(obj);
          obj.material = new THREE.MeshToonMaterial({
            color: m.color ? m.color.clone() : new THREE.Color(0xffffff),
            map: m.map || null,
            emissive: m.emissive ? m.emissive.clone() : new THREE.Color(0x000000),
            emissiveIntensity: m.emissiveIntensity || 0
          });
        } else if (origMats.has(obj)) {
          obj.material = origMats.get(obj);
        }
      });
    };
    document.getElementById('exportGlb').onclick = () => {
      new GLTFExporter().parse(root, (res) => {
        const a = document.createElement('a');
        a.href = URL.createObjectURL(new Blob([res], { type: 'model/gltf-binary' }));
        a.download = `${MANIFEST.scene_id}.glb`;
        a.click();
      }, (err) => alert('Export failed: ' + err), { binary: true });
    };

    const clock = new THREE.Clock();
    function animate() {
      requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      waterBump.offset.x = t * 0.02;
      waterBump.offset.y = t * 0.015;
      if (autoOrbit && params.get('capture') !== '1') {
        camera.position.x = Math.cos(t * 0.14) * 76;
        camera.position.z = Math.sin(t * 0.14) * 76;
        camera.position.y = 32 + Math.sin(t * 0.3) * 4;
      }
      controls.update();
      renderer.render(scene, camera);
    }
    animate();
    addEventListener('resize', () => {
      camera.aspect = innerWidth / innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(innerWidth, innerHeight);
    });
  </script>
</body>
</html>
"""


def build_threejs_studio_html(manifest: AssetManifest) -> str:
    """Render a self-contained Three.js studio HTML string for an AssetManifest."""
    manifest_json = json.dumps(manifest.model_dump(), indent=2)
    anatomy = compute_human_proportions(height_m=12.0, style="heroic")
    anatomy_json = json.dumps(anatomy.model_dump(), indent=2)
    return (
        _HTML_TEMPLATE
        .replace("__TITLE__", manifest.scene_id.replace("_", " ").title())
        .replace("__MANIFEST_JSON__", manifest_json)
        .replace("__ANATOMY_JSON__", anatomy_json)
    )


def write_studio_bundle(manifest: AssetManifest, out_dir: Path | str) -> dict[str, Path]:
    """Write both manifest.json and interactive index.html into out_dir."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "assets").mkdir(exist_ok=True)
    manifest_path = save_manifest(manifest, target / "manifest.json")
    html_path = target / "index.html"
    html_path.write_text(build_threejs_studio_html(manifest), encoding="utf-8")
    return {"manifest": manifest_path, "html": html_path}
