"""Phase 2: Lightweight Three.js WebGL Studio featuring smooth curved geometry
(LatheGeometry, ExtrudeGeometry Bezier arches/wings, CatmullRomCurve3/TubeGeometry
water arcs & trunks, smooth displaced hills + mountain ring), procedural PBR textures,
UnrealBloomPass glow, Anime Toon / PBR toggle, and .glb stand-in swapping.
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
    <p>Drag to orbit · Scroll to zoom · Smooth Curves + Bloom</p>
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
    import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
    import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
    import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';

    const params = new URLSearchParams(location.search);
    if (params.get('capture') === '1') {
      document.body.classList.add('capture');
    }

    const MANIFEST = __MANIFEST_JSON__;
    const ANATOMY = __ANATOMY_JSON__;
    const bp = MANIFEST.blueprint;

    // ── Procedural Canvas PBR Textures ──────────────────────────────────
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
      ctx.fillStyle = '#7e7870';
      ctx.fillRect(0, s * 0.78, s, s * 0.22);
      ctx.fillStyle = '#4a3222';
      ctx.fillRect(0, 0, s, 14);
      ctx.fillRect(0, s * 0.48, s, 12);
      ctx.fillRect(0, s * 0.76, s, 12);
      ctx.fillRect(0, 0, 14, s * 0.78);
      ctx.fillRect(s - 14, 0, 14, s * 0.78);
      ctx.fillRect(s * 0.5 - 6, 0, 12, s * 0.78);
      ctx.strokeStyle = '#4a3222';
      ctx.lineWidth = 10;
      ctx.beginPath();
      ctx.moveTo(10, s * 0.48); ctx.lineTo(s * 0.5, 10);
      ctx.moveTo(s - 10, s * 0.48); ctx.lineTo(s * 0.5, 10);
      ctx.stroke();
    });

    const roofTex = makeCanvasTex(256, (ctx, s) => {
      ctx.fillStyle = '#9e3828';
      ctx.fillRect(0, 0, s, s);
      for (let r = 0; r < 10; r++) {
        for (let c = 0; c < 8; c++) {
          const ox = (r % 2) * (s / 16);
          const sh = (Math.random() - 0.5) * 26;
          ctx.fillStyle = `rgb(${158 + sh},${56 + sh * 0.5},${40 + sh * 0.4})`;
          ctx.beginPath();
          ctx.arc((c * (s / 8) + ox) % s + s / 16, r * (s / 10) + s / 20, s / 15, 0, Math.PI, false);
          ctx.fill();
        }
      }
    }, 2, 2);

    const stoneTex = makeCanvasTex(256, (ctx, s) => {
      ctx.fillStyle = '#b4afa5';
      ctx.fillRect(0, 0, s, s);
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 4; c++) {
          const v = 166 + (Math.random() - 0.5) * 28;
          ctx.fillStyle = `rgb(${v},${v - 4},${v - 10})`;
          const x = ((c * (s / 4)) + (r % 2) * (s / 8)) % s;
          ctx.fillRect(x, r * (s / 8), s / 4 - 3, s / 8 - 3);
        }
      }
    }, 6, 6);

    const grassTex = makeCanvasTex(256, (ctx, s) => {
      ctx.fillStyle = '#2d5c2d';
      ctx.fillRect(0, 0, s, s);
      for (let i = 0; i < 2600; i++) {
        ctx.fillStyle = `rgba(${34 + Math.random() * 44},${82 + Math.random() * 52},30,0.38)`;
        ctx.fillRect(Math.random() * s, Math.random() * s, 4, 4);
      }
    }, 10, 10);

    const waterBump = makeCanvasTex(256, (ctx, s) => {
      ctx.fillStyle = '#7f7f7f';
      ctx.fillRect(0, 0, s, s);
      for (let y = 0; y < s; y += 8) {
        ctx.strokeStyle = `rgba(255,255,255,${0.22 + Math.random() * 0.3})`;
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.bezierCurveTo(s * 0.33, y + 6, s * 0.66, y - 6, s, y);
        ctx.stroke();
      }
    }, 8, 8, false);

    // ── Scene, Renderer, Sky Dome, Bloom Post-Processing ────────────────
    const scene = new THREE.Scene();
    const palettes = {
      sunset: { top: 0x0e1836, mid: 0x453563, horizon: 0xf09c5c, fog: 0x5d4662, sun: 0xffbe7b, sunInt: 3.0, hemi: 0xffc89a, hemiInt: 0.44 },
      day: { top: 0x1d4ed8, mid: 0x60a5fa, horizon: 0xdbeafe, fog: 0xbde0fe, sun: 0xfff8eb, sunInt: 2.6, hemi: 0xbae6fd, hemiInt: 0.58 },
      night: { top: 0x050814, mid: 0x0f1a36, horizon: 0x1e3a5f, fog: 0x0f1830, sun: 0x8ab4f8, sunInt: 1.2, hemi: 0x475569, hemiInt: 0.32 },
      cyberpunk: { top: 0x0a031a, mid: 0x2d0b4e, horizon: 0xff2fa8, fog: 0x1e0e3a, sun: 0x38bdf8, sunInt: 2.2, hemi: 0xf472b6, hemiInt: 0.40 }
    };
    const pal = palettes[bp.lighting] || palettes.sunset;
    scene.fog = new THREE.FogExp2(pal.fog, 0.0040);

    const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.5, 500);
    camera.position.set(54, 30, 62);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(innerWidth, innerHeight);
    renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.05;
    document.body.appendChild(renderer.domElement);

    const composer = new EffectComposer(renderer);
    composer.addPass(new RenderPass(scene, camera));
    const bloomPass = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.38, 0.55, 0.78);
    composer.addPass(bloomPass);

    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    scene.environmentIntensity = 0.50;

    // Sky dome with warm sunset horizon glow + sun disc + soft cloud bands
    const sunDir = new THREE.Vector3(60, 26, -82).normalize();
    const skyMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      uniforms: {
        topColor: { value: new THREE.Color(pal.top) },
        midColor: { value: new THREE.Color(pal.mid) },
        horizonColor: { value: new THREE.Color(pal.horizon) },
        sunColor: { value: new THREE.Color(0xffe8b8) },
        sunDir: { value: sunDir }
      },
      vertexShader: `varying vec3 vDir; void main(){ vDir = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.0); }`,
      fragmentShader: `
        uniform vec3 topColor, midColor, horizonColor, sunColor, sunDir; varying vec3 vDir;
        void main() {
          float h = clamp(vDir.y, 0.0, 1.0);
          vec3 col = mix(horizonColor, midColor, smoothstep(0.0, 0.28, h));
          col = mix(col, topColor, smoothstep(0.24, 0.90, h));
          float clouds = smoothstep(0.45, 0.85, sin(vDir.x * 11.0 + vDir.z * 7.0) * sin(vDir.z * 9.0 - vDir.y * 12.0));
          col = mix(col, mix(horizonColor, vec3(1.0, 0.9, 0.85), 0.5), clouds * 0.20 * smoothstep(0.02, 0.22, h) * (1.0 - smoothstep(0.3, 0.65, h)));
          float s = max(dot(vDir, normalize(sunDir)), 0.0);
          col += sunColor * pow(s, 14.0) * 0.5;
          col += vec3(1.0, 0.97, 0.88) * smoothstep(0.996, 0.9992, s) * 1.6;
          gl_FragColor = vec4(col, 1.0);
        }`
    });
    scene.add(new THREE.Mesh(new THREE.SphereGeometry(320, 32, 20), skyMat));

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(0, 6, 0);

    const hemi = new THREE.HemisphereLight(pal.hemi, 0x26381e, pal.hemiInt);
    scene.add(hemi);

    const sun = new THREE.DirectionalLight(pal.sun, pal.sunInt);
    sun.position.set(58, 42, 34);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    sun.shadow.camera.left = -78; sun.shadow.camera.right = 78;
    sun.shadow.camera.top = 78; sun.shadow.camera.bottom = -78;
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

    const mGrass = new THREE.MeshStandardMaterial({ map: grassTex, roughness: 0.94, bumpMap: grassTex, bumpScale: 0.14 });
    const mStone = new THREE.MeshStandardMaterial({ map: stoneTex, roughness: 0.78, bumpMap: stoneTex, bumpScale: 0.14 });
    const mWater = new THREE.MeshStandardMaterial({
      color: 0x15659b, metalness: 0.65, roughness: 0.12,
      bumpMap: waterBump, bumpScale: 0.18, transparent: true, opacity: 0.92
    });
    const mGold = new THREE.MeshStandardMaterial({ color: 0xf4c44e, metalness: 0.88, roughness: 0.22 });
    const mWall = new THREE.MeshStandardMaterial({ map: wallTex, roughness: 0.82 });
    const mRoof = new THREE.MeshStandardMaterial({ map: roofTex, roughness: 0.62 });
    const mSlateRoof = new THREE.MeshStandardMaterial({ color: 0x244c78, roughness: 0.52, metalness: 0.18 });
    const mWindow = new THREE.MeshStandardMaterial({ color: 0xffe096, emissive: 0xffa62b, emissiveIntensity: 2.8, roughness: 0.15 });
    const mCyan = new THREE.MeshStandardMaterial({ color: 0x38bdf8, emissive: 0x0ea5e9, emissiveIntensity: 2.6, roughness: 0.1 });
    const mWaterArc = new THREE.MeshStandardMaterial({ color: 0xbae6fd, emissive: 0x38bdf8, emissiveIntensity: 1.2, transparent: true, opacity: 0.78, roughness: 0.08 });
    const mTrunk = new THREE.MeshStandardMaterial({ color: 0x54351e, roughness: 0.92 });
    const mLeaf = new THREE.MeshStandardMaterial({ color: 0x256930, roughness: 0.80 });
    const mFlower = new THREE.MeshStandardMaterial({ color: 0xe85a88, roughness: 0.52 });
    const mMountain = new THREE.MeshStandardMaterial({ color: 0x353c52, roughness: 0.95 });

    // 1. Smoothly Curved Displaced Island Terrain (no flat cylinder disc!) + Lake + Mountain Ring
    if (bp.lake) {
      add(new THREE.CylinderGeometry(bp.terrain_radius + 110, bp.terrain_radius + 110, 1.0, 56), mWater, 0, -1.2, 0);
    }
    const islGeo = new THREE.PlaneGeometry(bp.terrain_radius * 2.15, bp.terrain_radius * 2.15, 56, 56);
    islGeo.rotateX(-Math.PI / 2);
    const ipos = islGeo.attributes.position;
    for (let i = 0; i < ipos.count; i++) {
      const x = ipos.getX(i), z = ipos.getZ(i);
      const dist = Math.hypot(x, z);
      const edgeT = Math.max(0, Math.min(1, (dist - (bp.terrain_radius - 9)) / 11));
      const slopeDown = -edgeT * edgeT * 4.5;
      const gentleRoll = dist > 18 && dist < bp.terrain_radius - 4
        ? (Math.sin(x * 0.08) * Math.cos(z * 0.08) * 0.55)
        : 0;
      const cathedralHill = bp.cathedral ? Math.exp(-((x * x) / 360 + ((z + 34) * (z + 34)) / 240)) * 2.2 : 0;
      ipos.setY(i, slopeDown + gentleRoll + cathedralHill);
    }
    islGeo.computeVertexNormals();
    const islandMesh = add(islGeo, mGrass, 0, 0, 0);
    islandMesh.castShadow = false;

    // Smooth distant rolling mountain ring across the lake
    const mtnGeo = new THREE.LatheGeometry([
      new THREE.Vector2(115, -3),
      new THREE.Vector2(128, 12),
      new THREE.Vector2(142, 26),
      new THREE.Vector2(165, 6),
      new THREE.Vector2(180, -4),
    ], 48);
    const mtnPos = mtnGeo.attributes.position;
    for (let i = 0; i < mtnPos.count; i++) {
      const x = mtnPos.getX(i), y = mtnPos.getY(i), z = mtnPos.getZ(i);
      if (y > 0) {
        const a = Math.atan2(z, x);
        mtnPos.setY(i, y * (0.55 + 0.45 * Math.abs(Math.sin(a * 5.0 + 0.4) * Math.cos(a * 3.0))));
      }
    }
    mtnGeo.computeVertexNormals();
    add(mtnGeo, mMountain, 0, 0, 0);

    // Plaza, ring road & curved front avenue
    add(new THREE.CylinderGeometry(15.2, 16.4, 0.42, 48), mStone, 0, 0.21, 0);
    const ringRoad = add(new THREE.RingGeometry(18.5, 21.8, 56), mStone, 0, 0.08, 0, -Math.PI / 2, 0, 0);
    ringRoad.castShadow = false;
    const avenue = add(new THREE.PlaneGeometry(7.2, 48), mStone, 0, 0.09, 38, -Math.PI / 2, 0, 0);
    avenue.castShadow = false;

    // 2. Curved Lathe Fountain Basin + Animated Water Arcs + Curved Winged Angel Statue
    if (bp.central_statue) {
      const basinProfile = [
        new THREE.Vector2(0.0, 0.0),
        new THREE.Vector2(6.8, 0.0),
        new THREE.Vector2(7.0, 0.6),
        new THREE.Vector2(6.4, 1.05),
        new THREE.Vector2(5.9, 1.05),
        new THREE.Vector2(5.7, 0.55),
        new THREE.Vector2(3.9, 0.55),
        new THREE.Vector2(3.5, 1.7),
        new THREE.Vector2(3.9, 2.1),
        new THREE.Vector2(3.1, 2.35),
        new THREE.Vector2(0.0, 2.35),
      ];
      add(new THREE.LatheGeometry(basinProfile, 40), mStone, 0, 0.15, 0);
      add(new THREE.CylinderGeometry(5.85, 5.85, 0.22, 36), mWater, 0, 0.85, 0);

      // Curved water fountain arcs via CatmullRomCurve3 + TubeGeometry
      for (let i = 0; i < 6; i++) {
        const a = (i / 6) * Math.PI * 2;
        const curve = new THREE.CatmullRomCurve3([
          new THREE.Vector3(Math.cos(a) * 3.1, 2.15, Math.sin(a) * 3.1),
          new THREE.Vector3(Math.cos(a) * 4.4, 3.0, Math.sin(a) * 4.4),
          new THREE.Vector3(Math.cos(a) * 5.2, 0.9, Math.sin(a) * 5.2),
        ]);
        add(new THREE.TubeGeometry(curve, 16, 0.09, 8, false), mWaterArc, 0, 0, 0);
      }

      // Smooth curved winged human statue (Lathe draped robe/torso + Extrude Bezier wings)
      const fig = new THREE.Group();
      fig.name = "CurvedWingedStatue";
      fig.position.set(0, 2.35, 0);
      root.add(fig);
      standIns['central_statue'] = fig;

      const bodyProfile = [
        new THREE.Vector2(0.0, 0.0),
        new THREE.Vector2(2.35, 0.0),
        new THREE.Vector2(1.85, 2.6),
        new THREE.Vector2(1.30, 5.2),
        new THREE.Vector2(1.05, 6.8), // waist
        new THREE.Vector2(1.55, 8.6), // chest/ribcage
        new THREE.Vector2(1.65, 9.6), // shoulders
        new THREE.Vector2(0.55, 10.0), // neck base
        new THREE.Vector2(0.46, 10.6), // neck top
      ];
      const bodyMesh = new THREE.Mesh(new THREE.LatheGeometry(bodyProfile, 32), mGold);
      bodyMesh.castShadow = bodyMesh.receiveShadow = true;
      fig.add(bodyMesh);
      meshCount++;

      // Sculpted smooth head + halo
      const head = new THREE.Mesh(new THREE.SphereGeometry(0.86, 24, 20), mGold);
      head.scale.set(0.85, 1.06, 0.95);
      head.position.set(0, 11.45, 0);
      head.castShadow = true;
      fig.add(head);
      const halo = new THREE.Mesh(new THREE.TorusGeometry(1.15, 0.1, 10, 32), mCyan);
      halo.position.set(0, 11.9, -0.35);
      fig.add(halo);
      const orb = new THREE.Mesh(new THREE.SphereGeometry(0.75, 20, 16), mCyan);
      orb.position.set(0, 8.9, 2.25);
      fig.add(orb);
      meshCount += 3;

      // Curved Bezier wing shape (ExtrudeGeometry with bevel)
      const wingShape = new THREE.Shape();
      wingShape.moveTo(0, 0);
      wingShape.quadraticCurveTo(2.8, 3.6, 6.8, 2.8);
      wingShape.quadraticCurveTo(5.6, 1.4, 4.8, 0.8);
      wingShape.quadraticCurveTo(5.8, -0.2, 4.1, -0.6);
      wingShape.quadraticCurveTo(4.7, -1.6, 2.6, -1.7);
      wingShape.quadraticCurveTo(1.2, -1.9, 0, -0.8);
      wingShape.closePath();
      const wingGeo = new THREE.ExtrudeGeometry(wingShape, {
        depth: 0.24, bevelEnabled: true, bevelThickness: 0.08, bevelSize: 0.08, bevelSegments: 3
      });
      for (const side of [-1, 1]) {
        const w = new THREE.Mesh(wingGeo, mGold);
        w.position.set(side * 0.9, 8.9, -0.8);
        w.scale.set(side, 1, 1);
        w.rotation.y = side * -0.38;
        w.castShadow = true;
        fig.add(w);
        meshCount++;
      }
    }

    // 3. Curved Gothic Cathedral Keep (Curved pointed spire domes + arched entrance)
    if (bp.cathedral) {
      const catZ = -34;
      add(new THREE.BoxGeometry(16, 12, 11), mStone, 0, 8.0, catZ);
      const spireProfile = [
        new THREE.Vector2(0.0, 10.5),
        new THREE.Vector2(0.5, 7.6),
        new THREE.Vector2(1.4, 4.4),
        new THREE.Vector2(2.7, 1.5),
        new THREE.Vector2(3.3, 0.0),
      ];
      const mainSpireGeo = new THREE.LatheGeometry(spireProfile, 24);
      add(mainSpireGeo, mSlateRoof, 0, 13.8, catZ, 0, 0, 0, 2.6, 0.9, 2.0);
      for (const side of [-1, 1]) {
        add(new THREE.CylinderGeometry(2.4, 2.8, 22, 24), mStone, side * 9.5, 13.0, catZ);
        add(mainSpireGeo, mSlateRoof, side * 9.5, 23.6, catZ, 0, 0, 0, 1.0, 1.0, 1.0);
      }
      // Curved rose window & glowing Gothic pointed door arch
      add(new THREE.CylinderGeometry(2.4, 2.4, 0.35, 32), mCyan, 0, 10.6, catZ + 5.5, Math.PI / 2, 0, 0);
      const doorShape = new THREE.Shape();
      doorShape.moveTo(-1.8, 0);
      doorShape.lineTo(-1.8, 2.8);
      doorShape.quadraticCurveTo(-1.8, 4.8, 0, 5.4);
      doorShape.quadraticCurveTo(1.8, 4.8, 1.8, 2.8);
      doorShape.lineTo(1.8, 0);
      doorShape.closePath();
      add(new THREE.ExtrudeGeometry(doorShape, { depth: 0.4, bevelEnabled: true, bevelThickness: 0.08, bevelSize: 0.08, bevelSegments: 2 }), mWindow, 0, 2.0, catZ + 5.5);
    }

    // 4. Landscaped Gardens with Smooth Rounded Clustered Canopies (InstancedMesh)
    const gardenCenters = [[-13, -13], [13, -13], [-13, 13], [13, 13]].slice(0, Math.max(0, bp.gardens));
    if (gardenCenters.length > 0) {
      const treesPerGarden = 6;
      const totalTrees = gardenCenters.length * treesPerGarden;
      const trunkInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.18, 0.32, 2.4, 10), mTrunk, totalTrees);
      const leafInst = new THREE.InstancedMesh(new THREE.SphereGeometry(1.45, 16, 12), mLeaf, totalTrees * 2);
      const flowerInst = new THREE.InstancedMesh(new THREE.SphereGeometry(0.42, 10, 8), mFlower, totalTrees);
      trunkInst.castShadow = leafInst.castShadow = true;
      leafInst.receiveShadow = true;
      const d = new THREE.Object3D();
      let ti = 0, li = 0;
      for (const [gx, gz] of gardenCenters) {
        add(new THREE.CylinderGeometry(4.2, 4.5, 0.25, 28), mGrass, gx, 0.12, gz);
        for (let i = 0; i < treesPerGarden; i++) {
          const a = (i / treesPerGarden) * Math.PI * 2;
          const tx = gx + Math.cos(a) * 2.8, tz = gz + Math.sin(a) * 2.8;
          d.position.set(tx, 1.2, tz); d.rotation.set(0, a, 0); d.scale.set(1, 1, 1); d.updateMatrix();
          trunkInst.setMatrixAt(ti, d.matrix);
          // Clustered smooth double canopy
          d.position.set(tx, 3.1, tz); d.scale.set(1.05, 0.9, 1.05); d.updateMatrix();
          leafInst.setMatrixAt(li++, d.matrix);
          d.position.set(tx + 0.55, 3.7, tz - 0.3); d.scale.set(0.75, 0.7, 0.75); d.updateMatrix();
          leafInst.setMatrixAt(li++, d.matrix);
          d.position.set(gx + Math.cos(a + 0.5) * 1.5, 0.42, gz + Math.sin(a + 0.5) * 1.5); d.scale.set(1, 0.85, 1); d.updateMatrix();
          flowerInst.setMatrixAt(ti, d.matrix);
          ti++;
        }
      }
      root.add(trunkInst, leafInst, flowerInst);
      meshCount += 3;
    }

    // 5. Collision-Aware House Placer (exact bp.houses count) with Curved Flared Roofs!
    const keepOut = (x, z) => {
      if (bp.cathedral && Math.abs(x) < 14.5 && z < -20.5 && z > -46.0) return true;
      if (Math.abs(x) < 6.8 && z > 12.0) return true;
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
      // Smooth curved pagoda/cottage roof via LatheGeometry (bottom->top so normals face outward!)
      const curvedRoofGeo = new THREE.LatheGeometry([
        new THREE.Vector2(1.02, 0.0),
        new THREE.Vector2(0.88, 0.12),
        new THREE.Vector2(0.56, 0.36),
        new THREE.Vector2(0.24, 0.68),
        new THREE.Vector2(0.0, 0.96),
      ], 4);
      curvedRoofGeo.computeVertexNormals();
      const wallInst = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), mWall, built);
      const roofInst = new THREE.InstancedMesh(curvedRoofGeo, new THREE.MeshStandardMaterial({ map: roofTex, roughness: 0.62, side: THREE.DoubleSide }), built);
      const chimInst = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.22, 0.28, 1.4, 8), mStone, built);
      const winInst = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), mWindow, built);
      wallInst.castShadow = wallInst.receiveShadow = true;
      roofInst.castShadow = roofInst.receiveShadow = true;
      chimInst.castShadow = true;
      const dummy = new THREE.Object3D();
      housePlacements.forEach((p, idx) => {
        const yBase = Math.sin(p.hx * 0.08) * Math.cos(p.hz * 0.08) * 0.4;
        dummy.position.set(p.hx, yBase + p.h * 0.5, p.hz);
        dummy.rotation.set(0, -p.a, 0);
        dummy.scale.set(p.w, p.h, p.dep);
        dummy.updateMatrix();
        wallInst.setMatrixAt(idx, dummy.matrix);

        dummy.position.set(p.hx, yBase + p.h - 0.05, p.hz);
        dummy.rotation.set(0, -p.a + Math.PI / 4, 0);
        dummy.scale.set(p.w * 0.92, 3.0, p.dep * 0.92);
        dummy.updateMatrix();
        roofInst.setMatrixAt(idx, dummy.matrix);

        dummy.position.set(p.hx + Math.cos(p.a + 0.5) * 0.85, yBase + p.h + 1.65, p.hz + Math.sin(p.a + 0.5) * 0.85);
        dummy.rotation.set(0, -p.a, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        chimInst.setMatrixAt(idx, dummy.matrix);

        dummy.position.set(p.hx + Math.cos(p.a) * -(p.w * 0.52), yBase + p.h * 0.56, p.hz + Math.sin(p.a) * -(p.w * 0.52));
        dummy.rotation.set(0, -p.a, 0);
        dummy.scale.set(0.12, 0.72, 0.72);
        dummy.updateMatrix();
        winInst.setMatrixAt(idx, dummy.matrix);
      });
      root.add(wallInst, roofInst, chimInst, winInst);
      meshCount += 4;
    }

    // 6. Load external .glb hero/CAD assets — hide procedural stand-in & play Mixamo/VRoid animations
    const loader = new GLTFLoader();
    const mixers = [];
    let loadedGlb = 0;
    const skipCylinderStatue = params.get('curved') === '1';
    for (const asset of (MANIFEST.assets || [])) {
      if (skipCylinderStatue && asset.id === 'central_statue') continue;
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
        if (gltf.animations && gltf.animations.length > 0) {
          const mixer = new THREE.AnimationMixer(obj);
          mixer.clipAction(gltf.animations[0]).play();
          mixers.push(mixer);
        }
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
      const delta = clock.getDelta();
      const t = clock.elapsedTime;
      for (const mx of mixers) mx.update(delta);
      waterBump.offset.x = t * 0.02;
      waterBump.offset.y = t * 0.015;
      if (autoOrbit && params.get('capture') !== '1') {
        camera.position.x = Math.cos(t * 0.14) * 76;
        camera.position.z = Math.sin(t * 0.14) * 76;
        camera.position.y = 32 + Math.sin(t * 0.3) * 4;
      }
      controls.update();
      composer.render();
    }
    animate();
    addEventListener('resize', () => {
      camera.aspect = innerWidth / innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(innerWidth, innerHeight);
      composer.setSize(innerWidth, innerHeight);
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
