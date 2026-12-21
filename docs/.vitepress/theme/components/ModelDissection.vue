<script setup>
/**
 * 模型解剖 · 3D 拆解图。
 *
 * 做法：把 6 层摞成 6 摞板子（embedding 那一层是 24 张查表板），
 * 可拆开、可旋转、可切换「真实比例 / 对数比例」，悬停或点击看每层数字。
 *
 * 数据：全部来自 docs/.vitepress/theme/components/model3dData.mjs，
 * 而它的唯一数据源是 analysis/model_anatomy.json。
 *
 * three 只在 onMounted 里动态 import，外面套 <ClientOnly>，SSR 不会碰它；
 * 其它页面也不会加载这个 chunk。
 */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'
import {
  CANDIDATES,
  DATA_SOURCE,
  EMBEDDING_TABLES,
  FALLBACK,
  LAYERS,
  fmtNum,
  fmtPct,
  tableInfo,
} from './model3dData.mjs'

const { isDark } = useData()

const rootEl = ref(null)
const stageEl = ref(null)
const canvasHostEl = ref(null)
const explodePct = ref(60)
// 首屏默认对数比例：真实比例只留一根柱子和几条发丝线，第一眼看不到「层怎么串」。
// 真实比例仍是一键可切回的真相视图。
const ratioMode = ref('log')
const webglAvailable = ref(null)
const ready = ref(false)
const hovered = ref(null)
const pinnedInfo = ref(null)
const pointerPos = ref({ x: 0, y: 0 })
const stageSize = ref({ w: 688, h: 540 })
const showPinnedTip = computed(() => !hovered.value && !!pinnedInfo.value)
const active = computed(() => hovered.value || pinnedInfo.value)

const fmtInt = new Intl.NumberFormat('zh-CN')
const modeNote = computed(() =>
  ratioMode.value === 'real'
    ? '当前：真实比例——板子高度 ∝ 参数量。embedding 一柱擎天，矩阵乘与 LayerNorm 薄到接近一条线；这就是 99.9876% 与 0.0123% 的视觉差。'
    : '当前：对数比例——高度 ∝ log10(参数量)，让每层都看得见；标签与浮层里的数字仍然是真实值。'
)

const tipStyle = computed(() => {
  if (!active.value) return {}
  if (showPinnedTip.value) return { left: '12px', bottom: '12px', top: 'auto' }
  const w = stageSize.value.w
  const h = stageSize.value.h
  const x = Math.min(pointerPos.value.x + 16, Math.max(8, w - 296))
  const y = Math.min(pointerPos.value.y + 16, Math.max(8, h - 220))
  return { left: `${x}px`, top: `${y}px` }
})

/* ------------------------------------------------------------------ */
/* 纯数据：层高与镜头                                                  */
/* ------------------------------------------------------------------ */

const GAP_MAX = 6.5 // 拆开 100% 时，每层之间多出来的空隙
const REAL_H = 88 // 真实比例：全部参数 259.7M 对应 88 个世界单位
const MIN_H = 0.05 // 小到不足一像素的板子给一个可绘制下限；仍远小于 embedding
const LOG_SCALE = 2.5
const FOV = 38
const ARROW_LEN = 5.4
const LABEL_X = 16
/** 真实比例下这四层的标签静态隐藏，只在悬停/点击浮层里出现，避免叠在一起。 */
const THIN_LABEL_KEYS = new Set(['gather', 'matmul', 'transformer', 'norm'])

const LAYER_INFO = new Map(
  LAYERS.map((l) => [
    l.key,
    {
      kind: 'layer',
      key: l.key,
      title: l.title,
      params: l.params,
      pct: l.pct,
      shape: l.shape,
      role: l.role,
      modules: l.modules || [],
    },
  ])
)

function heightFor(params, mode) {
  if (mode === 'log') {
    return Math.max(0.7, (Math.log10(Math.max(params, 1)) - 2) * LOG_SCALE + 0.8)
  }
  return Math.max(MIN_H, (params / DATA_SOURCE.total) * REAL_H)
}

function layerTargetHeight(layer, mode) {
  if (layer.key === 'gather') return 0.12
  if (layer.key === 'output') return 0.32
  return heightFor(layer.params, mode)
}

/** 目标堆叠高度：用目标值算，保证换比例模式时镜头一次到位。 */
function targetTop() {
  let cursor = 0
  for (let i = 0; i < LAYERS.length; i += 1) {
    const def = LAYERS[i]
    const h =
      def.key === 'embedding'
        ? Math.max(...EMBEDDING_TABLES.map((t) => heightFor(t.params, ratioMode.value)))
        : layerTargetHeight(def, ratioMode.value)
    cursor += h
    if (i < LAYERS.length - 1) cursor += GAP_MAX * (explodePct.value / 100)
  }
  return cursor + ARROW_LEN
}

/* ------------------------------------------------------------------ */
/* three 运行时（全部只在客户端）                                      */
/* ------------------------------------------------------------------ */

let THREE = null
let OrbitControls = null
let CSS2DRenderer = null
let CSS2DObject = null

let renderer = null
let labelRenderer = null
let scene = null
let camera = null
let controls = null
let raycaster = null
let pointer = null
let boxGeom = null
let edgeGeom = null
let edgeMat = null
let arrowHelper = null

let raf = 0
let frameNo = 0
let lastT = 0
let disposed = false
let resizeObs = null
let motionQuery = null
let reducedMotion = false
let hoveringStage = false
let dragging = false
let camGoal = null
let camEase = 1

let colors = null
let tableMeshes = new Map() // table name -> mesh
const meshByInfoKey = new Map() // info.key -> mesh
let meshesByLayer = new Map() // layer key -> [mesh]
let allMeshes = []
let pickables = []
const layerRuntime = []

let easedExplode = 0.6
let introActive = false
let introStart = 0
let pointerDown = null
let hoverObj = null

const COLORS_FALLBACK = {
  embedding: '#3451b2',
  matmul: '#915930',
  norm: '#6f42c1',
  other: '#18794e',
  edge: '#929295',
  highlight: '#3a5ccc',
}

function readColors() {
  const el = stageEl.value
  const cs = el ? getComputedStyle(el) : null
  const read = (name, fallback) => {
    const v = cs ? cs.getPropertyValue(name).trim() : ''
    return v || fallback
  }
  colors = {
    embedding: read('--m3d-embedding', COLORS_FALLBACK.embedding),
    matmul: read('--m3d-matmul', COLORS_FALLBACK.matmul),
    norm: read('--m3d-norm', COLORS_FALLBACK.norm),
    other: read('--m3d-other', COLORS_FALLBACK.other),
    edge: read('--m3d-edge', COLORS_FALLBACK.edge),
    highlight: read('--m3d-highlight', COLORS_FALLBACK.highlight),
  }
}

function detectWebGL() {
  try {
    const c = document.createElement('canvas')
    const gl =
      c.getContext('webgl2') ||
      c.getContext('webgl') ||
      c.getContext('experimental-webgl')
    if (!gl) return false
    const lose = gl.getExtension('WEBGL_lose_context')
    if (lose) lose.loseContext()
    return true
  } catch {
    return false
  }
}

function makeMaterial(category) {
  return new THREE.MeshStandardMaterial({
    color: colors[category] || colors.other,
    roughness: 0.62,
    metalness: 0.06,
    emissive: 0x000000,
    emissiveIntensity: 0,
  })
}

function addBox(parent, { w, d, h, x = 0, z = 0, category, info, layerKey }) {
  const mesh = new THREE.Mesh(boxGeom, makeMaterial(category))
  mesh.scale.set(w, h, d)
  mesh.position.set(x, h / 2, z)
  const edges = new THREE.LineSegments(edgeGeom, edgeMat)
  mesh.add(edges)
  mesh.userData = { info, category, layerKey, edges }
  parent.add(mesh)
  allMeshes.push(mesh)
  pickables.push(mesh)
  if (!meshesByLayer.has(layerKey)) meshesByLayer.set(layerKey, [])
  meshesByLayer.get(layerKey).push(mesh)
  if (info && info.kind === 'table') tableMeshes.set(info.title, mesh)
  if (info && info.key) meshByInfoKey.set(info.key, mesh)
  return mesh
}

function addPickBox(parent, { w, d, layerKey, info }) {
  const mesh = new THREE.Mesh(
    boxGeom,
    new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false })
  )
  mesh.scale.set(w, 1.6, d)
  mesh.position.set(0, 0.8, 0)
  mesh.userData = { info, layerKey, pick: true }
  parent.add(mesh)
  pickables.push(mesh)
  return mesh
}

function makeLabel(text, infoKey, centerX = 0.5) {
  const el = document.createElement('div')
  el.className = 'm3d-label'
  el.textContent = text
  el.dataset.m3dLabel = infoKey
  el.addEventListener('pointerenter', () => {
    hovered.value = LAYER_INFO.get(infoKey) || null
    if (hovered.value) refreshHighlight()
  })
  el.addEventListener('pointerleave', () => {
    hovered.value = null
    refreshHighlight()
  })
  el.addEventListener('click', (e) => {
    e.stopPropagation()
    pinnedInfo.value = LAYER_INFO.get(infoKey) || null
    refreshHighlight()
  })
  const obj = new CSS2DObject(el)
  obj.center.set(centerX, 0.5)
  return obj
}

/**
 * 真实比例下把 gather / matmul / transformer / norm 的常驻标签摘掉：
 * 这四层在真实比例下薄到不足一像素，标签会挤成一团；它们的数字改由悬停/点击浮层给出。
 * 对数比例下全部恢复。
 */
function syncLayerLabels() {
  const hideThin = ratioMode.value === 'real'
  for (const L of layerRuntime) {
    if (L.noSideLabel) continue
    const show = !(hideThin && THIN_LABEL_KEYS.has(L.key))
    L.label.visible = show
    if (!show && L.label.element && L.label.element.parentNode) {
      L.label.element.parentNode.removeChild(L.label.element)
    }
  }
}

function buildScene() {
  // 1. 底板组：24 张 embedding 表
  const embDef = LAYERS[0]
  const embGroup = new THREE.Group()
  scene.add(embGroup)
  const plateW = 0.95
  const plateGap = 0.18
  const plateD = 6.5
  const rowW = EMBEDDING_TABLES.length * plateW + (EMBEDDING_TABLES.length - 1) * plateGap
  const x0 = -rowW / 2 + plateW / 2
  const embPlates = []
  EMBEDDING_TABLES.forEach((t, i) => {
    const h = heightFor(t.params, ratioMode.value)
    const mesh = addBox(embGroup, {
      w: plateW,
      d: plateD,
      h,
      x: x0 + i * (plateW + plateGap),
      category: 'embedding',
      info: tableInfo(t.name),
      layerKey: 'embedding',
    })
    embPlates.push({ mesh, params: t.params, h, targetH: h })
  })
  layerRuntime.push({
    key: 'embedding',
    def: embDef,
    group: embGroup,
    plates: embPlates,
    picks: [],
    h: Math.max(...embPlates.map((p) => p.h)),
    targetH: Math.max(...embPlates.map((p) => p.targetH)),
    label: makeLabel(embDef.label, 'embedding'),
  })

  // 2. gather 连接带 + 24 根细连线
  const gatherGroup = new THREE.Group()
  scene.add(gatherGroup)
  const gatherBand = addBox(gatherGroup, {
    w: rowW + 1.6,
    d: plateD + 1.4,
    h: 0.12,
    category: 'other',
    info: LAYER_INFO.get('gather'),
    layerKey: 'gather',
  })
  const linePositions = new Float32Array(EMBEDDING_TABLES.length * 6)
  const lineGeom = new THREE.BufferGeometry()
  lineGeom.setAttribute('position', new THREE.BufferAttribute(linePositions, 3))
  const lineMat = new THREE.LineBasicMaterial({
    color: colors.other,
    transparent: true,
    opacity: 0.38,
  })
  const connectors = new THREE.LineSegments(lineGeom, lineMat)
  scene.add(connectors)
  layerRuntime.push({
    key: 'gather',
    def: LAYERS[1],
    group: gatherGroup,
    plates: [{ mesh: gatherBand, params: 0, h: 0.12, targetH: 0.12 }],
    picks: [],
    h: 0.12,
    targetH: 0.12,
    label: makeLabel(LAYERS[1].label, 'gather'),
    lineGeom,
    lineMat,
    linePositions,
    rowW,
  })

  // 3. itemdnn / userdnn / emb_transform
  const mmGroup = new THREE.Group()
  scene.add(mmGroup)
  const mmDef = LAYERS[2]
  const mmH = heightFor(mmDef.params, ratioMode.value)
  const mmPlates = []
  const mmLayout = [
    { name: 'itemdnn', w: 5.6, x: -4.9 },
    { name: 'userdnn', w: 5.6, x: 0.9 },
    { name: 'emb_transform.81', w: 3.4, x: 6.9 },
  ]
  for (const item of mmLayout) {
    const modules = LAYER_INFO.get('matmul').modules
    const info = modules.find((m) => m.name === item.name)
    const mesh = addBox(mmGroup, {
      w: item.w,
      d: 6,
      h: mmH,
      x: item.x,
      category: 'matmul',
      info: { kind: 'module', key: `mod:${item.name}`, title: item.name, ...info, modules: [] },
      layerKey: 'matmul',
    })
    mmPlates.push({ mesh, params: mmDef.params, h: mmH, targetH: mmH })
  }
  layerRuntime.push({
    key: 'matmul',
    def: mmDef,
    group: mmGroup,
    plates: mmPlates,
    picks: [addPickBox(mmGroup, { w: 15.2, d: 7, layerKey: 'matmul', info: LAYER_INFO.get('matmul') })],
    h: mmH,
    targetH: mmH,
    label: makeLabel(mmDef.label, 'matmul'),
  })

  // 4. Transformer 块：2 行 × 3 列的方块组（q/k/v/out/FFN×2）
  const tfGroup = new THREE.Group()
  scene.add(tfGroup)
  const tfDef = LAYERS[3]
  const tfH = heightFor(tfDef.params, ratioMode.value)
  const tfTiles = [
    ['q_linear', -4.2, -1.5],
    ['k_linear', 0, -1.5],
    ['v_linear', 4.2, -1.5],
    ['out_linear', -4.2, 1.5],
    ['ffn.conv1', 0, 1.5],
    ['ffn.conv2', 4.2, 1.5],
  ]
  const tfPlates = tfTiles.map(([name, x, z]) => {
    const mesh = addBox(tfGroup, {
      w: 3.6,
      d: 2.6,
      h: tfH,
      x,
      z,
      category: 'matmul',
      info: {
        kind: 'module',
        key: `tile:${name}`,
        title: name,
        params: 1056,
        pct: 0.000407,
        shape: '32×32（weight）+ 32（bias）',
        role: 'Transformer 内部的线性层 / 1×1 conv 之一',
        modules: [],
      },
      layerKey: 'transformer',
    })
    return { mesh, params: tfDef.params, h: tfH, targetH: tfH }
  })
  layerRuntime.push({
    key: 'transformer',
    def: tfDef,
    group: tfGroup,
    plates: tfPlates,
    picks: [addPickBox(tfGroup, { w: 12.6, d: 6.2, layerKey: 'transformer', info: LAYER_INFO.get('transformer') })],
    h: tfH,
    targetH: tfH,
    label: makeLabel(tfDef.label, 'transformer'),
  })

  // 5. LayerNorm：极薄片
  const lnGroup = new THREE.Group()
  scene.add(lnGroup)
  const lnDef = LAYERS[4]
  const lnH = heightFor(lnDef.params, ratioMode.value)
  const lnPlate = addBox(lnGroup, {
    w: 11.5,
    d: 6,
    h: lnH,
    category: 'norm',
    info: LAYER_INFO.get('norm'),
    layerKey: 'norm',
  })
  layerRuntime.push({
    key: 'norm',
    def: lnDef,
    group: lnGroup,
    plates: [{ mesh: lnPlate, params: lnDef.params, h: lnH, targetH: lnH }],
    picks: [addPickBox(lnGroup, { w: 12.2, d: 6.6, layerKey: 'norm', info: LAYER_INFO.get('norm') })],
    h: lnH,
    targetH: lnH,
    label: makeLabel(lnDef.label, 'norm'),
  })

  // 6. 输出向量 → 660,000 候选
  const outGroup = new THREE.Group()
  scene.add(outGroup)
  const outDef = LAYERS[5]
  const outH = 0.32
  const outPlate = addBox(outGroup, {
    w: 2.4,
    d: 2.4,
    h: outH,
    category: 'other',
    info: LAYER_INFO.get('output'),
    layerKey: 'output',
  })
  const outLabel = makeLabel(outDef.label, 'output', 0.5)
  outLabel.position.set(0, ARROW_LEN, 0)
  outGroup.add(outLabel)
  const arrow = new THREE.ArrowHelper(
    new THREE.Vector3(0, 1, 0),
    new THREE.Vector3(0, outH, 0),
    ARROW_LEN - 1.2,
    colors.other,
    1.1,
    0.55
  )
  arrow.line.material.transparent = true
  arrow.line.material.opacity = 0.75
  outGroup.add(arrow)
  arrowHelper = arrow
  layerRuntime.push({
    key: 'output',
    def: outDef,
    group: outGroup,
    plates: [{ mesh: outPlate, params: 0, h: outH, targetH: outH }],
    picks: [addPickBox(outGroup, { w: 3.2, d: 3.2, layerKey: 'output', info: LAYER_INFO.get('output') })],
    h: outH,
    targetH: outH,
    label: outLabel,
    noSideLabel: true,
  })

  // 把常驻标签挂到各层组上；输出层的标签已经在 arrow 顶端
  for (const L of layerRuntime) {
    if (L.noSideLabel) continue
    L.label.position.set(LABEL_X, L.h / 2, 0)
    L.group.add(L.label)
  }
  syncLayerLabels()

  // 共享的边线材质
  edgeMat.opacity = 0.55
}

function initScene() {
  readColors()
  scene = new THREE.Scene()
  camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 4000)
  renderer = new THREE.WebGLRenderer({
    antialias: true,
    alpha: true,
    preserveDrawingBuffer: true,
    powerPreference: 'high-performance',
  })
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))
  renderer.setClearColor(0x000000, 0)
  renderer.domElement.style.display = 'block'
  canvasHostEl.value.appendChild(renderer.domElement)
  renderer.domElement.addEventListener('pointermove', onPointerMove)
  renderer.domElement.addEventListener('pointerdown', onPointerDown)
  renderer.domElement.addEventListener('pointerup', onPointerUp)
  renderer.domElement.addEventListener('pointerleave', onCanvasLeave)

  labelRenderer = new CSS2DRenderer()
  labelRenderer.domElement.className = 'm3d-css2d'
  labelRenderer.domElement.style.position = 'absolute'
  labelRenderer.domElement.style.inset = '0'
  labelRenderer.domElement.style.pointerEvents = 'none'
  canvasHostEl.value.appendChild(labelRenderer.domElement)

  edgeMat = new THREE.LineBasicMaterial({
    color: colors.edge,
    transparent: true,
    opacity: 0.55,
  })

  scene.add(new THREE.AmbientLight(0xffffff, 1.35))
  const dir = new THREE.DirectionalLight(0xffffff, 2.1)
  dir.position.set(46, 88, 66)
  scene.add(dir)

  boxGeom = new THREE.BoxGeometry(1, 1, 1)
  edgeGeom = new THREE.EdgesGeometry(boxGeom)

  buildScene()

  raycaster = new THREE.Raycaster()
  pointer = new THREE.Vector2()

  controls = new OrbitControls(camera, renderer.domElement)
  controls.enableDamping = true
  controls.dampingFactor = 0.08
  controls.enablePan = false
  controls.autoRotateSpeed = 0.55
  controls.rotateSpeed = 0.75
  controls.zoomSpeed = 0.9
  controls.addEventListener('start', () => {
    dragging = true
    camGoal = null
    updateAutoRotate()
  })
  controls.addEventListener('end', () => {
    dragging = false
    updateAutoRotate()
  })

  motionQuery = window.matchMedia('(prefers-reduced-motion: reduce)')
  reducedMotion = motionQuery.matches
  const onMotion = () => {
    reducedMotion = motionQuery.matches
    updateAutoRotate()
  }
  onMotionChange = onMotion
  if (motionQuery.addEventListener) motionQuery.addEventListener('change', onMotion)
  else if (motionQuery.addListener) motionQuery.addListener(onMotion)

  resize()
  if (typeof ResizeObserver !== 'undefined') {
    resizeObs = new ResizeObserver(resize)
    resizeObs.observe(stageEl.value)
  }
  fitCamera(true)
  // 首次进入：1.3s 内从 0 拉到默认 60%，提示「这摞板子可以拆开」；reduced-motion 下直接到终态。
  introStart = performance.now()
  if (reducedMotion) {
    easedExplode = explodePct.value / 100
    introActive = false
  } else {
    easedExplode = 0
    introActive = true
  }
  updateAutoRotate()
  lastT = performance.now()
  raf = requestAnimationFrame(tick)
}

function resize() {
  if (!renderer || !stageEl.value) return
  const w = Math.max(1, stageEl.value.clientWidth)
  const h = Math.max(1, stageEl.value.clientHeight)
  stageSize.value = { w, h }
  camera.aspect = w / h
  camera.updateProjectionMatrix()
  renderer.setSize(w, h, false)
  labelRenderer.setSize(w, h)
}

function updateAutoRotate() {
  if (!controls) return
  controls.autoRotate = !reducedMotion && !hoveringStage && !dragging && !camGoal
  if (rootEl.value) {
    rootEl.value.dataset.autoRotate = controls.autoRotate ? '1' : '0'
    rootEl.value.dataset.reducedMotion = reducedMotion ? '1' : '0'
  }
}

function fitCamera(instant) {
  if (!camera || !controls) return
  const top = targetTop()
  const centerY = top / 2
  const dist = (top / (2 * Math.tan((FOV * Math.PI) / 360))) * 1.12 + 8
  const dir = new THREE.Vector3(0.32, 0.18, 0.93).normalize()
  const pos = new THREE.Vector3(0, centerY, 0).addScaledVector(dir, dist)
  const target = new THREE.Vector3(0, centerY, 0)
  controls.minDistance = Math.max(24, top * 0.55)
  controls.maxDistance = Math.max(120, top * 4.5)
  if (instant || reducedMotion) {
    camera.position.copy(pos)
    controls.target.copy(target)
    controls.update()
    camGoal = null
  } else {
    camGoal = { pos, target }
    camEase = 0
    updateAutoRotate()
  }
}

function applyColors() {
  if (!scene) return
  for (const mesh of allMeshes) {
    const cat = mesh.userData.category
    if (mesh.material && mesh.material.color && colors[cat]) {
      mesh.material.color.set(colors[cat])
    }
  }
  if (edgeMat) edgeMat.color.set(colors.edge)
  const gather = layerRuntime.find((l) => l.key === 'gather')
  if (gather && gather.lineMat) gather.lineMat.color.set(colors.other)
  if (arrowHelper) {
    arrowHelper.line.material.color.set(colors.other)
    arrowHelper.cone.material.color.set(colors.other)
  }
  refreshHighlight()
}

function refreshHighlight() {
  if (!scene) return
  for (const mesh of allMeshes) {
    if (mesh.material && mesh.material.emissive) {
      mesh.material.emissive.setHex(0x000000)
      mesh.material.emissiveIntensity = 0
    }
  }
  const info = hovered.value || pinnedInfo.value
  if (!info) return
  let targets = []
  if (info.kind === 'layer') {
    targets = meshesByLayer.get(info.key) || []
  } else {
    const m = meshByInfoKey.get(info.key) || tableMeshes.get(info.title)
    if (m) targets = [m]
  }
  for (const m of targets) {
    if (m.material && m.material.emissive) {
      m.material.emissive.set(colors.highlight)
      m.material.emissiveIntensity = 0.32
    }
  }
}

function onPointerMove(e) {
  if (!renderer || !camera) return
  const rect = renderer.domElement.getBoundingClientRect()
  pointerPos.value = { x: e.clientX - rect.left, y: e.clientY - rect.top }
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1
  raycaster.setFromCamera(pointer, camera)
  const hits = raycaster.intersectObjects(pickables, false)
  const obj = hits.length ? hits[0].object : null
  hoverObj = obj
  hovered.value = obj ? obj.userData.info : null
  refreshHighlight()
}

function onCanvasLeave() {
  hovered.value = null
  hoverObj = null
  refreshHighlight()
}

function onPointerDown(e) {
  pointerDown = { x: e.clientX, y: e.clientY }
}

function onPointerUp(e) {
  if (!pointerDown) return
  const dx = e.clientX - pointerDown.x
  const dy = e.clientY - pointerDown.y
  pointerDown = null
  if (dx * dx + dy * dy > 25) return // 拖拽旋转，不算点击
  const rect = renderer.domElement.getBoundingClientRect()
  pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1
  pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1
  raycaster.setFromCamera(pointer, camera)
  const hits = raycaster.intersectObjects(pickables, false)
  pinnedInfo.value = hits.length ? hits[0].object.userData.info : null
  refreshHighlight()
}

function onStageEnter() {
  hoveringStage = true
  updateAutoRotate()
}

function onStageLeave() {
  hoveringStage = false
  hovered.value = null
  hoverObj = null
  refreshHighlight()
  updateAutoRotate()
}

/* ------------------------------------------------------------------ */
/* 每帧：高度缓动 → 堆叠 → 连线 → 渲染                                 */
/* ------------------------------------------------------------------ */

function stepLayout(dt) {
  const k = 1 - Math.exp(-7.5 * dt)
  if (introActive) {
    const t = Math.min(1, (performance.now() - introStart) / 1300)
    easedExplode = (explodePct.value / 100) * (1 - Math.pow(1 - t, 3))
    if (t >= 1) {
      introActive = false
      easedExplode = explodePct.value / 100
    }
  } else {
    easedExplode += ((explodePct.value / 100) - easedExplode) * k
    if (Math.abs(easedExplode - explodePct.value / 100) < 0.0005) {
      easedExplode = explodePct.value / 100
    }
  }

  // 高度缓动
  for (const L of layerRuntime) {
    if (L.key === 'embedding') {
      for (const p of L.plates) {
        p.h += (p.targetH - p.h) * k
        p.mesh.scale.y = Math.max(0.001, p.h)
        p.mesh.position.y = p.h / 2
      }
      L.h = Math.max(...L.plates.map((p) => p.h))
    } else {
      L.h += (L.targetH - L.h) * k
      for (const p of L.plates) {
        p.mesh.scale.y = Math.max(0.001, L.h)
        p.mesh.position.y = L.h / 2
      }
      for (const pick of L.picks) {
        const ph = Math.max(1.5, L.h)
        pick.scale.y = ph
        pick.position.y = ph / 2
      }
    }
    if (!L.noSideLabel) L.label.position.y = L.h / 2
  }

  // 堆叠
  let cursor = 0
  const gap = GAP_MAX * easedExplode
  for (let i = 0; i < layerRuntime.length; i += 1) {
    const L = layerRuntime[i]
    L.group.position.y = cursor
    L.base = cursor
    if (L.key !== 'output') L.label.position.y = L.h / 2
    cursor += L.h
    if (i < layerRuntime.length - 1) cursor += gap
  }
  const top = cursor + ARROW_LEN

  // gather 细连线：从每张表顶到连接带底面
  const gather = layerRuntime.find((l) => l.key === 'gather')
  const emb = layerRuntime.find((l) => l.key === 'embedding')
  if (gather && emb) {
    const pos = gather.linePositions
    const bandY = gather.base + 0.12
    for (let i = 0; i < emb.plates.length; i += 1) {
      const mesh = emb.plates[i].mesh
      const x = mesh.position.x
      const yTop = emb.base + emb.plates[i].h
      pos[i * 6 + 0] = x
      pos[i * 6 + 1] = yTop
      pos[i * 6 + 2] = 0
      pos[i * 6 + 3] = x
      pos[i * 6 + 4] = bandY
      pos[i * 6 + 5] = 0
    }
    gather.lineGeom.attributes.position.needsUpdate = true
    gather.lineGeom.computeBoundingSphere()
  }

  // 镜头缓动
  if (camGoal) {
    camEase = Math.min(1, camEase + dt * 1.8)
    const kk = 1 - Math.pow(1 - camEase, 3)
    camera.position.lerp(camGoal.pos, kk * 0.6)
    controls.target.lerp(camGoal.target, kk * 0.6)
    if (camera.position.distanceTo(camGoal.pos) < 0.35) {
      camera.position.copy(camGoal.pos)
      controls.target.copy(camGoal.target)
      camGoal = null
      updateAutoRotate()
    }
  }

  return top
}

function tick(now) {
  if (disposed) return
  const dt = Math.min(0.05, Math.max(0.001, (now - lastT) / 1000))
  lastT = now
  // 有些环境不会派发 matchMedia 的 change 事件；每帧对一次，保证系统偏好一变就停自转
  if (motionQuery && motionQuery.matches !== reducedMotion) {
    reducedMotion = motionQuery.matches
    updateAutoRotate()
  }
  const top = stepLayout(dt)
  controls.update()
  renderer.render(scene, camera)
  labelRenderer.render(scene, camera)
  frameNo += 1
  // 第 1/2 帧就写一次（无头浏览器只跑几帧也能被探针读到），之后每 12 帧刷新
  if ((frameNo <= 2 || frameNo % 12 === 0) && rootEl.value) {
    rootEl.value.dataset.renderCalls = String(renderer.info.render.calls)
    rootEl.value.dataset.canvasW = String(renderer.domElement.width)
    rootEl.value.dataset.canvasH = String(renderer.domElement.height)
    rootEl.value.dataset.sceneTop = top.toFixed(2)
    rootEl.value.dataset.explode = (easedExplode * 100).toFixed(1)
  }
  if (frameNo === 2) ready.value = true
  raf = requestAnimationFrame(tick)
}

/* ------------------------------------------------------------------ */
/* 交互入口                                                            */
/* ------------------------------------------------------------------ */

function setMode(mode) {
  if (mode === ratioMode.value) return
  ratioMode.value = mode
  const L = layerRuntime
  if (!L.length) return
  for (const layer of L) {
    if (layer.key === 'embedding') {
      for (const p of layer.plates) p.targetH = heightFor(p.params, mode)
      layer.targetH = Math.max(...layer.plates.map((p) => p.targetH))
    } else {
      layer.targetH = layerTargetHeight(layer.def, mode)
    }
  }
  syncLayerLabels()
  fitCamera(false)
  pinnedInfo.value = null
  refreshHighlight()
}

function onExplodeChange() {
  fitCamera(false)
}

// 用户一动滑杆就交给滑杆，别让首屏动画抢控制权
watch(explodePct, () => {
  introActive = false
})

function resetView() {
  fitCamera(false)
}

function selectLayerByKey(key) {
  const info = LAYER_INFO.get(key)
  if (!info) return
  pinnedInfo.value = info
  refreshHighlight()
}

function clearSelection() {
  pinnedInfo.value = null
  refreshHighlight()
}

/* ------------------------------------------------------------------ */
/* 生命周期                                                            */
/* ------------------------------------------------------------------ */

onMounted(async () => {
  if (typeof window === 'undefined' || !stageEl.value) return
  if (!detectWebGL()) {
    webglAvailable.value = false
    return
  }
  try {
    THREE = await import('three')
    ;({ OrbitControls } = await import('three/examples/jsm/controls/OrbitControls.js'))
    ;({ CSS2DRenderer, CSS2DObject } = await import('three/examples/jsm/renderers/CSS2DRenderer.js'))
  } catch (err) {
    console.warn('[model-3d] three 加载失败，改用静态图', err)
    webglAvailable.value = false
    return
  }
  if (disposed) return
  webglAvailable.value = true
  await nextTick()
  try {
    initScene()
  } catch (err) {
    console.warn('[model-3d] 3D 初始化失败，改用静态图', err)
    webglAvailable.value = false
  }
})

watch(isDark, async () => {
  await nextTick()
  requestAnimationFrame(() => {
    readColors()
    applyColors()
  })
})

let onMotionChange = null
onBeforeUnmount(() => {
  disposed = true
  if (raf) cancelAnimationFrame(raf)
  if (resizeObs) resizeObs.disconnect()
  if (motionQuery && onMotionChange) {
    if (motionQuery.removeEventListener) motionQuery.removeEventListener('change', onMotionChange)
    else if (motionQuery.removeListener) motionQuery.removeListener(onMotionChange)
  }
  if (renderer) {
    renderer.domElement.removeEventListener('pointermove', onPointerMove)
    renderer.domElement.removeEventListener('pointerdown', onPointerDown)
    renderer.domElement.removeEventListener('pointerup', onPointerUp)
    renderer.domElement.removeEventListener('pointerleave', onCanvasLeave)
  }
  if (controls) controls.dispose()
  controls = null
  if (scene) {
    scene.traverse((o) => {
      if (o.geometry && o.geometry !== boxGeom && o.geometry !== edgeGeom) o.geometry.dispose()
      if (o.material) {
        const mats = Array.isArray(o.material) ? o.material : [o.material]
        for (const m of mats) m.dispose()
      }
    })
  }
  if (boxGeom) boxGeom.dispose()
  if (edgeGeom) edgeGeom.dispose()
  if (labelRenderer && labelRenderer.domElement) labelRenderer.domElement.remove()
  if (renderer) {
    renderer.dispose()
    renderer.domElement.remove()
  }
  tableMeshes = new Map()
  meshByInfoKey.clear()
  meshesByLayer = new Map()
  allMeshes = []
  pickables = []
  layerRuntime.length = 0
})
</script>

<template>
  <div
    ref="rootEl"
    class="llmrec-3d"
    :data-ratio="ratioMode"
    :data-webgl="webglAvailable === false ? 'fallback' : 'ok'"
  >
    <div v-if="webglAvailable !== false" class="m3d-toolbar">
      <div class="m3d-modes" role="group" aria-label="板子高度比例模式">
        <button
          type="button"
          class="chart-btn"
          :class="{ 'is-active': ratioMode === 'real' }"
          :aria-pressed="ratioMode === 'real'"
          @click="setMode('real')"
        >
          真实比例
        </button>
        <button
          type="button"
          class="chart-btn"
          :class="{ 'is-active': ratioMode === 'log' }"
          :aria-pressed="ratioMode === 'log'"
          @click="setMode('log')"
        >
          对数比例
        </button>
      </div>

      <label class="m3d-slider">
        <span class="m3d-slider__label">拆开</span>
        <input
          v-model.number="explodePct"
          type="range"
          min="0"
          max="100"
          step="1"
          aria-label="拆开程度"
          @change="onExplodeChange"
        />
        <span class="m3d-slider__val">{{ explodePct }}%</span>
      </label>

      <button type="button" class="chart-btn" @click="resetView">重置视角</button>
    </div>

    <p v-if="webglAvailable !== false" class="m3d-hint">
      真实比例 = 高度等比，embedding 一柱擎天、其余薄如纸（这是 99.9876% 的真相）；
      对数比例 = 高度取 log，看层怎么串起来。
    </p>

    <div
      ref="stageEl"
      class="m3d-stage"
      role="img"
      aria-label="可交互的 3D 模型拆解图：自下而上 embedding 查表、gather/concat、itemdnn/userdnn、Transformer、LayerNorm、输出与 660,000 候选；可拖动旋转、滚轮缩放、拆开各层"
      @pointerenter="onStageEnter"
      @pointerleave="onStageLeave"
    >
      <div v-if="webglAvailable !== false" ref="canvasHostEl" class="m3d-canvas"></div>

      <div v-if="webglAvailable === false" class="m3d-fallback">
        <p class="m3d-fallback__msg">
          你的浏览器不支持 WebGL，已切换为静态图。
        </p>
        <svg
          class="m3d-fallback__svg"
          :viewBox="`0 0 ${FALLBACK.width} ${FALLBACK.height}`"
          role="img"
          aria-label="模型层叠侧视图：embedding 查表 24 张表、gather、itemdnn/userdnn、Transformer、LayerNorm，末端指向 660,000 个候选"
        >
          <text x="24" y="26" class="m3d-svg-title">静态侧视图（对数比例，数字仍为真实值）</text>
          <rect
            v-for="bar in FALLBACK.bars"
            :key="bar.name"
            :x="bar.x"
            :y="bar.y"
            :width="bar.w"
            :height="bar.h"
            rx="1.5"
            class="m3d-svg-embedding"
          />
          <template v-for="g in FALLBACK.groups" :key="g.key">
            <rect
              v-if="g.fill !== 'none'"
              :x="g.x"
              :y="g.y"
              :width="g.w"
              :height="g.h"
              rx="2"
              :class="`m3d-svg-${g.fill}`"
            />
            <line
              v-if="g.key === 'arrow'"
              :x1="g.x + g.w / 2"
              :y1="g.y + g.h"
              :x2="g.x + g.w / 2"
              :y2="g.y"
              class="m3d-svg-arrow"
            />
            <text
              :x="g.key === 'embedding' ? 330 : 228"
              :y="g.labelY"
              class="m3d-svg-label"
            >{{ g.label }}</text>
            <text
              v-if="g.sub"
              :x="g.key === 'embedding' ? 330 : 228"
              :y="g.labelY + 14"
              class="m3d-svg-sub"
            >{{ g.sub }}</text>
          </template>
        </svg>
      </div>

      <div v-if="!ready && webglAvailable !== false" class="m3d-loading">
        正在加载 3D 场景…
      </div>

      <div v-if="active" class="m3d-tip" :class="{ 'is-pinned': showPinnedTip }" :style="tipStyle">
        <div class="m3d-tip__head">
          <span class="m3d-tip__title">{{ active.title }}</span>
          <span v-if="showPinnedTip" class="m3d-tip__pin">已固定</span>
        </div>
        <div class="m3d-tip__row">
          <span>参数量</span>
          <b>{{ fmtNum(active.params) }}</b>
          <span class="m3d-tip__pct">{{ fmtPct(active.pct) }}</span>
        </div>
        <div class="m3d-tip__row">
          <span>形状</span>
          <span>{{ active.shape }}</span>
        </div>
        <div class="m3d-tip__row">
          <span>forward</span>
          <span>{{ active.role }}</span>
        </div>
        <div v-if="active.modules && active.modules.length" class="m3d-tip__mods">
          <div v-for="m in active.modules" :key="m.name" class="m3d-tip__mod">
            <b>{{ m.name }}</b>
            <span>{{ fmtNum(m.params) }} 参数 · {{ fmtPct(m.pct) }}</span>
            <div class="m3d-tip__mod-shape">形状 {{ m.shape }}</div>
            <div>{{ m.role }}</div>
          </div>
        </div>
        <div class="m3d-tip__source">数据：{{ DATA_SOURCE.file }}</div>
      </div>
    </div>

    <p class="m3d-note">{{ modeNote }}</p>

    <div class="m3d-legend" aria-hidden="true">
      <span class="m3d-legend__item m3d-legend__item--embedding">embedding 查表</span>
      <span class="m3d-legend__item m3d-legend__item--matmul">矩阵乘 / Transformer</span>
      <span class="m3d-legend__item m3d-legend__item--norm">LayerNorm</span>
      <span class="m3d-legend__item m3d-legend__item--other">连接 / 输出</span>
      <span class="m3d-legend__hint">拖拽旋转 · 滚轮缩放 · 悬停或点击看数字</span>
    </div>

    <p class="m3d-footnote">
      候选池 {{ fmtInt.format(CANDIDATES) }} 个来自
      <code>docs/NOTES_official_1m.md</code> §1（JSON 未记录该字段）；
      其余参数量、占比、形状、FLOPs 全部读自
      <code>{{ DATA_SOURCE.file }}</code>（生成为 {{ DATA_SOURCE.generated_at }}）。
    </p>
  </div>
</template>
