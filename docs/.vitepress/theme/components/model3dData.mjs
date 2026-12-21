/**
 * 3D「拆解图」的数据层。
 *
 * 唯一数据源：analysis/model_anatomy.json（本次实测产物）。
 * 这里不手写任何参数量 / 占比 / 形状，全部现算或直接引用 JSON 字段；
 * 唯一的例外是候选池 660,000，JSON 没记这个字段，出处写在下面对应常量上。
 */
import anatomy from '../../../../analysis/model_anatomy.json'

export const TOTAL = anatomy.total_params
/** 候选池不是本次 anatomy 脚本的产物；出处：docs/NOTES_official_1m.md §1（候选池 660,000）。 */
export const CANDIDATES = 660000

const P = anatomy.param_split
const G = anatomy.groups
const fmtInt = new Intl.NumberFormat('zh-CN')

export { fmtInt }

export function fmtNum(n) {
  return fmtInt.format(n)
}

/** 和页面表格口径一致：大数 4 位小数，小于 0.001% 给 6 位。 */
export function fmtPct(p) {
  if (!Number.isFinite(p)) return '—'
  if (p === 0) return '0%'
  return `${p >= 0.001 ? p.toFixed(4) : p.toFixed(6)}%`
}

export function shortNum(n) {
  if (n >= 1e8) return `${(n / 1e8).toFixed(2)} 亿`
  if (n >= 1e4) return `${(n / 1e4).toFixed(1)} 万`
  return fmtInt.format(n)
}

function pctOf(n) {
  return (n / TOTAL) * 100
}

const byName = new Map(anatomy.by_module.map((m) => [m.name, m]))
const weight = (name) => byName.get(name)

/* FLOPs：JSON 里是原始计数（counter_per_module_top + 两项解析补齐），百分比在这里现算。 */
const FLOPS = anatomy.flops_B2048
const FLOP_TOTAL = FLOPS.total_flops

function flopCount(moduleName) {
  const row = FLOPS.counter_per_module_top.find((r) => r.module === moduleName)
  return row ? row.flops : null
}

function flopText(flops) {
  if (flops == null) return '未测'
  return `${((flops / FLOP_TOTAL) * 100).toFixed(3)}%`
}

/* ------------------------------------------------------------------ */
/* embedding 查表区：3 张 token 表 + 21 张 sparse 表                    */
/* ------------------------------------------------------------------ */

const coreTables = ['item_emb', 'user_emb', 'pos_emb'].map((name) => ({
  name,
  row: weight(`${name}.weight`),
  out: anatomy.feat2emb_chain.modules[name].out_shape,
}))

const sparseTables = anatomy.by_module
  .filter((m) => /^sparse_emb\.\d+\.weight$/.test(m.name))
  .map((m) => {
    const id = m.name.split('.')[1]
    return {
      name: `sparse_emb.${id}`,
      row: m,
      out: anatomy.sparse_emb_out_shapes[`sparse_emb.${id}`] || null,
    }
  })
  .sort((a, b) => b.row.numel - a.row.numel)

export const EMBEDDING_TABLES = [...coreTables, ...sparseTables].map((t) => {
  const [rows, dim] = t.row.shape
  const arrayDim = Array.isArray(t.out) && t.out.length === 4 ? t.out[2] : null
  return {
    name: t.name,
    id: t.name.replace('sparse_emb.', ''),
    rows,
    dim,
    arrayDim,
    params: t.row.numel,
    pct: pctOf(t.row.numel),
    shape: arrayDim
      ? `${rows}×${dim} → [B,L,${arrayDim},${dim}] → sum(2) → [B,L,${dim}]`
      : `${rows}×${dim} → [B,L,${dim}]`,
    role: arrayDim
      ? 'Embedding 查表（array）：[B,L,A] → [B,L,A,32]，再 sum(2)；只 gather，不做乘法'
      : 'Embedding 查表：[B,L] index → [B,L,32]；只 gather，不做乘法',
    isArray: !!arrayDim,
  }
})

const tableByName = new Map(EMBEDDING_TABLES.map((t) => [t.name, t]))

/** 单张表的 tooltip 数据（悬停/点击某块板子时用）。 */
export function tableInfo(name) {
  const t = tableByName.get(name)
  if (!t) return null
  return {
    kind: 'table',
    key: `table:${t.name}`,
    title: t.name,
    params: t.params,
    pct: t.pct,
    shape: t.shape,
    role: t.role,
    modules: [],
  }
}

/* ------------------------------------------------------------------ */
/* 矩阵乘 / norm / 连接 / 输出：逐模块字段全部取自 JSON                  */
/* ------------------------------------------------------------------ */

const itemdnnWeight = weight('itemdnn.weight')
const userdnnWeight = weight('userdnn.weight')
const embTransformWeight = weight('emb_transform.81.weight')
const qWeight = weight('attention_layers.0.q_linear.weight')
const convWeight = weight('forward_layers.0.conv1.weight')

const ITEMDNN_FLOPS = flopCount('BaselineModel.itemdnn')
const USERDNN_FLOPS = flopCount('BaselineModel.userdnn')
const ATTENTION_FLOPS = flopCount('BaselineModel.attention_layers.0')
const SDPA_FLOPS = FLOPS.sdpa_analytic_flops
const EMB_TRANSFORM_FLOPS = flopCount('BaselineModel.emb_transform.81')
const FFN_FLOPS = flopCount('BaselineModel.forward_layers.0')
const attentionFlops = ATTENTION_FLOPS + SDPA_FLOPS

function mod({ name, params, pct, shape, role }) {
  return { name, params, pct, shape, role }
}

const MOD_ITEMDNN = mod({
  name: 'itemdnn',
  params: G.itemdnn.numel,
  pct: G.itemdnn.pct,
  shape: `${itemdnnWeight.shape[0]}×${itemdnnWeight.shape[1]}（weight）+ 32（bias）`,
  role: `Linear 480→32 + ReLU；seq / pos / neg 各算一次，占前向 FLOPs ${flopText(ITEMDNN_FLOPS)}`,
})

const MOD_USERDNN = mod({
  name: 'userdnn',
  params: G.userdnn.numel,
  pct: G.userdnn.pct,
  shape: `${userdnnWeight.shape[0]}×${userdnnWeight.shape[1]}（weight）+ 32（bias）`,
  role: `Linear 288→32 + ReLU；占前向 FLOPs ${flopText(USERDNN_FLOPS)}`,
})

const MOD_EMB_TRANSFORM = mod({
  name: 'emb_transform.81',
  params: G.emb_transform.numel,
  pct: G.emb_transform.pct,
  shape: `${embTransformWeight.shape[0]}×${embTransformWeight.shape[1]}（weight）+ 32（bias）`,
  role: `多模态特征 81 的 32→32 线性层；本实现里 81 恒为零，只输出 bias；FLOPs ${flopText(EMB_TRANSFORM_FLOPS)}`,
})

const MOD_ATTENTION = mod({
  name: 'attention_layers.0（q / k / v / out）',
  params: G.attention.numel,
  pct: G.attention.pct,
  shape: `4 × (${qWeight.shape[0]}×${qWeight.shape[1]} + 32)`,
  role: `1 层 1 头 self-attention，hidden 32、因果掩码；4 个线性层 + SDPA 合计 FLOPs ${((attentionFlops / FLOP_TOTAL) * 100).toFixed(3)}%`,
})

const MOD_FFN = mod({
  name: 'forward_layers.0（FFN）',
  params: G.ffn.numel,
  pct: G.ffn.pct,
  shape: `2 × (${convWeight.shape.join('×')} + 32)`,
  role: `PointWiseFeedForward：2 个 1×1 Conv1d，形状 [B,L,32] 不变；FLOPs ${flopText(FFN_FLOPS)}`,
})

const MOD_NORM = mod({
  name: 'attention_layernorms.0 / forward_layernorms.0 / last_layernorm',
  params: G.norm.numel,
  pct: G.norm.pct,
  shape: '3 × (32 weight + 32 bias)',
  role: '逐元素缩放（weight / bias 各 32），不是矩阵乘',
})

const MOD_GATHER = mod({
  name: 'gather + concat',
  params: 0,
  pct: 0,
  shape: '22 个特征 index → 每特征 [B,L,32]；item 15 槽 × 32 = 480 / user 9 槽 × 32 = 288',
  role: '按 index 查表后拼接，无可训练权重；形状来自 feat2emb_chain 的前向 hook',
})

const MOD_OUTPUT = mod({
  name: '输出向量 → 点积打分',
  params: 0,
  pct: 0,
  shape: `[B,L,32] → 末位 [B,32] → [B,${fmtNum(CANDIDATES)}] 分数`,
  role: '取末位向量与 660,000 个候选做内积，只打分、不产生参数',
})

const matmulParams =
  MOD_ITEMDNN.params + MOD_USERDNN.params + MOD_EMB_TRANSFORM.params
const transformerParams = MOD_ATTENTION.params + MOD_FFN.params

/* ------------------------------------------------------------------ */
/* 六个可拆解的层（自下而上）                                           */
/* ------------------------------------------------------------------ */

const embeddingTop3 = ['item_emb', 'sparse_emb.121', 'user_emb']
  .map((n) => tableByName.get(n))
  .filter(Boolean)

const embeddingTop3Params = embeddingTop3.reduce((s, t) => s + t.params, 0)
const embeddingRest = EMBEDDING_TABLES.length - embeddingTop3.length
const embeddingRestParams = P.embedding_params - embeddingTop3Params

export const LAYERS = [
  {
    key: 'embedding',
    category: 'embedding',
    title: 'embedding 查表区（24 张表）',
    params: P.embedding_params,
    pct: P.embedding_pct,
    shape: `item ${coreTables[0].row.shape[0]}×32 / user ${coreTables[1].row.shape[0]}×32 / pos ${coreTables[2].row.shape[0]}×32 / 21 张 sparse`,
    role: '按 index 逐特征查表；22 个特征 index 只做 gather，不做矩阵乘。表大不等于算得多。',
    modules: [
      ...embeddingTop3.map((t) => ({
        name: t.name,
        params: t.params,
        pct: t.pct,
        shape: t.shape,
        role: t.role,
      })),
      {
        name: `其余 ${embeddingRest} 张表（pos_emb + ${embeddingRest - 1} 张 sparse）`,
        params: embeddingRestParams,
        pct: pctOf(embeddingRestParams),
        shape: '21 张 sparse 表合计 + pos_emb 203×32',
        role: '同样是查表；单张很小，但在真实比例下加起来也只有 item_emb 的零头',
      },
    ],
    label: `embedding · ${fmtNum(P.embedding_params)}（${fmtPct(P.embedding_pct)}）`,
    tables: EMBEDDING_TABLES,
  },
  {
    key: 'gather',
    category: 'other',
    title: 'gather + concat',
    params: 0,
    pct: 0,
    shape: MOD_GATHER.shape,
    role: MOD_GATHER.role,
    modules: [MOD_GATHER],
    label: 'gather + concat · 0 参数',
  },
  {
    key: 'matmul',
    category: 'matmul',
    title: 'itemdnn + userdnn（+ emb_transform）',
    params: matmulParams,
    pct: pctOf(matmulParams),
    shape: `itemdnn ${itemdnnWeight.shape.join('×')} / userdnn ${userdnnWeight.shape.join('×')} / emb_transform ${embTransformWeight.shape.join('×')}`,
    role: '宽表压回 32 维：itemdnn 480→32、userdnn 288→32（+ ReLU）；emb_transform 只处理多模态 81。',
    modules: [MOD_ITEMDNN, MOD_USERDNN, MOD_EMB_TRANSFORM],
    label: 'itemdnn 32×480 / userdnn 32×288',
  },
  {
    key: 'transformer',
    category: 'matmul',
    title: 'Transformer 块（1 层 1 头）',
    params: transformerParams,
    pct: pctOf(transformerParams),
    shape: '4 × (32×32) 线性层 + 2 × (32×32×1, k=1) Conv1d；hidden 32、1 头',
    role: 'q / k / v / out 四个线性层 + FFN 两个 1×1 conv；因果掩码，形状始终 [B,L,32]。',
    modules: [MOD_ATTENTION, MOD_FFN],
    label: 'Transformer · 1 层 1 头 · hidden 32',
  },
  {
    key: 'norm',
    category: 'norm',
    title: 'LayerNorm（3 个）',
    params: G.norm.numel,
    pct: G.norm.pct,
    shape: MOD_NORM.shape,
    role: MOD_NORM.role,
    modules: [MOD_NORM],
    label: `LayerNorm × 3 · ${fmtNum(G.norm.numel)}`,
  },
  {
    key: 'output',
    category: 'other',
    title: '输出向量 → 与候选点积',
    params: 0,
    pct: 0,
    shape: MOD_OUTPUT.shape,
    role: MOD_OUTPUT.role,
    modules: [MOD_OUTPUT],
    label: `→ ${fmtNum(CANDIDATES)} 候选`,
  },
]

export const LAYER_BY_KEY = new Map(LAYERS.map((l) => [l.key, l]))

/** 校验：三层加起来必须等于 total_params，防止 JSON 改版后图悄悄画错。 */
export const PARAM_CHECK = {
  embedding: P.embedding_params,
  matmul: P.matmul_weight_params,
  norm: P.norm_params,
  sum: P.embedding_params + P.matmul_weight_params + P.norm_params,
  total: TOTAL,
}

/* 拆解图里六层合计（matmul 被拆成 matmul + transformer 两层） */
export const STACK_PARAMS = LAYERS.reduce((s, l) => s + l.params, 0)

/* ------------------------------------------------------------------ */
/* WebGL 不可用时的静态 SVG 侧视图（同样由上面的数字生成）              */
/* ------------------------------------------------------------------ */

const LOG_H = (n) =>
  Math.max(4.5, (Math.log10(Math.max(n, 1)) - 2) * 14 + 8)

const embeddingBarMax = Math.max(
  ...EMBEDDING_TABLES.map((t) => LOG_H(t.params)),
)

const svgBars = EMBEDDING_TABLES.map((t, i) => ({
  x: 24 + i * 12.4,
  y: 0, // 运行时按底边反推
  w: 10.4,
  h: Math.max(4, LOG_H(t.params) * 0.62),
  fill: 'embedding',
  name: t.name,
}))

/* 从底边 386 往上摞；embedding 是一排板子，其它层是横板。 */
let svgCursor = 386
const svgGroups = []

const embTop = svgCursor - embeddingBarMax
for (const bar of svgBars) bar.y = svgCursor - bar.h
svgGroups.push({
  key: 'embedding',
  x: 24,
  y: embTop,
  w: 288,
  h: embeddingBarMax,
  fill: 'none',
  labelY: embTop + embeddingBarMax / 2,
  label: `embedding 24 张表 · ${fmtNum(P.embedding_params)}（${fmtPct(P.embedding_pct)}）`,
  sub: '每块板高 ∝ 该表参数量',
})
svgCursor = embTop - 12

for (const layer of LAYERS.slice(1)) {
  const h = layer.key === 'gather' ? 5 : Math.max(6, LOG_H(layer.params) * 0.62)
  const y = svgCursor - h
  svgGroups.push({
    key: layer.key,
    x: 24,
    y,
    w: layer.key === 'matmul' ? 190 : layer.key === 'transformer' ? 150 : 110,
    h,
    fill: layer.category,
    labelY: y + h / 2,
    label: layer.label,
    sub: layer.key === 'output' ? '' : `${fmtNum(layer.params)} 参数`,
  })
  svgCursor = y - 12
}

svgGroups.push({
  key: 'arrow',
  x: 24,
  y: svgCursor - 46,
  w: 10,
  h: 40,
  fill: 'other',
  labelY: svgCursor - 38,
  label: `→ ${fmtNum(CANDIDATES)} 个候选`,
  sub: `[B,${fmtNum(CANDIDATES)}] 分数`,
})

export const FALLBACK = {
  width: 680,
  height: 420,
  bars: svgBars,
  groups: svgGroups,
  total: TOTAL,
}

/* 供组件 / 探针调试：一眼看出数据是否一致。 */
export const DATA_SOURCE = {
  file: 'analysis/model_anatomy.json',
  generated_at: anatomy.generated_at,
  total: TOTAL,
}
