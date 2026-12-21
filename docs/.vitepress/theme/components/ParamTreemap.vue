<script setup>
/**
 * 参数量 treemap：面积 = 参数量，按 module 展示 259.7M 的构成。
 *
 * 数据：analysis/model_anatomy.json → docs/.vitepress/site-data/model-anatomy.mjs
 * 交互：悬停显示参数量与占比；跟随暗色主题；宽度自适应。
 * 注意：矩阵乘权重只有 32,032（0.0123%），在这个比例尺下不到 0.1px——
 *       不是没画，是画了也看不见，这正是本页要说明的事。
 */
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'
import { TREEMAP } from '../../site-data/model-anatomy.mjs'
import { echarts, PALETTE } from './chartBase.mjs'

const { isDark } = useData()
const host = ref(null)

let chart = null
let resizeObs = null

const fmtInt = new Intl.NumberFormat('zh-CN')

const COLORS = {
  light: {
    item_emb: '#1d4ed8',
    sparse_emb121: '#0e7490',
    user_emb: '#7c3aed',
    small: ['#0891b2', '#64748b', '#94a3b8', '#cbd5e1'],
    pos: '#e2e8f0',
    matmul: '#ea580c',
    norm: '#a16207',
    border: '#ffffff',
  },
  dark: {
    item_emb: '#3b82f6',
    sparse_emb121: '#22d3ee',
    user_emb: '#a78bfa',
    small: ['#0e7490', '#94a3b8', '#64748b', '#475569'],
    pos: '#334155',
    matmul: '#fb923c',
    norm: '#fbbf24',
    border: '#1b1b1f',
  },
}

function colorFor(item, i) {
  const c = isDark.value ? COLORS.dark : COLORS.light
  if (item.kind === 'matmul') return c.matmul
  if (item.kind === 'norm') return c.norm
  if (item.name === 'item_emb') return c.item_emb
  if (item.name === 'sparse_emb.121') return c.sparse_emb121
  if (item.name === 'user_emb') return c.user_emb
  if (item.name === 'pos_emb') return c.pos
  return c.small[Math.min(3, Math.max(0, i - 3))]
}

function buildOption() {
  const c = isDark.value ? COLORS.dark : COLORS.light
  const p = isDark.value ? PALETTE.dark : PALETTE.light

  return {
    animationDuration: 500,
    tooltip: {
      trigger: 'item',
      backgroundColor: p.tooltipBg,
      borderColor: p.tooltipBorder,
      borderWidth: 1,
      textStyle: { color: p.textStrong, fontSize: 12 },
      formatter: (params) => {
        const d = params.data || {}
        return [
          `<b>${d.name}</b>`,
          `${fmtInt.format(d.value)} 个参数`,
          `占总参数 ${d.pct}%`,
        ].join('<br/>')
      },
    },
    series: [
      {
        type: 'treemap',
        width: '100%',
        height: '100%',
        top: 2,
        left: 0,
        right: 0,
        bottom: 2,
        roam: false,
        nodeClick: false,
        breadcrumb: { show: false },
        itemStyle: {
          borderColor: c.border,
          borderWidth: 2,
          gapWidth: 2,
        },
        label: {
          show: true,
          color: '#ffffff',
          fontSize: 12,
          lineHeight: 16,
          textShadowColor: 'rgba(0,0,0,0.35)',
          textShadowBlur: 2,
          formatter: (params) => {
            const d = params.data || {}
            if (d.pct < 5) return ''
            return `${d.name}\n${d.pct}%`
          },
        },
        emphasis: {
          label: { fontWeight: 600 },
          itemStyle: { borderColor: p.strict, borderWidth: 2 },
        },
        data: TREEMAP.map((d, i) => ({
          name: d.name,
          value: d.value,
          pct: d.pct,
          kind: d.kind,
          itemStyle: { color: colorFor(d, i) },
        })),
      },
    ],
  }
}

function render() {
  if (!host.value) return
  if (!chart) chart = echarts.init(host.value, null, { renderer: 'canvas' })
  chart.setOption(buildOption(), true)
  if (!resizeObs && typeof ResizeObserver !== 'undefined') {
    resizeObs = new ResizeObserver(() => chart && chart.resize())
    resizeObs.observe(host.value)
  }
}

onMounted(render)
watch(isDark, render)
onBeforeUnmount(() => {
  if (resizeObs) resizeObs.disconnect()
  if (chart) chart.dispose()
  chart = null
})
</script>

<template>
  <div ref="host" class="llmrec-chart llmrec-chart--anatomy" role="img"
       aria-label="参数量 treemap：item_emb 约 59%，sparse_emb.121 约 26%，user_emb 约 12%，其余合计不到 3%" />
</template>