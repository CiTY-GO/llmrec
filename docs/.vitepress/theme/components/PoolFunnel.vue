<script setup>
/**
 * 候选池漏斗：660,000 → warm / cold → test 用户 → 池内用户。
 *
 * 数据：docs/NOTES_official_1m.md §1
 * 注意：前三段是「候选条目数」，后两段是「评测用户数」，单位不同，
 * 这张图用来理解「哪些东西被算进来了」，不能当比例漏斗读。
 */
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'
import { COVERAGE, POOL, SPLIT } from '../../site-data/metrics.mjs'
import { echarts, PALETTE } from './chartBase.mjs'

const { isDark } = useData()
const host = ref(null)

let chart = null
let resizeObs = null
let narrow = false

const fmtInt = new Intl.NumberFormat('zh-CN')

const STAGES = [
  {
    name: '候选池 660,000',
    value: POOL.total,
    unit: '候选条目',
    desc: 'candidate.parquet 全量候选，评测时的检索空间',
  },
  {
    name: 'warm 511,029（77.4%）',
    value: POOL.warm,
    unit: '候选条目',
    desc: 're-id > 0，可走与训练完全一致的表驱动编码路径',
  },
  {
    name: 'cold 148,971（22.57%）',
    value: POOL.cold,
    unit: '候选条目',
    desc: 're-id = 0，没有训练侧特征，只能回退到 dict 版编码',
  },
  {
    name: `test 用户 19,602`,
    value: SPLIT.test,
    unit: '评测用户',
    desc: '按 user_id blake2b 哈希 96/2/2 切出来后的一次性测试集',
  },
  {
    name: `目标在池内 ${fmtInt.format(COVERAGE.testPoolUsers)}（80.75%）`,
    value: COVERAGE.testPoolUsers,
    unit: '评测用户',
    desc: '库外 3,774 个用户的目标不在候选池里，strict 口径下必然算未命中',
  },
]

function stageColors() {
  const c = isDark.value ? PALETTE.dark : PALETTE.light
  return [
    c.strict,
    '#3b82f6',
    isDark.value ? '#f59e0b' : '#f59e0b',
    isDark.value ? '#22d3ee' : '#0e7490',
    c.pool,
  ]
}

function buildOption() {
  const c = isDark.value ? PALETTE.dark : PALETTE.light
  const colors = stageColors()
  const labelPos = narrow ? 'inside' : 'right'

  return {
    animationDuration: 500,
    tooltip: {
      trigger: 'item',
      backgroundColor: c.tooltipBg,
      borderColor: c.tooltipBorder,
      borderWidth: 1,
      textStyle: { color: c.textStrong, fontSize: 12 },
      formatter: (p) => {
        const s = STAGES[p.dataIndex]
        return [
          `<b>${p.name}</b>`,
          `${fmtInt.format(s.value)} ${s.unit}`,
          `<span style="opacity:.72">${s.desc}</span>`,
        ].join('<br/>')
      },
    },
    series: [
      {
        type: 'funnel',
        sort: 'none',
        left: narrow ? '6%' : '4%',
        width: narrow ? '88%' : '58%',
        top: 10,
        bottom: 10,
        minSize: '20%',
        maxSize: '100%',
        gap: 3,
        funnelAlign: 'center',
        label: {
          position: labelPos,
          color: narrow ? '#fff' : c.text,
          fontSize: narrow ? 11 : 12,
          formatter: narrow
            ? (p) => `${STAGES[p.dataIndex].value >= 100000 ? '' : p.name}`
            : '{b}',
          lineHeight: 16,
        },
        labelLine: {
          show: !narrow,
          length: 10,
          lineStyle: { color: c.axis },
        },
        itemStyle: {
          borderWidth: 0,
          opacity: 0.92,
        },
        emphasis: {
          label: { fontWeight: 600 },
          itemStyle: { opacity: 1 },
        },
        data: STAGES.map((s, i) => ({
          name: s.name,
          value: s.value,
          itemStyle: { color: colors[i] },
        })),
      },
    ],
  }
}

function render() {
  if (!host.value) return
  narrow = host.value.clientWidth < 620
  if (!chart) chart = echarts.init(host.value, null, { renderer: 'canvas' })
  chart.setOption(buildOption(), true)
}

function onResize() {
  if (!host.value) return
  const nextNarrow = host.value.clientWidth < 620
  if (chart) chart.resize()
  if (nextNarrow !== narrow) render()
}

onMounted(() => {
  render()
  if (typeof ResizeObserver !== 'undefined') {
    resizeObs = new ResizeObserver(onResize)
    resizeObs.observe(host.value)
  }
})
watch(isDark, render)
onBeforeUnmount(() => {
  if (resizeObs) resizeObs.disconnect()
  if (chart) chart.dispose()
  chart = null
})
</script>

<template>
  <div ref="host" class="llmrec-chart--small" />
  <p class="chart-caption">
    数据全部来自 <code>docs/NOTES_official_1m.md</code> §1。前两段是候选条目、后两段是评测用户，
    <strong>单位不同</strong>：这张图的用途是看清「谁进了评测、谁被丢了」，不是算比例。
    库外 3,774 人的目标根本不在池里，strict 口径会把他们直接记成未命中。
  </p>
</template>