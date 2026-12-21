<script setup>
/**
 * Top 10 参数量的横向条形图。横轴用对数刻度：线性刻度下第 4 名以后全是 0。
 *
 * 数据：analysis/model_anatomy.json → docs/.vitepress/site-data/model-anatomy.mjs
 */
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'
import { TOP10 } from '../../site-data/model-anatomy.mjs'
import { echarts, PALETTE } from './chartBase.mjs'

const { isDark } = useData()
const host = ref(null)

let chart = null
let resizeObs = null

const fmtInt = new Intl.NumberFormat('zh-CN')

function shortNum(v) {
  if (v >= 1e8) return `${(v / 1e8).toFixed(2)} 亿`
  if (v >= 1e4) return `${(v / 1e4).toFixed(1)} 万`
  return fmtInt.format(v)
}

function buildOption() {
  const p = isDark.value ? PALETTE.dark : PALETTE.light
  const barColor = isDark.value ? '#7aa2f7' : '#2563eb'

  return {
    animationDuration: 420,
    grid: { left: 8, right: 118, top: 12, bottom: 8, containLabel: true },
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
          `形状 ${d.shape}`,
          `${fmtInt.format(d.value)} 个参数（${d.pct}%）`,
        ].join('<br/>')
      },
    },
    xAxis: {
      type: 'log',
      min: 10000,
      max: 2e8,
      name: '参数量（对数刻度）',
      nameTextStyle: { color: p.text, fontSize: 11, align: 'left' },
      nameGap: 12,
      axisLine: { show: false },
      axisTick: { show: false },
      splitLine: { lineStyle: { color: p.axis } },
      axisLabel: {
        color: p.text,
        fontSize: 11,
        formatter: (v) => shortNum(v),
      },
    },
    yAxis: {
      type: 'category',
      inverse: true,
      data: TOP10.map((d) => d.name.replace(/\.weight$/, '')),
      axisLine: { lineStyle: { color: p.axis } },
      axisTick: { show: false },
      axisLabel: {
        color: p.text,
        fontSize: 11,
        width: 128,
        overflow: 'truncate',
      },
    },
    series: [
      {
        type: 'bar',
        barMaxWidth: 16,
        itemStyle: { color: barColor, borderRadius: [0, 4, 4, 0] },
        label: {
          show: true,
          position: 'right',
          color: p.text,
          fontSize: 10,
          formatter: (params) => {
            const d = params.data || {}
            return `${shortNum(d.value)}（${d.pct}%）`
          },
        },
        data: TOP10.map((d) => ({
          name: d.name,
          value: d.value,
          pct: d.pct,
          shape: d.shape,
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
  <div ref="host" class="llmrec-chart llmrec-chart--anatomy-bars" role="img"
       aria-label="Top 10 参数量横向条形图，对数刻度：item_emb 1.53 亿、sparse_emb.121 6834 万、user_emb 3206 万" />
</template>
