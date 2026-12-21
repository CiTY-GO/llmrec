<script setup>
/**
 * 10 轮训练曲线（strict / pool_only 双口径，可切换指标）。
 *
 * 数据：docs/.vitepress/site-data/metrics.mjs → docs/NOTES_official_1m.md §8.2（valid 口径）
 * 交互：指标切换、悬停显示数值与 train_loss、跟随暗色主题、宽度自适应。
 */
import { onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'
import { EPOCHS } from '../../site-data/metrics.mjs'
import { echarts, PALETTE } from './chartBase.mjs'

const { isDark } = useData()
const host = ref(null)
const metric = ref('ndcg10')

const METRICS = [
  { key: 'hr10', label: 'HR@10', digits: 4 },
  { key: 'ndcg10', label: 'NDCG@10', digits: 4 },
  { key: 'score', label: 'Score', digits: 4 },
  { key: 'medianRank', label: 'median_rank', digits: 0, integer: true },
]

const REFERENCE = { thirdPartyNdcg: 0.0179 }

let chart = null
let resizeObs = null

const fmtInt = new Intl.NumberFormat('zh-CN')

function formatValue(v, meta) {
  if (v === null || v === undefined) return '笔记未记录'
  return meta.integer ? fmtInt.format(v) : Number(v).toFixed(meta.digits)
}

function buildSeries(meta) {
  const colors = isDark.value ? PALETTE.dark : PALETTE.light
  const out = []

  const raw = (kind) => EPOCHS.map((e) => (kind === 'strict' ? e.strict[meta.key] : e.pool[meta.key]))
  const strictData = raw('strict')
  const poolData = raw('pool')

  if (strictData.some((v) => v !== null && v !== undefined)) {
    out.push({
      name: 'strict（库外入分母）',
      type: 'line',
      symbol: 'circle',
      symbolSize: 6,
      smooth: false,
      lineStyle: { width: 2.4, color: colors.strict },
      itemStyle: { color: colors.strict },
      areaStyle: { color: colors.strictSoft, opacity: isDark.value ? 0.55 : 0.7 },
      data: strictData,
      emphasis: { focus: 'series' },
    })
  }

  if (poolData.some((v) => v !== null && v !== undefined)) {
    const poolSeries = {
      name: 'pool_only（仅池内用户）',
      type: 'line',
      symbol: 'circle',
      symbolSize: 6,
      smooth: false,
      lineStyle: { width: 2.6, color: colors.pool },
      itemStyle: { color: colors.pool },
      data: poolData,
      emphasis: { focus: 'series' },
    }
    if (meta.key === 'ndcg10') {
      poolSeries.markLine = {
        silent: true,
        symbol: 'none',
        lineStyle: { color: colors.pool, type: 'dashed', width: 1.2, opacity: 0.8 },
        label: {
          formatter: `第三方复现 ${REFERENCE.thirdPartyNdcg}（池内口径）`,
          position: 'insideStartTop',
          color: colors.text,
          fontSize: 11,
        },
        data: [{ yAxis: REFERENCE.thirdPartyNdcg }],
      }
    }
    out.push(poolSeries)
  }

  return out
}

function buildOption() {
  const colors = isDark.value ? PALETTE.dark : PALETTE.light
  const meta = METRICS.find((m) => m.key === metric.value)
  const series = buildSeries(meta)

  return {
    animationDuration: 420,
    grid: { left: 8, right: 26, top: 52, bottom: 8, containLabel: true },
    legend: {
      top: 4,
      right: 4,
      icon: 'roundRect',
      itemWidth: 14,
      itemHeight: 8,
      textStyle: { color: colors.text, fontSize: 12 },
    },
    tooltip: {
      trigger: 'axis',
      backgroundColor: colors.tooltipBg,
      borderColor: colors.tooltipBorder,
      borderWidth: 1,
      textStyle: { color: colors.textStrong, fontSize: 12 },
      axisPointer: { type: 'line', lineStyle: { color: colors.axis } },
      formatter: (params) => {
        const list = Array.isArray(params) ? params : [params]
        if (!list.length) return ''
        const idx = list[0].dataIndex
        const row = EPOCHS[idx]
        const head = `<b>ep${row.ep}</b>　<span style="opacity:.65">train_loss ${row.trainLoss}</span>`
        const body = list
          .map((p) => {
            const v = Array.isArray(p.value) ? p.value[1] : p.value
            return `${p.marker}${p.seriesName}：<b>${formatValue(v, meta)}</b>`
          })
          .join('<br/>')
        return `${head}<br/>${body}`
      },
    },
    xAxis: {
      type: 'category',
      boundaryGap: false,
      data: EPOCHS.map((e) => `ep${e.ep}`),
      axisLine: { lineStyle: { color: colors.axis } },
      axisTick: { show: false },
      axisLabel: { color: colors.text, fontSize: 11 },
    },
    yAxis: {
      type: 'value',
      scale: true,
      name: meta.label,
      nameTextStyle: { color: colors.text, fontSize: 11, align: 'left' },
      axisLine: { show: false },
      axisTick: { show: false },
      splitLine: { lineStyle: { color: colors.axis } },
      axisLabel: {
        color: colors.text,
        fontSize: 11,
        formatter: (v) => (meta.integer ? fmtInt.format(v) : Number(v).toFixed(4)),
      },
    },
    series,
  }
}

function render() {
  if (!host.value) return
  if (!chart) {
    chart = echarts.init(host.value, null, { renderer: 'canvas' })
  }
  chart.setOption(buildOption(), true)
  if (!resizeObs && typeof ResizeObserver !== 'undefined') {
    resizeObs = new ResizeObserver(() => chart && chart.resize())
    resizeObs.observe(host.value)
  }
}

function selectMetric(key) {
  metric.value = key
}

onMounted(render)
watch([metric, isDark], render)
onBeforeUnmount(() => {
  if (resizeObs) resizeObs.disconnect()
  if (chart) chart.dispose()
  chart = null
})
</script>

<template>
  <div class="chart-toolbar">
    <button
      v-for="m in METRICS"
      :key="m.key"
      class="chart-btn"
      :class="{ 'is-active': metric === m.key }"
      type="button"
      @click="selectMetric(m.key)"
    >
      {{ m.label }}
    </button>
    <span class="chart-toolbar__hint">点按钮切指标；悬停看每轮数值</span>
  </div>
  <div ref="host" class="llmrec-chart" />
  <p class="chart-caption">
    数据来自 <code>docs/NOTES_official_1m.md</code> §8.2（<code>logs/full_opt4.log</code>，10 轮跑满，
    11,328s）。这是 <strong>valid</strong> 上的每轮指标；最终 test 只在 ep10 评一次（§8.3）。
    <template v-if="metric === 'medianRank'">strict 口径的逐轮 median_rank 笔记未记录，因此只画 pool_only；数值越低越好，坐标轴未反转。</template>
  </p>
</template>