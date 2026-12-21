<script setup>
/**
 * 20 轮训练曲线（strict / pool_only 双口径，可切换指标）。
 *
 * 数据：docs/.vitepress/site-data/metrics.mjs → docs/NOTES_official_1m.md §8.6（valid 口径）
 * 交互：指标切换、ep10 续训分界标注、只看前 10 轮的对照开关、悬停显示数值与 train_loss、
 *       跟随暗色主题、宽度自适应。
 */
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { useData } from 'vitepress'
import { EPOCHS } from '../../site-data/metrics.mjs'
import { echarts, PALETTE } from './chartBase.mjs'

const { isDark } = useData()
const host = ref(null)
const metric = ref('ndcg10')
const onlyFirstTen = ref(false)

const METRICS = [
  { key: 'hr10', label: 'HR@10', digits: 4 },
  { key: 'ndcg10', label: 'NDCG@10', digits: 4 },
  { key: 'score', label: 'Score', digits: 4 },
  { key: 'medianRank', label: 'median_rank', digits: 0, integer: true },
]

const REFERENCE = { thirdPartyNdcg: 0.0179 }
const BOUNDARY_EP = 10

const visibleEpochs = computed(() => (onlyFirstTen.value ? EPOCHS.slice(0, BOUNDARY_EP) : EPOCHS))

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
  const rows = visibleEpochs.value

  const raw = (kind) => rows.map((e) => (kind === 'strict' ? e.strict[meta.key] : e.pool[meta.key]))
  const strictData = raw('strict')
  const poolData = raw('pool')

  if (strictData.some((v) => v !== null && v !== undefined)) {
    const strictSeries = {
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
    }
    if (!onlyFirstTen.value) {
      strictSeries.markLine = {
        silent: true,
        symbol: 'none',
        lineStyle: { color: colors.divider, type: 'dashed', width: 1.3 },
        label: {
          formatter: 'ep10 分界\n之后从该权重续训、优化器状态重置',
          position: 'insideEndTop',
          color: colors.textStrong,
          fontSize: 10,
          lineHeight: 14,
        },
        data: [{ xAxis: `ep${BOUNDARY_EP}` }],
      }
    }
    out.push(strictSeries)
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
  const rows = visibleEpochs.value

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
        const row = rows[idx]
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
      data: rows.map((e) => `ep${e.ep}`),
      axisLine: { lineStyle: { color: colors.axis } },
      axisTick: { show: false },
      axisLabel: { color: colors.text, fontSize: 11, interval: 0 },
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
watch([metric, isDark, onlyFirstTen], render)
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
    <label class="chart-toggle">
      <input v-model="onlyFirstTen" type="checkbox" />
      只看 10 轮内的部分（ep1–ep10）
    </label>
    <span class="chart-toolbar__hint">点按钮切指标；悬停看每轮数值</span>
  </div>
  <div ref="host" class="llmrec-chart" />
  <p class="chart-caption">
    数据来自 <code>docs/NOTES_official_1m.md</code> §8.6（ep1–ep10 与 §8.2 逐行一致，
    ep11–ep20 取自 <code>logs/full_opt5.log</code>）。这是 <strong>valid</strong> 上的每轮指标；
    最终 test 只在最佳轮 ep19 评一次（§8.6）。10 轮 11,328s，续训 10 轮再花 11,571s。
    <template v-if="onlyFirstTen">当前只显示 ep1–ep10；ep10 之后是从该权重续训、优化器状态重置。</template>
    <template v-else>图中 ep10 处的竖直虚线是续训分界。</template>
    <template v-if="metric === 'medianRank'">strict 与 pool_only 都画：strict 含库外哨兵，中位排名天然更高；数值越低越好，坐标轴未反转。</template>
  </p>
</template>