<script setup>
/**
 * 口径对照表：点按钮在 strict / pool_only 之间切。
 *
 * 数据：docs/NOTES_official_1m.md §8.1（分母）与 §8.3（最终 test，最佳轮 ep10）。
 * 两个口径用的是**同一次排名结果**，只换分母——所以两组数字的差只来自「库外用户算不算」。
 */
import { computed, ref } from 'vue'
import { COVERAGE, TEST } from '../../site-data/metrics.mjs'

const caliber = ref('strict')

const fmtInt = new Intl.NumberFormat('zh-CN')

const ROWS = [
  { key: 'hr10', label: 'HR@10', digits: 6 },
  { key: 'ndcg10', label: 'NDCG@10', digits: 6 },
  { key: 'score', label: 'Score', digits: 6 },
  { key: 'medianRank', label: 'median_rank', digits: 0, median: true },
  { key: 'users', label: '分母人数（评测用户）', digits: 0, int: true },
]

function show(row, caliberKey) {
  const v = TEST[caliberKey][row.key]
  if (typeof v !== 'number') return '—'
  if (row.int) return fmtInt.format(v)
  if (row.median) return Number.isInteger(v) ? fmtInt.format(v) : v.toFixed(1)
  return v.toFixed(row.digits)
}

const activeLabel = computed(() =>
  caliber.value === 'strict' ? 'strict（库外入分母）' : 'pool_only（仅池内用户）'
)
const activeNote = computed(() => TEST[caliber.value].note)

const checks = computed(() => {
  const cov = COVERAGE.testPrecise
  return [
    { label: 'HR@10', poolValue: TEST.pool.hr10, record: TEST.strict.hr10, computed: cov * TEST.pool.hr10 },
    { label: 'NDCG@10', poolValue: TEST.pool.ndcg10, record: TEST.strict.ndcg10, computed: cov * TEST.pool.ndcg10 },
  ].map((c) => ({
    ...c,
    diff: Math.abs(c.record - c.computed),
    ok: Math.abs(c.record - c.computed) < 1e-5,
  }))
})
</script>

<template>
  <div class="caliber-card">
    <div class="chart-toolbar">
      <button class="chart-btn" :class="{ 'is-active': caliber === 'strict' }" type="button" @click="caliber = 'strict'">
        strict
      </button>
      <button class="chart-btn" :class="{ 'is-active': caliber === 'pool' }" type="button" @click="caliber = 'pool'">
        pool_only
      </button>
      <span class="chart-toolbar__hint">同一个模型、同一次排名，只换分母</span>
    </div>

    <h4>{{ activeLabel }}</h4>
    <p class="caliber-desc">{{ activeNote }}</p>

    <table>
      <thead>
        <tr>
          <th>指标</th>
          <th>{{ activeLabel }}</th>
          <th>{{ caliber === 'strict' ? 'pool_only' : 'strict' }}（对照）</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="row in ROWS" :key="row.key">
          <td>{{ row.label }}</td>
          <td><strong>{{ show(row, caliber) }}</strong></td>
          <td style="opacity: 0.62">{{ show(row, caliber === 'strict' ? 'pool' : 'strict') }}</td>
        </tr>
      </tbody>
    </table>

    <div
      v-for="c in checks"
      :key="c.label"
      class="caliber-identity"
      :class="c.ok ? 'is-ok' : 'is-bad'"
    >
      {{ c.label }}：{{ COVERAGE.testPrecise }} × {{ c.poolValue }}
      = {{ c.computed.toFixed(6) }}　| 记录值 {{ c.record.toFixed(6) }}　{{ c.ok ? '✓' : `差 ${c.diff.toExponential(2)}` }}
    </div>

    <p class="caliber-desc" style="margin-top: 10px">
      覆盖率 <code>{{ COVERAGE.testPrecise }}</code> = 池内 {{ fmtInt.format(COVERAGE.testPoolUsers) }} / 全部
      {{ fmtInt.format(TEST.strict.users) }}。strict 的<strong>理论上限就是覆盖率</strong>：
      库外的 {{ fmtInt.format(COVERAGE.testOutOfPool) }} 人不管模型多好都只能算未命中。
    </p>
  </div>
</template>