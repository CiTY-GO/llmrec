/**
 * ECharts 的按需引入入口（避免整包进入产物）。
 * 只注册本站用到的折线、漏斗、柱状与基础组件。
 */
import * as echarts from 'echarts/core'
import { BarChart, FunnelChart, LineChart, TreemapChart } from 'echarts/charts'
import {
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TitleComponent,
  TooltipComponent,
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

echarts.use([
  LineChart,
  BarChart,
  FunnelChart,
  TreemapChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  TitleComponent,
  MarkLineComponent,
  CanvasRenderer,
])

/** 浅色 / 深色两套配色，图表跟着站点主题走。 */
export const PALETTE = {
  light: {
    text: '#3c4149',
    textStrong: '#1b1f24',
    axis: 'rgba(0,0,0,0.10)',
    divider: 'rgba(0,0,0,0.38)',
    strict: '#2563eb',
    pool: '#ea580c',
    strictSoft: 'rgba(37,99,235,0.10)',
    poolSoft: 'rgba(234,88,12,0.10)',
    tooltipBg: 'rgba(255,255,255,0.98)',
    tooltipBorder: 'rgba(0,0,0,0.12)',
  },
  dark: {
    text: '#c9d1d9',
    textStrong: '#f0f3f6',
    axis: 'rgba(255,255,255,0.14)',
    divider: 'rgba(255,255,255,0.42)',
    strict: '#7aa2f7',
    pool: '#fb923c',
    strictSoft: 'rgba(122,162,247,0.14)',
    poolSoft: 'rgba(251,146,60,0.14)',
    tooltipBg: 'rgba(28,28,32,0.98)',
    tooltipBorder: 'rgba(255,255,255,0.14)',
  },
}

export { echarts }
