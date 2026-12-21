import DefaultTheme from 'vitepress/theme'
import Mermaid from './components/Mermaid.vue'
import EpochChart from './components/EpochChart.vue'
import PoolFunnel from './components/PoolFunnel.vue'
import CaliberTable from './components/CaliberTable.vue'
import ParamTreemap from './components/ParamTreemap.vue'
import TopParamBar from './components/TopParamBar.vue'
import './style.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('Mermaid', Mermaid)
    app.component('EpochChart', EpochChart)
    app.component('PoolFunnel', PoolFunnel)
    app.component('CaliberTable', CaliberTable)
    app.component('ParamTreemap', ParamTreemap)
    app.component('TopParamBar', TopParamBar)
  },
}
