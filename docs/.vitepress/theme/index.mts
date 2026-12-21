import DefaultTheme from 'vitepress/theme'
import Mermaid from './components/Mermaid.vue'
import EpochChart from './components/EpochChart.vue'
import PoolFunnel from './components/PoolFunnel.vue'
import CaliberTable from './components/CaliberTable.vue'
import './style.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('Mermaid', Mermaid)
    app.component('EpochChart', EpochChart)
    app.component('PoolFunnel', PoolFunnel)
    app.component('CaliberTable', CaliberTable)
  },
}