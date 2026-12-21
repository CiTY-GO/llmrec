import DefaultTheme from 'vitepress/theme'
import { defineAsyncComponent } from 'vue'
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
    // 3D 拆解图只在 /guide/10-model-anatomy 出现：用异步组件，连组件 + 数据 + three
    // 都只在那一页按需加载，不进入其它页面的 bundle。
    app.component(
      'ModelDissection',
      defineAsyncComponent(() => import('./components/ModelDissection.vue'))
    )
  },
}
