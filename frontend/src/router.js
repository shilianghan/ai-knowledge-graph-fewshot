import { createRouter, createWebHashHistory } from 'vue-router'
import GraphView from './views/GraphView.vue'
import AskView from './views/AskView.vue'
import GaView from './views/GaView.vue'
import ExperimentView from './views/ExperimentView.vue'
// 新增：小样本图像分类页面
import FewShotView from './views/FewShotView.vue'

// hash 模式：打包后放进 backend 静态目录也能直接打开，无需后端配置 history fallback
const routes = [
  { path: '/', redirect: '/graph' },
  { path: '/graph', name: 'graph', component: GraphView, meta: { title: '① 知识图谱' } },
  { path: '/ask', name: 'ask', component: AskView, meta: { title: '② 多跳问答推理' } },
  { path: '/ga', name: 'ga', component: GaView, meta: { title: '③ GA 调参实验' } },
  { path: '/experiment', name: 'experiment', component: ExperimentView, meta: { title: '④ 批量对比实验' } },
  { path: '/fewshot', name: 'fewshot', component: FewShotView, meta: { title: '⑤ 小样本口红分类' } }
]

export default createRouter({
  history: createWebHashHistory(),
  routes
})
