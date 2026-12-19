<template>
  <div class="card">
    <h2>Tab3 · GA 启发函数调参实验</h2>
    <p class="muted">
      个体编码 (α, β)，h(n)=α·语义距离 + β·剩余跳数惩罚；fitness = 推理成功率 − λ·平均扩展节点数。
      每代在 20 条验证集上评估 A*。
    </p>
    <div class="row">
      <button class="primary" :disabled="loading" @click="runGa">{{ loading ? '迭代中…' : '运行 GA 调参' }}</button>
      <button class="ghost" @click="loadHistory">读取已有结果</button>
      <span v-if="ga" class="muted">当前最优 α={{ ga.best.alpha }}，β={{ ga.best.beta }}</span>
    </div>
  </div>

  <div v-if="ga" class="grid2">
    <div class="card">
      <h2>迭代适应度曲线</h2>
      <EChart :option="gaOption" />
    </div>
    <div class="card">
      <h2>手工 A* vs GA 优化 A*</h2>
      <table>
        <thead><tr><th>参数</th><th>手工 A*</th><th>GA 优化 A*</th></tr></thead>
        <tbody>
          <tr><td>α（语义距离权重）</td><td>{{ ga.manual.alpha }}</td><td>{{ ga.best.alpha }}</td></tr>
          <tr><td>β（跳数惩罚/剪枝强度）</td><td>{{ ga.manual.beta }}</td><td>{{ ga.best.beta }}</td></tr>
          <tr><td>fitness</td><td>{{ ga.manual_fitness }}</td><td>{{ ga.best_fitness }}</td></tr>
          <tr><td>推理成功率</td><td>—</td><td>{{ ga.best_success_rate }}</td></tr>
          <tr><td>平均扩展节点</td><td>—</td><td>{{ ga.best_avg_expand }}</td></tr>
        </tbody>
      </table>

      <h3>迭代历史</h3>
      <table>
        <thead><tr><th>代</th><th>最优 fitness</th><th>平均 fitness</th><th>α</th><th>β</th></tr></thead>
        <tbody>
          <tr v-for="h in ga.history" :key="h.generation">
            <td>{{ h.generation }}</td><td>{{ h.best_fitness }}</td>
            <td>{{ h.avg_fitness }}</td><td>{{ h.alpha }}</td><td>{{ h.beta }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue'
import { api } from '../api'
import EChart from '../components/EChart.vue'

const ga = ref(null)
const loading = ref(false)

const gaOption = computed(() => {
  const h = ga.value?.history || []
  return {
    tooltip: { trigger: 'axis' },
    legend: { data: ['最优适应度', '平均适应度'] },
    grid: { left: 50, right: 24, top: 40, bottom: 40 },
    xAxis: { type: 'category', data: h.map(x => `第${x.generation}代`) },
    yAxis: { type: 'value', name: 'fitness' },
    series: [
      { name: '最优适应度', type: 'line', smooth: true, data: h.map(x => x.best_fitness), itemStyle: { color: '#c0392b' }, lineStyle: { width: 3 } },
      { name: '平均适应度', type: 'line', smooth: true, data: h.map(x => x.avg_fitness), itemStyle: { color: '#2563eb' } }
    ]
  }
})

async function loadHistory() {
  ga.value = await api.gaHistory()
}

async function runGa() {
  loading.value = true
  try {
    ga.value = await api.gaRun({ generations: 6, population: 8 })
  } catch (e) {
    alert('GA 运行失败：' + e.message)
  } finally {
    loading.value = false
  }
}

// 首次进入自动加载已有结果，老师打开页面即可看到内容
loadHistory()
</script>
