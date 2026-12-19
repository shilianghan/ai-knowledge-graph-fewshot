<template>
  <div ref="container" class="chart"></div>
</template>

<script setup>
// 通用 ECharts 容器：resize 自适应，option 变化自动更新
import { ref, onMounted, onBeforeUnmount, watch, nextTick } from 'vue'
import * as echarts from 'echarts'

const props = defineProps({
  option: { type: Object, default: () => ({}) },
  height: { type: String, default: '320px' }
})

const container = ref(null)
let chart = null

function resize() { if (chart) chart.resize() }

onMounted(() => {
  nextTick(() => {
    if (!container.value) return
    container.value.style.height = props.height
    chart = echarts.init(container.value)
    chart.setOption(props.option)
    window.addEventListener('resize', resize)
  })
})

watch(() => props.option, opt => { if (chart) chart.setOption(opt, true) }, { deep: true })

onBeforeUnmount(() => {
  window.removeEventListener('resize', resize)
  if (chart) { chart.dispose(); chart = null }
})

defineExpose({ resize })
</script>
