<template>
  <div ref="container" class="graph"></div>
</template>

<script setup>
// 通用 G6 图容器：知识图谱与搜索树共用此组件，通过 props 传布局与数据
import { ref, onMounted, onBeforeUnmount, watch, nextTick } from 'vue'
import G6 from '@antv/g6'

const props = defineProps({
  nodes: { type: Array, default: () => [] },
  edges: { type: Array, default: () => [] },
  layout: { type: Object, default: () => ({ type: 'preset' }) },
  tree: { type: Boolean, default: false },
  nodeStyle: { type: Object, default: () => ({}) },
  edgeStyle: { type: Object, default: () => ({}) }
})
const emit = defineEmits(['node-click', 'canvas-click', 'edge-enter', 'edge-leave'])

const container = ref(null)
let graph = null

function render() {
  if (!container.value) return
  if (graph) { graph.destroy(); graph = null }

  const common = {
    container: container.value,
    width: container.value.clientWidth,
    height: container.value.clientHeight,
    fitView: true,
    fitViewPadding: [24, 24, 24, 24],
    modes: { default: ['drag-canvas', 'zoom-canvas', 'drag-node'] }
  }

  const defaultNode = {
    type: 'circle',
    size: 24,
    style: { lineWidth: 1, stroke: '#94a3b8' },
    labelCfg: { position: 'bottom', offset: 5, style: { fontSize: 9, fill: '#334155' } }
  }
  const defaultEdge = {
    type: 'line',
    style: { stroke: '#dbe3ec', lineWidth: 1, endArrow: { path: G6.Arrow.triangle(4, 5, 0), fill: '#dbe3ec' } }
  }

  graph = new G6.Graph({
    ...common,
    layout: props.layout,
    defaultNode: { ...defaultNode, ...props.nodeStyle },
    defaultEdge: { ...defaultEdge, ...props.edgeStyle }
  })

  graph.data({ nodes: props.nodes, edges: props.edges })
  graph.render()

  graph.on('node:click', e => emit('node-click', e))
  graph.on('canvas:click', () => emit('canvas-click'))
  graph.on('edge:mouseenter', e => emit('edge-enter', e))
  graph.on('edge:mouseleave', e => emit('edge-leave', e))
}

onMounted(() => nextTick(render))
onBeforeUnmount(() => { if (graph) { graph.destroy(); graph = null } })
watch(() => [props.nodes, props.edges, props.layout], () => nextTick(render), { deep: true })

defineExpose({
  getGraph: () => graph,
  refresh: () => graph && graph.refreshPositions(),
  fit: () => graph && graph.fitView(24)
})
</script>
