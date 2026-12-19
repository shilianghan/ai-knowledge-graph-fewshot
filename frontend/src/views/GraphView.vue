<template>
<div class="page-flex">
  <div class="left-col">
    <div class="card">
      <h2>Tab1 · 知识图谱可视化（AntV G6）</h2>
      <p class="muted">
        完整渲染 kg.json 的 {{ kg.tripleCount }} 条三元组；色系节点用色卡底色渲染。
        注意：这是<strong>知识图谱</strong>，与 Tab2 的<strong>搜索树</strong>是两个独立可视化。
        <br>
        <span style="color:#b91c1c">操作提示：点击图谱中【大类色系 / 品牌 / 口红单品】节点进行筛选；点击普通节点只做图谱高亮。</span>
      </p>
      <div class="row">
        <div>
          <label class="field">布局</label>
          <select v-model="layoutMode">
            <option value="grouped">色系分组（推荐）</option>
            <option value="concentric">同心圆（按类型）</option>
            <option value="force">力导向（原始）</option>
          </select>
        </div>
        <div>
          <label class="field">只看类型</label>
          <select v-model="typeFilter">
            <option value="all">全部实体</option>
            <option v-for="t in TYPE_ORDER" :key="t" :value="t">仅 {{ t }}</option>
          </select>
        </div>
        <div>
          <label class="field">只看某个色系</label>
          <select v-model="familyFilter">
            <option value="all">全部色系</option>
            <option v-for="(c, name) in FAMILY_COLORS" :key="name" :value="name">仅 {{ name }}</option>
          </select>
        </div>
        <button class="primary" @click="highlightPath" :disabled="!lastResult?.paths?.length">
          高亮最近一次推理路径
        </button>
      </div>
      <p class="muted" style="margin:8px 0 0">
        滚轮缩放、拖拽平移；点击节点只保留其一跳子图；关系名悬停边时显示。
        <span v-if="lastResult">最近推理：{{ lastResult.algorithm }} · {{ lastResult.answer_list.length }} 个答案</span>
      </p>
      <div class="legend">
        <span v-for="t in TYPE_ORDER" :key="t"><i :style="{ background: typeColor(t) }"></i>{{ t }}</span>
      </div>
      <G6Canvas
        v-show="graphNodes.length"
        ref="canvasRef"
        :nodes="graphNodes"
        :edges="graphEdges"
        :layout="layoutConfig"
        @node-click="onNodeClick"
        @canvas-click="resetHighlight"
        @edge-enter="onEdgeEnter"
        @edge-leave="onEdgeLeave"
      />
      <p v-if="!graphNodes.length" class="muted">图谱加载中…</p>
    </div>
    <div class="card">
      <h2>标准知识库说明</h2>
      <p class="muted">
        标准体系固定：{{ familyCount }} 大标准色系 + 4 种标准质地；细分色号作为细分子类，别名表解决厂商色名不统一。
        图片素材来自色卡说明书截图，不使用网络实拍图。
      </p>
      <h3>{{ familyCount }} 大标准色系</h3>
      <div class="row">
        <span v-for="(c, name) in FAMILY_COLORS" :key="name" class="tag">
          <i class="swatch" :style="{ background: c }"></i>{{ name }}
        </span>
      </div>
      <h3>4 种标准质地</h3>
      <div class="row">
        <span v-for="t in TEXTURES" :key="t" class="tag">{{ t }}</span>
      </div>
    </div>
  </div>
  <div class="right-col">
    <div class="card">
      <h2>图谱节点筛选面板</h2>
      <div style="margin:8px 0;">
        <span v-if="selectedSingleLip.length>0">
          <b>选中口红单品：</b>
          <span class="sel-tag" v-for="lip in selectedSingleLip" :key="lip">{{ lip }}</span>
        </span>
        <span v-if="selectedFamilies.length > 0">
          <b>选中色系：</b>
          <span class="sel-tag" v-for="f in selectedFamilies" :key="f">{{ f }}</span>
        </span>
        <br>
        <span v-if="selectedBrand">
          <b>选中品牌：</b>
          <span v-if="selectedBrand">{{ selectedBrand }}</span>
        </span>
        <span v-if="selectedSingleLip.length===0 && selectedFamilies.length===0 && !selectedBrand">
          <i>尚未选择筛选条件，请点击左侧图谱【大类色系、品牌、口红单品】节点</i>
        </span>
      </div>
      <button class="primary" @click="clearAllFilter">重置全部筛选条件</button>
    </div>
    <div class="card">
      <h3>匹配口红列表</h3>
      <div class="lip-card-wrap">
        <div class="lip-card" v-for="lipName in lipResultList" :key="lipName">
          <img
            :src="getLipImgUrl(lipName)"
            @load="console.log('✅图片加载成功：', lipName)"
            @error="(e)=>{
              console.error('❌找不到图片：', lipName)
              e.target.src='/lip_image/default.png'
            }"
            alt="口红图片"
            class="lip-img"
          />
          <div class="lip-card-body">
            <div class="lip-title">{{ lipName }}</div>
          </div>
        </div>
      </div>
      <p v-if="lipResultList.length===0" class="muted">
        暂无匹配口红。调整图谱点击节点；Tab2多跳问答结果也会同步展示在此处。
      </p>
    </div>
  </div>
</div>
</template>
<script setup>
import { ref, computed, watch, onMounted } from 'vue'
import G6 from '@antv/g6'
import { api } from '../api'
import G6Canvas from '../components/G6Canvas.vue'
import {
  FAMILY_COLORS, TYPE_ORDER, typeColor, nodeColor, layoutByFamily, buildFamilyIndex
} from '../utils/graph'
const TEXTURES = ['哑光', '丝绒', '奶油', '水光镜面']
// 色系个数由图谱配色表推导（现为 9 个），避免文案与实际图谱脱节
const familyCount = Object.keys(FAMILY_COLORS).length
const kg = ref({ nodes: [], edges: [], tripleCount: 0 })
const layoutMode = ref('grouped')
const typeFilter = ref('all')
const familyFilter = ref('all')
const canvasRef = ref(null)
const lastResult = ref(null)
const selectedFamilies = ref([])
const selectedBrand = ref(null)
const selectedSingleLip = ref([])
const lipResultList = ref([])
function getLipImgUrl(name) {
  return `/lip_image/${encodeURIComponent(name)}.jpg`
}
const allLipNodes = computed(() => {
  if (!kg.value.nodes) return []
  return kg.value.nodes.filter(n => n.type === '口红单品').map(n => n.id)
})
function getLipsByFamilyList(familyNames) {
  const famArr = [...familyNames].map(s => s.trim())
  const edges = kg.value.edges
  console.log("----------DEBUG 归属大类色系全部边----------")
  edges.filter(x => x.relation === "归属大类色系").forEach(e => {
    console.log("head:", JSON.stringify(e.head), " | tail:", JSON.stringify(e.tail))
  })
  console.log("要匹配的大类色系名称：", JSON.stringify(famArr))
  const targetShades = new Set()
  edges.forEach(e => {
    const tailStr = String(e.tail).trim()
    const headStr = String(e.head).trim()
    if (e.relation === '归属大类色系' && famArr.includes(tailStr)) {
      targetShades.add(headStr)
    }
  })
  console.log('[调试]选中大类色系:', famArr, '拿到细分色号Set:', Array.from(targetShades))
  const matchLips = new Set()
  edges.forEach(e => {
    const tailStr = String(e.tail).trim()
    if (e.relation === '拥有细分类色号' && targetShades.has(tailStr)) {
      matchLips.add(e.head)
    }
  })
  const arr = Array.from(matchLips)
  console.log('[调试]色系筛选得到口红：', arr)
  return arr
}
function getLipsByBrand(brandName) {
  const edges = kg.value.edges
  const bn = brandName ? String(brandName).trim() : ''
  const res = []
  edges.forEach(e => {
    const tailStr = String(e.tail).trim()
    if (e.relation === '属于品牌' && tailStr === bn) {
      res.push(e.head)
    }
  })
  console.log('[调试]品牌筛选，品牌名：', brandName, '匹配口红：', res)
  return res
}
watch(
  [selectedSingleLip, selectedFamilies, selectedBrand],
  () => {
    console.log('=====【watch触发筛选逻辑】=====')
    console.log('当前kg边数量：', kg.value.edges.length)
    const allLips = [...allLipNodes.value]
    console.log('全部口红总数量(allLipNodes)：', allLips.length)
    console.log('selectedSingleLip=', [...selectedSingleLip.value])
    console.log('selectedFamilies=', [...selectedFamilies.value])
    console.log('selectedBrand=', selectedBrand.value)
    if (lastResult.value?.answer_list?.length) {
      lipResultList.value = [...lastResult.value.answer_list]
      console.log('[调试]使用Tab2问答结果：', lipResultList.value)
      return
    }
    if (selectedSingleLip.value.length > 0) {
      lipResultList.value = [...selectedSingleLip.value]
      console.log('[调试]使用选中单支口红：', lipResultList.value)
      return
    }
    if (selectedFamilies.value.length === 0 && !selectedBrand.value) {
      lipResultList.value = allLips
      console.log('[调试]无筛选，输出全部口红：', lipResultList.value)
      return
    }
    let candidateLips = [...allLips]
    if (selectedFamilies.value.length > 0) {
      const familyMatch = getLipsByFamilyList(selectedFamilies.value)
      candidateLips = candidateLips.filter(lip => familyMatch.includes(lip))
    }
    if (selectedBrand.value) {
      const brandMatch = getLipsByBrand(selectedBrand.value)
      candidateLips = candidateLips.filter(lip => brandMatch.includes(lip))
    }
    lipResultList.value = candidateLips
    console.log('[调试]✅最终输出口红列表：', lipResultList.value)
  },
  { immediate: true, flush: 'post', deep: true }
)
function clearAllFilter() {
  selectedFamilies.value = []
  selectedBrand.value = null
  selectedSingleLip.value = []
}
const layoutConfig = computed(() => {
  if (layoutMode.value === 'grouped') return {}
  if (layoutMode.value === 'force') {
    return { type: 'force', preventOverlap: true, nodeSize: 30, linkDistance: 80, nodeStrength: -60, edgeStrength: 0.08 }
  }
  if (layoutMode.value === 'concentric') {
    return {
      type: 'concentric', preventOverlap: true, nodeSize: 26,
      concentric: n => TYPE_ORDER.length - TYPE_ORDER.indexOf(n.type),
      levelSep: 120, minNodeSpacing: 24
    }
  }
  return {}
})
const visibleIds = computed(() => {
  const { shade2fam, lip2shade } = buildFamilyIndex(kg.value.edges)
  let ids = new Set(kg.value.nodes.map(n => n.id))
  if (typeFilter.value !== 'all') {
    ids = new Set(kg.value.nodes.filter(n => n.type === typeFilter.value).map(n => n.id))
  }
  if (familyFilter.value !== 'all') {
    const fam = familyFilter.value
    const inFam = new Set([fam])
    Object.entries(shade2fam).forEach(([sh, f]) => { if (f === fam) inFam.add(sh) })
    Object.entries(lip2shade).forEach(([lip, sh]) => { if (inFam.has(sh)) inFam.add(lip) })
    kg.value.edges.forEach(e => {
      const attrRel = ['质地为', '适合肤色', '适用场景', '妆效为', '含有成分', '属于品牌']
      if (inFam.has(e.source) && attrRel.includes(e.relation)) inFam.add(e.target)
    })
    ids = new Set([...ids].filter(x => inFam.has(x)))
  }
  return ids
})
const graphNodes = computed(() => {
  const visible = visibleIds.value
  if (layoutMode.value === 'grouped') {
    return layoutByFamily(kg.value.nodes, visible, kg.value.edges)
  }
  return kg.value.nodes
    .filter(n => visible.has(n.id))
    .map(n => ({ id: n.id, label: n.label, type: n.type, style: { fill: nodeColor(n) } }))
})
const graphEdges = computed(() => {
  const visible = visibleIds.value
  return kg.value.edges
    .filter(e => visible.has(e.source) && visible.has(e.target))
    .map((e, i) => ({
      id: 'e' + i, source: e.source, target: e.target,
      label: e.relation,
      labelCfg: { style: { fontSize: 10, fill: '#475569', opacity: 0 } }
    }))
})
async function loadKg() {
  const d = await api.getKg()
  kg.value = { nodes: d.nodes, edges: d.edges, tripleCount: d.triple_count }
  console.log('[调试]✅kg加载完成，总节点数：', kg.value.nodes.length, '总边数：', kg.value.edges.length)
}
function onNodeClick(ev) {
  const graph = canvasRef.value?.getGraph()
  if (!graph) return
  const clickNode = ev.item.getModel()
  console.log('[调试]🖱️点击G6节点model = ', clickNode)
  if (clickNode && clickNode.type) {
    if (clickNode.type === '大类色系') {
      const idx = selectedFamilies.value.indexOf(clickNode.id)
      if (idx > -1) {
        selectedFamilies.value.splice(idx, 1)
      } else {
        selectedFamilies.value.push(clickNode.id)
      }
    }
    if (clickNode.type === '品牌') {
      selectedBrand.value = selectedBrand.value === clickNode.id ? null : clickNode.id
    }
    if (clickNode.type === '口红单品') {
      const lipIdx = selectedSingleLip.value.indexOf(clickNode.id)
      if (lipIdx > -1) {
        selectedSingleLip.value.splice(lipIdx, 1)
      } else {
        selectedSingleLip.value = [clickNode.id]
      }
    }
  }
  const id = ev.item.getID()
  const keep = new Set([id])
  graph.getEdges().forEach(e => {
    const m = e.getModel()
    if (m.source === id) keep.add(m.target)
    if (m.target === id) keep.add(m.source)
  })
  graph.getNodes().forEach(n => {
    graph.updateItem(n, {
      style: {
        opacity: keep.has(n.getID()) ? 1 : 0.08,
        lineWidth: n.getID() === id ? 3 : 1,
        stroke: n.getID() === id ? '#dc2626' : '#94a3b8'
      }
    })
  })
  graph.getEdges().forEach(e => {
    const m = e.getModel()
    const hit = m.source === id || m.target === id
    graph.updateItem(e, {
      style: { opacity: hit ? 1 : 0.05, stroke: hit ? '#dc2626' : '#dbe3ec', lineWidth: hit ? 2 : 1 },
      labelCfg: { style: { opacity: hit ? 1 : 0 } }
    })
  })
}
function resetHighlight() {
  const graph = canvasRef.value?.getGraph()
  if (!graph) return
  graph.getNodes().forEach(n => graph.updateItem(n, { style: { opacity: 1, lineWidth: 1, stroke: '#94a3b8' } }))
  graph.getEdges().forEach(e => graph.updateItem(e, {
    style: { opacity: 1, stroke: '#dbe3ec', lineWidth: 1 },
    labelCfg: { style: { opacity: 0 } }
  }))
}
function onEdgeEnter(ev) {
  canvasRef.value?.getGraph()?.updateItem(ev.item, {
    labelCfg: { style: { opacity: 1 } },
    style: { stroke: '#94a3b8', lineWidth: 2 }
  })
}
function onEdgeLeave(ev) {
  canvasRef.value?.getGraph()?.updateItem(ev.item, {
    labelCfg: { style: { opacity: 0 } },
    style: { stroke: '#dbe3ec', lineWidth: 1 }
  })
}
function highlightPath() {
  const graph = canvasRef.value?.getGraph()
  const res = lastResult.value
  if (!graph || !res?.paths?.length) return
  const keys = new Set()
  res.paths.forEach(p => p.forEach(s => {
    keys.add(`${s.h}|${s.r}|${s.t}`)
    keys.add(`${s.t}|${s.r}|${s.h}`)
  }))
  graph.getEdges().forEach(edge => {
    const m = edge.getModel()
    const hit = keys.has(`${m.source}|${m.label}|${m.target}`)
    graph.updateItem(edge, {
      style: {
        stroke: hit ? '#dc2626' : '#dbe3ec',
        lineWidth: hit ? 3 : 1,
        endArrow: { path: G6.Arrow.triangle(4, 5, 0), fill: hit ? '#dc2626' : '#dbe3ec' }
      },
      labelCfg: { style: { opacity: hit ? 1 : 0 } }
    })
  })
}
onMounted(async () => {
  await loadKg()
  const cached = sessionStorage.getItem('lastResult')
  if (cached) {
    try { lastResult.value = JSON.parse(cached) } catch (e) { /* ignore */ }
  }
})
</script>
<style scoped>
.page-flex{
  display:flex;
  gap:14px;
  width:100%;
}
.left-col{
  flex: 2;
}
.right-col{
  flex:1;
  min-width:340px;
  max-width:440px;
}
.sel-tag{
  display:inline-block;
  background:#e1effe;
  border-radius:4px;
  padding:2px 6px;
  margin:2px 4px 2px 0;
  font-size:13px;
}
/* 固定两列网格，卡片放大 */
.lip-card-wrap{
  display:grid;
  grid-template-columns: 1fr 1fr;
  gap:12px;
  margin-top:10px;
}
.lip-card{
  border:1px solid #e2e8f0;
  border-radius:6px;
  overflow:hidden;
}
.lip-img{
  width:100%;
  height:180px;
  object-fit:contain;
  background:#f8fafc;
}
.lip-card-body{
  padding:8px;
}
.lip-title{
  font-size:13px;
  font-weight:500;
}
</style>
