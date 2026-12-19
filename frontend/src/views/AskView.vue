<template>
  <div class="card">
    <h2>Tab2 · 多跳问答推理</h2>

    <div class="row">
      <div>
        <label class="field">选择验证集问题（20 条，2–4 跳混合）</label>
        <select v-model="question" style="min-width: 420px">
          <option v-for="(c, i) in qaSet" :key="i" :value="c.question">
            Q{{ String(i + 1).padStart(2, '0') }} · {{ c.hop }}跳 · {{ c.question }}
          </option>
        </select>
      </div>
      <div>
        <label class="field">或自定义问题</label>
        <input v-model="customQuestion" type="text" style="min-width: 300px" placeholder="例如：找大类色系是橘调色的口红" />
      </div>
    </div>

    <div class="row" style="margin-top: 12px">
      <div>
        <label class="field">搜索算法</label>
        <select v-model="algorithm">
          <option v-for="a in ALGORITHMS" :key="a" :value="a">{{ a }}</option>
        </select>
      </div>
      <label class="switch"><input v-model="flags.expert" type="checkbox" /> 启用专家规则</label>
      <label class="switch"><input v-model="flags.llm" type="checkbox" /> 启用 LLM 校验</label>
      <label class="switch"><input v-model="flags.classifier" type="checkbox" /> 启用路径分类器</label>
      <button class="primary" :disabled="loading" @click="runAsk">{{ loading ? '推理中…' : '执行推理' }}</button>
    </div>
    <p class="muted">A*-hybrid 会强制开启三项开关（专家规则硬剪枝 → LLM 合法性校验 → 分类器路径打分），用于产生失败案例。</p>
  </div>

  <div v-if="result" class="card">
    <h2>推理结果 · {{ result.algorithm }}</h2>

    <div class="metric">
      <div><b>{{ result.success ? '成功' : '失败' }}</b><span class="muted">搜索状态</span></div>
      <div><b>{{ result.expand_node_count }}</b><span class="muted">扩展节点数</span></div>
      <div><b>{{ result.avg_hop }}</b><span class="muted">推理步数</span></div>
      <div><b>{{ result.llm_score ?? '—' }}</b><span class="muted">LLM 打分</span></div>
      <div><b>{{ result.classifier_score ?? '—' }}</b><span class="muted">分类器得分</span></div>
      <div><b>{{ result.elapsed_ms }} ms</b><span class="muted">耗时</span></div>
    </div>

    <h3>推荐答案（{{ result.answer_list.length }}）</h3>
    <div><span v-for="a in result.answer_list" :key="a" class="tag">{{ a }}</span></div>
    <p v-if="result.expected?.length" class="muted">标准答案：{{ result.expected.join('、') }}</p>

    <h3>LLM 自然语言解释</h3>
    <p>{{ result.explanation }}</p>

    <h3>原始推理路径三元组（{{ result.paths.length }} 条）</h3>
    <div v-for="(p, i) in result.paths.slice(0, 12)" :key="i" class="path-line">
      <template v-for="(s, j) in p" :key="j">
        ({{ s.h }}, {{ s.r }}, {{ s.t }}) <span class="muted">[{{ s.direction }}]</span>
        <span v-if="j < p.length - 1"> → </span>
      </template>
    </div>
  </div>

  <div class="card">
    <h2>搜索树可视化（独立 G6 组件，非知识图谱）</h2>
    <p class="muted">
      根节点为起始实体 {{ result?.parse?.start_entity || '—' }}，每条分支是一条推理路径；
      节点按分支独立编号，避免与图谱节点混淆。
    </p>
    <G6Canvas
      v-if="treeData"
      :nodes="treeData.nodes"
      :edges="treeData.edges"
      :layout="{ type: 'dagre', rankdir: 'LR', nodesep: 12, ranksep: 60 }"
    />
    <p v-else class="muted">执行一次推理后显示搜索树。</p>
  </div>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { api } from '../api'
import G6Canvas from '../components/G6Canvas.vue'

const ALGORITHMS = ['BFS', 'A*-manual', 'A*-GA', 'A*-hybrid', 'MCTS']

const qaSet = ref([])
const question = ref('')
const customQuestion = ref('')
const algorithm = ref('BFS')
const flags = ref({ expert: false, llm: false, classifier: false })
const loading = ref(false)
const result = ref(null)

/** 把推理路径展开成搜索树：根=起始实体，之后每个跳转一条边 */
const treeData = computed(() => {
  const r = result.value
  if (!r?.paths?.length) return null
  const nodes = new Map()
  const edges = []
  const rootId = 'root'
  nodes.set(rootId, {
    id: rootId, label: r.parse?.start_entity || '起点', size: 32,
    style: { fill: '#c0392b', stroke: '#7f1d1d', lineWidth: 2 },
    labelCfg: { position: 'bottom', offset: 5, style: { fontSize: 11, fill: '#7f1d1d' } }
  })

  r.paths.slice(0, 8).forEach((path, pi) => {
    let parent = rootId
    path.forEach((s, si) => {
      const nextLabel = s.direction === 'reverse' ? s.h : s.t
      const id = `${pi}_${si}`
      if (!nodes.has(id)) {
        nodes.set(id, {
          id, label: nextLabel, size: 22,
          style: { fill: si === path.length - 1 ? '#dcfce7' : '#fff', stroke: '#c0392b' },
          labelCfg: { position: 'bottom', offset: 4, style: { fontSize: 9, fill: '#1f2937' } }
        })
      }
      edges.push({
        source: parent, target: id, label: s.r,
        labelCfg: { style: { fontSize: 8, fill: '#94a3b8' } }
      })
      parent = id
    })
  })

  return { nodes: [...nodes.values()], edges }
})

async function runAsk() {
  loading.value = true
  try {
    const payload = {
      question: customQuestion.value || question.value,
      algorithm: algorithm.value,
      use_expert: flags.value.expert,
      use_llm: flags.value.llm,
      use_classifier: flags.value.classifier
    }
    result.value = await api.ask(payload)
    // 供 Tab1 高亮推理路径
    sessionStorage.setItem('lastResult', JSON.stringify(result.value))
  } catch (e) {
    alert('推理失败：' + e.message)
  } finally {
    loading.value = false
  }
}

onMounted(async () => {
  const d = await api.getQa()
  qaSet.value = d.qa_set
  if (d.qa_set.length) question.value = d.qa_set[0].question
})
</script>
