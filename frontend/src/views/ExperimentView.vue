<template>
  <div class="card">
    <h2>Tab4 · 小样本图像批量验证实验</h2>
    <p class="muted">
      和 Tab5 同一套思路：把口红照片喂给模型真实识别色系。区别只是一次跑多张（默认 15 张，9 个色系每个至少 1 张），
      并用 Baseline ResNet12 / MAML / 校准+原型自适应 三套权重分别推理对比。所有指标都是真实推理算出来的。
    </p>

    <div class="row" style="gap:12px;align-items:center;flex-wrap:wrap">
      <label class="btn" for="batchFiles">选择我的图片（可多选）</label>
      <input id="batchFiles" ref="fileInputRef" type="file" accept="image/*" multiple
             style="display:none" @change="onFiles" />
      <span class="muted">已选 {{ pickedFiles.length }} 张</span>
      <button class="primary" :disabled="loading" @click="runFromDataset">
        {{ loading ? '推理中…' : '数据集随机采样 15 张验证' }}
      </button>
      <button class="primary" :disabled="loading || !pickedFiles.length" @click="runFromFiles">
        {{ loading ? '推理中…' : '用我选的图片验证' }}
      </button>
    </div>

    <div v-if="localPreviews.length" class="row" style="gap:8px;flex-wrap:wrap;margin-top:10px">
      <img v-for="(u, i) in localPreviews" :key="i" :src="u"
           style="height:70px;width:70px;object-fit:cover;border:1px solid #eee;border-radius:6px" />
    </div>

    <div v-if="errMsg" style="color:#c0392b;margin-top:10px">{{ errMsg }}</div>
    <div v-if="exp" class="muted" style="margin-top:10px">
      本次共 {{ exp.sample_count }} 张测试图片，覆盖 {{ exp.color_count }} 个色系（模型真实推理，无静态结果）
    </div>
  </div>

  <!-- 训练阶段离线结果（各 pth 权重） -->
  <div class="card">
    <h2>训练阶段结果（各 .pth 权重真实训练指标）</h2>
    <p v-if="trainErr" style="color:#c0392b">{{ trainErr }}</p>
    <template v-else-if="train">
      <p class="muted">
        训练配置：{{ train.config.n_way }}-way {{ train.config.k_shot }}-shot，
        {{ train.config.epochs }} epochs × {{ train.config.episodes }} episodes，
        val/test 各 {{ train.config.val_episodes }}/{{ train.config.test_episodes }} episodes；
        训练类 {{ train.train_classes.join('/') }}，验证类 {{ train.val_classes.join('/') }}，
        测试类（新类）{{ train.test_classes.join('/') }}。
      </p>
      <div class="grid2">
        <div>
          <table>
            <thead>
              <tr>
                <th>权重方案</th>
                <th>验证集最佳准确率</th>
                <th>测试集准确率(新类)</th>
                <th>权重文件</th>
                <th>是否用于推理</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="r in train.results" :key="r.name">
                <td><strong>{{ r.label }}</strong></td>
                <td>{{ r.best_val_acc === null ? '—' : r.best_val_acc }}</td>
                <td>{{ r.test_acc }}</td>
                <td class="muted">{{ r.ckpt_name }}</td>
                <td :class="r.used_in_inference ? 'correct' : 'muted'">
                  {{ r.used_in_inference ? '是（Tab4/Tab5 使用）' : '否' }}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
        <div>
          <EChart :option="trainOption" />
        </div>
      </div>
    </template>
    <p v-else class="muted">加载中…</p>
  </div>

  <template v-if="exp">
    <div class="grid2">
      <div class="card">
        <h2>本次批量验证 · 指标对比</h2>
        <table>
          <thead>
            <tr>
              <th>模型方案</th>
              <th>分类准确率</th>
              <th>正确/总数</th>
              <th>单张平均耗时(ms)</th>
              <th>特征分布偏移度</th>
              <th>消融设置说明</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="r in exp.groups" :key="r.key">
              <td><strong>{{ r.model_name }}</strong></td>
              <td>{{ r.acc_text }}</td>
              <td>{{ r.correct }}/{{ r.total }}</td>
              <td>{{ r.infer_time }}</td>
              <td>{{ r.shift }}</td>
              <td class="muted">{{ r.note }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="card">
        <h2>准确率 / 特征分布偏移对比</h2>
        <EChart :option="expOption" />
      </div>
    </div>

    <div class="card">
      <h2>样本预测详情</h2>
      <table>
        <thead>
          <tr>
            <th>序号</th>
            <th>图片</th>
            <th>真实色系</th>
            <th>Baseline 预测</th>
            <th>MAML 预测</th>
            <th>Ours(校准+原型) 预测</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="f in exp.sample_list" :key="f.id">
            <td>{{ f.id }}</td>
            <td><img :src="f.img_url" style="height:64px;width:64px;object-fit:cover;border-radius:4px" /></td>
            <td>{{ f.true_label }}</td>
            <td :class="f.baseline_ok ? 'correct' : 'err'">{{ f.baseline_pred }}</td>
            <td :class="f.maml_ok ? 'correct' : 'err'">{{ f.maml_pred }}</td>
            <td :class="f.ours_ok ? 'correct' : 'err'">{{ f.ours_pred }}</td>
          </tr>
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2>消融实验分析</h2>
      <p class="muted">{{ exp.ablation_text }}</p>
    </div>
  </template>
</template>

<script setup>
import { ref, computed, onMounted } from 'vue'
import { api } from '../api'
import EChart from '../components/EChart.vue'

const exp = ref(null)
const loading = ref(false)
const errMsg = ref('')
const pickedFiles = ref([])
const localPreviews = ref([])

const train = ref(null)
const trainErr = ref('')

const expOption = computed(() => {
  const g = exp.value?.groups || []
  return {
    tooltip: { trigger: 'axis' },
    legend: { data: ['分类准确率', '特征分布偏移度'] },
    grid: { left: 60, right: 60, top: 50, bottom: 60 },
    xAxis: { type: 'category', data: g.map((x) => x.model_name), axisLabel: { rotate: 15 } },
    yAxis: [
      { type: 'value', name: '准确率', max: 1 },
      { type: 'value', name: '偏移度' }
    ],
    series: [
      { name: '分类准确率', type: 'bar', data: g.map((x) => x.acc ?? 0), itemStyle: { color: '#c0392b' } },
      { name: '特征分布偏移度', type: 'bar', yAxisIndex: 1, data: g.map((x) => x.shift), itemStyle: { color: '#2563eb' } }
    ]
  }
})

const trainOption = computed(() => {
  const rows = train.value?.results || []
  return {
    tooltip: { trigger: 'axis' },
    grid: { left: 60, right: 30, top: 40, bottom: 70 },
    xAxis: { type: 'category', data: rows.map((r) => r.label), axisLabel: { rotate: 20, fontSize: 10 } },
    yAxis: { type: 'value', name: '准确率', max: 1 },
    series: [
      {
        name: '测试集准确率(新类)',
        type: 'bar',
        data: rows.map((r) => r.test_acc),
        itemStyle: { color: '#c0392b' },
        label: { show: true, position: 'top' }
      }
    ]
  }
})

function onFiles(e) {
  errMsg.value = ''
  exp.value = null
  const files = Array.from(e.target.files || [])
  pickedFiles.value = files
  localPreviews.value = files.map((f) => URL.createObjectURL(f))
}

async function runFromDataset() {
  loading.value = true
  errMsg.value = ''
  try {
    exp.value = await api.runFewShotBatch({ sampleCount: 15, seed: 42 })
  } catch (e) {
    errMsg.value = '批量验证失败：' + (e?.message || e)
  } finally {
    loading.value = false
  }
}

async function runFromFiles() {
  loading.value = true
  errMsg.value = ''
  try {
    exp.value = await api.runFewShotBatch({ sampleCount: pickedFiles.value.length || 15, files: pickedFiles.value })
  } catch (e) {
    errMsg.value = '批量验证失败：' + (e?.message || e)
  } finally {
    loading.value = false
  }
}

onMounted(async () => {
  try {
    train.value = await api.fewShotTrainResults()
  } catch (e) {
    trainErr.value = '训练结果加载失败：' + (e?.message || e)
  }
})
</script>

<style scoped>
.err { color: #c0392b; }
.correct { color: #27ae60; }
.muted { color: #666; }
.row { display: flex; }
.btn {
  display: inline-block;
  padding: 6px 12px;
  border: 1px solid #c0392b;
  color: #c0392b;
  border-radius: 6px;
  cursor: pointer;
}
</style>
