<template>
  <div class="few-shot-page" style="padding: 24px;">
    <h2>小样本图像分类 · 口红图片识别 + 知识图谱推荐</h2>
    <div style="display: flex; gap: 32px; margin-top: 20px; flex-wrap: wrap;">
      <!-- 上传识别区 -->
      <div style="flex: 1; min-width: 320px;">
        <h3>上传口红图片</h3>
        <div
          class="upload-area"
          @click="triggerUpload"
          style="border: 2px dashed #aaa; padding: 40px; text-align: center; cursor: pointer; border-radius: 8px;"
        >
          <p>点击选择图片（jpg/png）</p>
          <input
            ref="fileInputRef"
            type="file"
            accept="image/*"
            @change="onFileChange"
            style="display: none"
          />
        </div>
        <div v-if="previewUrl" style="margin-top:16px;">
          <img :src="previewUrl" alt="预览" style="max-width: 240px; border-radius: 8px;" />
        </div>
        <button
          @click="runPredict"
          :disabled="!selectedFile || loading"
          style="margin-top:16px; padding: 8px 16px; cursor: pointer;"
        >
          {{ loading ? "识别中..." : "开始识别并推荐" }}
        </button>
        <div v-if="errMsg" style="color: red; margin-top: 12px; white-space: pre-wrap;">
          {{ errMsg }}
        </div>
      </div>
      <!-- 三套方法识别结果 -->
      <div style="flex: 1; min-width: 400px;">
        <h3>三套方法识别结果（同一张图，分别推理）</h3>
        <table border="1" cellpadding="8" cellspacing="0" style="width:100%;">
          <thead>
            <tr style="background:#eee;">
              <th>模型</th>
              <th>识别色系</th>
              <th>置信度(余弦)</th>
              <th>特征偏移度</th>
              <th>说明</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="m in (result?.methods || emptyRows)" :key="m.key">
              <td>{{ m.model }}</td>
              <td>{{ m.pred || '—' }}</td>
              <td>{{ m.conf !== undefined ? m.conf : '—' }}</td>
              <td>{{ m.shift !== undefined ? m.shift : '—' }}</td>
              <td style="color:#666">{{ noteOf(m.key) }}</td>
            </tr>
          </tbody>
        </table>
        <p style="margin-top:12px; color:#666;">
          表格数值为当前图片的真实推理输出；识别色系用改进方案（校准+原型自适应）的结果去查询知识图谱。
        </p>
      </div>
    </div>

    <!-- 同色系推荐口红（带图片） -->
    <div v-if="result" style="margin-top: 28px;">
      <h3>同色系推荐口红：{{ result.color_cn }}</h3>
      <p v-if="!recommendList.length" style="color:#c0392b;">
        知识图谱中未检索到「{{ result.color_cn }}」对应的口红（识别结果未命中图谱实体，不做伪造推荐）。
      </p>
      <div v-else class="rec-grid">
        <div v-for="item in recommendList" :key="item.name" class="rec-card">
          <div class="rec-img-box">
            <img :src="item.img" :alt="item.name" class="rec-img" @error="onImgError" />
          </div>
          <div class="rec-name">{{ item.name }}</div>
          <div class="rec-meta">
            <span v-if="item.brand">{{ item.brand }}</span>
            <span v-if="item.color_no"> · {{ item.color_no }}</span>
          </div>
          <div class="rec-meta muted">
            <span v-if="item.texture">{{ item.texture }}</span>
            <span v-if="item.color_family"> · {{ item.color_family }}</span>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
<script setup>
import { ref, computed } from 'vue'
import { api } from '../api/index.js'

const fileInputRef = ref(null)
const selectedFile = ref(null)
const previewUrl = ref('')
const loading = ref(false)
const result = ref(null)
const errMsg = ref('')
const emptyRows = [
  { key: 'baseline', model: 'Baseline ResNet12' },
  { key: 'maml', model: 'MAML 元学习' },
  { key: 'ours', model: '校准+原型自适应' }
]
const NOTES = {
  baseline: 'ResNet12 主干 + 朴素原型，无校准',
  maml: 'MAML 元学习主干 + 朴素原型',
  ours: '本项目改进方案（full.pth）'
}
const noteOf = (k) => NOTES[k] || ''

// 推荐列表：后端返回 recommend（含 img 路径），旧响应则退回 answer_list
const recommendList = computed(() => {
  const r = result.value
  if (!r) return []
  if (Array.isArray(r.recommend)) return r.recommend
  const names = r.kg_recommend?.answer_list || []
  return names.map((name) => ({ name, img: `/lip_image/${name}.jpg` }))
})

// 图片缺失时回退到默认图，避免裂图
const onImgError = (e) => {
  if (e.target.src.indexOf('default.png') === -1) {
    e.target.src = '/lip_image/default.png'
  }
}

const triggerUpload = () => {
  fileInputRef.value?.click()
}
const onFileChange = (e) => {
  errMsg.value = ''
  result.value = null
  const f = e.target.files[0]
  if (!f) return
  selectedFile.value = f
  previewUrl.value = URL.createObjectURL(f)
}
const runPredict = async () => {
  if (!selectedFile.value) return
  loading.value = true
  errMsg.value = ''
  try {
    const formData = new FormData()
    formData.append('file', selectedFile.value)
    result.value = await api.fewShotPredict(formData)
  } catch (e) {
    errMsg.value = e ? String(e.message || e) : '未知错误'
  } finally {
    loading.value = false
  }
}
</script>
<style scoped>
.rec-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
  gap: 14px;
  margin-top: 12px;
}
.rec-card {
  border: 1px solid #eee;
  border-radius: 8px;
  padding: 8px;
  background: #fff;
  text-align: center;
}
.rec-img-box {
  width: 100%;
  height: 120px;
  display: flex;
  align-items: center;
  justify-content: center;
  background: #fafafa;
  border-radius: 6px;
  overflow: hidden;
}
.rec-img {
  max-width: 100%;
  max-height: 120px;
  object-fit: contain;
}
.rec-name {
  margin-top: 8px;
  font-weight: 600;
  font-size: 13px;
}
.rec-meta {
  font-size: 12px;
  color: #555;
  margin-top: 2px;
}
.muted {
  color: #888;
}
</style>
