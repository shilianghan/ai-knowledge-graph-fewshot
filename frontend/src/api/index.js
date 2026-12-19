// 统一 API 封装：全部请求 FastAPI 后端，开发环境经 vite proxy 转发
const BASE = '/api'
async function request(path, options = {}) {
  // 默认头，只有没传 body 或者 body 是 json 才会使用
  const defaultHeaders = {}
  const isJsonBody = typeof options.body === 'string'
  if (isJsonBody) {
    defaultHeaders['Content-Type'] = 'application/json'
  }
  const res = await fetch(`${BASE}${path}`, {
    headers: {
      ...defaultHeaders,
      ...options.headers
    },
    ...options
  })
  if (!res.ok) {
    let msg = res.statusText
    try {
      const data = await res.json()
      msg = data.detail || msg
    } catch (e) { /* 忽略解析失败 */ }
    throw new Error(msg)
  }
  return res.json()
}
export const api = {
  health: () => request('/health'),
  getKg: () => request('/kg'),
  getQa: () => request('/qa'),
  ask: (payload) => request('/ask', { method: 'POST', body: JSON.stringify(payload) }),
  gaHistory: () => request('/ga/history'),
  gaRun: (payload = { generations: 6, population: 8 }) =>
    request('/ga/run', { method: 'POST', body: JSON.stringify(payload) }),
  trainClassifier: () => request('/classifier/train', { method: 'POST' }),
  runExperiments: () => request('/experiments/run', { method: 'POST', body: '{}' }),
  // 新增：小样本图片上传识别（Tab5单张推理，返回三套方法结果）
  fewShotPredict: (formData) =>
    request('/fewshot/predict', { method: 'POST', body: formData }),
  // Tab4 批量小样本验证：files 为空则后端从数据集随机采样 sampleCount 张
  runFewShotBatch: ({ sampleCount = 15, seed = null, files = null } = {}) => {
    const qs = new URLSearchParams({ sample_count: String(sampleCount) })
    if (seed !== null && seed !== undefined) qs.set('seed', String(seed))
    if (files && files.length) {
      const fd = new FormData()
      Array.from(files).forEach((f) => fd.append('files', f))
      return request(`/fewshot/batch_test?${qs.toString()}`, { method: 'POST', body: fd })
    }
    return request(`/fewshot/batch_test?${qs.toString()}`, { method: 'POST', body: '{}' })
  },
  // 训练阶段离线结果（各 pth 权重的 best_val_acc / test_acc）
  fewShotTrainResults: () => request('/fewshot/train_results')
}
