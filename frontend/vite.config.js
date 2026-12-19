import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      // 全部 /api 请求代理到 FastAPI 后端，前端代码中只写相对路径
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true }
    }
  },
  build: {
    outDir: 'dist',
    chunkSizeWarningLimit: 1500,
    rollupOptions: {
      output: {
        // 拆包：G6 与 ECharts 体积大，单独分包便于浏览器缓存
        manualChunks: {
          vue: ['vue', 'vue-router'],
          g6: ['@antv/g6'],
          echarts: ['echarts']
        }
      }
    }
  }
})
