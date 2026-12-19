<template>
  <header class="app-header">
    <h1>口红知识图谱多跳推理搜索系统</h1>
  </header>
  <nav class="tabs">
    <router-link
      v-for="r in tabRoutes"
      :key="r.path"
      :to="r.path"
      :class="{ active: route.path === r.path }"
    >{{ r.meta.title }}</router-link>
  </nav>
  <main class="page">
    <router-view />
  </main>
</template>

<script setup>
import { useRoute, useRouter } from 'vue-router'
import { computed, onMounted } from 'vue'

const route = useRoute()
const router = useRouter()

// 4 个 Tab 直接由路由表生成，新增页面只改 router.js
const tabRoutes = computed(() => router.getRoutes().filter(r => r.meta && r.meta.title))

onMounted(() => {
  if (route.path === '/') router.replace('/graph')
})
</script>

<style scoped>
.app-header {
  background: #b9445b;
  color: white;
  padding: 16px 24px;
  margin: 0;
}
.app-header h1 {
  margin: 0;
  font-size: 22px;
}
.tabs {
  display: flex;
  background: #f7f7f7;
  border-bottom: 1px solid #ddd;
}
.tabs a {
  padding: 12px 20px;
  text-decoration: none;
  color: #333;
}
.tabs a.active {
  color: #b9445b;
  border-bottom: 2px solid #b9445b;
  font-weight: bold;
}
.page {
  padding: 16px;
}
</style>
