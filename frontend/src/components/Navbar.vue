<template>
  <header class="topbar">
    <div class="d-flex align-items-center">
      <span class="text-secondary me-2 fs-6">Platform /</span>
      <h1 class="h6 mb-0 text-dark fw-semibold">{{ currentTitle }}</h1>
    </div>

    <div class="d-flex align-items-center gap-3">
      <div class="d-flex align-items-center" style="font-size: 0.8125rem;">
        <span class="status-dot me-2" :class="isBackendHealthy ? 'dot-online' : 'dot-offline'"></span>
        <span class="text-secondary">{{ isBackendHealthy ? 'Backend API Active' : 'Connecting to API...' }}</span>
      </div>
      <span class="badge badge-accent">Bengaluru Study Region</span>
    </div>
  </header>
</template>

<script setup>
import { computed, ref, onMounted } from 'vue'
import { useRoute } from 'vue-router'
import { apiService } from '@/services/api'

const route = useRoute()
const isBackendHealthy = ref(false)

const currentTitle = computed(() => {
  return route.meta.title || 'Overview'
})

async function checkHealth() {
  try {
    const res = await apiService.checkHealth()
    isBackendHealthy.value = res.data && res.data.status === 'healthy'
  } catch {
    isBackendHealthy.value = false
  }
}

onMounted(() => {
  checkHealth()
  setInterval(checkHealth, 15000)
})
</script>

<style scoped>
.status-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  display: inline-block;
}
.dot-online {
  background-color: var(--status-success);
  box-shadow: 0 0 0 2px rgba(22, 163, 74, 0.2);
}
.dot-offline {
  background-color: var(--status-danger);
  box-shadow: 0 0 0 2px rgba(220, 38, 38, 0.2);
}
</style>
