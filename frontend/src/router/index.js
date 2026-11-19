import { createRouter, createWebHistory } from 'vue-router'
import DashboardOverview from '@/views/DashboardOverview.vue'
import DataExplorer from '@/views/DataExplorer.vue'
import ModelPerformance from '@/views/ModelPerformance.vue'
import PredictionView from '@/views/PredictionView.vue'
import SpatialMapView from '@/views/SpatialMapView.vue'

const routes = [
  {
    path: '/',
    name: 'DashboardOverview',
    component: DashboardOverview,
    meta: { title: 'Dashboard Overview' }
  },
  {
    path: '/explorer',
    name: 'DataExplorer',
    component: DataExplorer,
    meta: { title: 'Training Data Explorer' }
  },
  {
    path: '/performance',
    name: 'ModelPerformance',
    component: ModelPerformance,
    meta: { title: 'Model Performance' }
  },
  {
    path: '/prediction',
    name: 'PredictionView',
    component: PredictionView,
    meta: { title: 'Location NO₂ Prediction' }
  },
  {
    path: '/spatial',
    name: 'SpatialMapView',
    component: SpatialMapView,
    meta: { title: 'Spatial NO₂ Map' }
  },
  {
    path: '/:pathMatch(.*)*',
    redirect: '/'
  }
]

const router = createRouter({
  history: createWebHistory(),
  routes
})

router.beforeEach((to, from, next) => {
  document.title = `${to.meta.title || 'NO₂ Dashboard'} | AI Downscaling`
  next()
})

export default router
