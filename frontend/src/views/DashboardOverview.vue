<template>
  <div class="content-container">
    <!-- Header banner -->
    <div class="mb-4 d-flex justify-content-between align-items-start flex-wrap gap-2">
      <div>
        <h2 class="h4 fw-bold text-dark mb-1">AI-Based Spatial Downscaling of Satellite NO₂ Maps</h2>
        <p class="text-secondary mb-0" style="font-size: 0.9rem;">
          High-resolution estimation of surface nitrogen dioxide concentrations across Bengaluru by combining Sentinel-5P TROPOMI satellite observations with multi-buffer environmental features.
        </p>
      </div>
      <span v-if="summary.primary_model_name" class="badge badge-accent align-self-center">
        {{ summary.primary_model_name }}
      </span>
    </div>

    <!-- Loading State -->
    <div v-if="loading" class="text-center py-5">
      <div class="spinner-border text-success" role="status">
        <span class="visually-hidden">Loading dashboard metrics...</span>
      </div>
      <p class="text-muted mt-2 small">Loading training data and model metrics...</p>
    </div>

    <div v-else>
      <!-- Row 1: KPI Cards -->
      <div class="row g-3 mb-4">
        <div class="col-xl-2 col-md-4 col-sm-6">
          <div class="metric-card">
            <div class="metric-label">Monitoring Stations</div>
            <div class="metric-value">{{ summary.total_stations }}</div>
            <div class="metric-subtext">{{ summary.bengaluru_stations_count }} in Bengaluru study area</div>
          </div>
        </div>

        <div class="col-xl-2 col-md-4 col-sm-6">
          <div class="metric-card">
            <div class="metric-label">Training Observations</div>
            <div class="metric-value">{{ formatNumber(summary.total_observations) }}</div>
            <div class="metric-subtext">2018–2019 CPCB Records</div>
          </div>
        </div>

        <div class="col-xl-2 col-md-4 col-sm-6">
          <div class="metric-card">
            <div class="metric-label">Holdout MAE</div>
            <div class="metric-value text-success">{{ summary.model_mae?.toFixed(2) }} <span class="fs-6 fw-normal text-secondary">µg/m³</span></div>
            <div class="metric-subtext">Mean Absolute Error</div>
          </div>
        </div>

        <div class="col-xl-2 col-md-4 col-sm-6">
          <div class="metric-card">
            <div class="metric-label">Holdout RMSE</div>
            <div class="metric-value">{{ summary.model_rmse?.toFixed(2) }} <span class="fs-6 fw-normal text-secondary">µg/m³</span></div>
            <div class="metric-subtext">Root Mean Squared Error</div>
          </div>
        </div>

        <div class="col-xl-2 col-md-4 col-sm-6">
          <div class="metric-card">
            <div class="metric-label">Model R² Score</div>
            <div class="metric-value text-primary">{{ summary.model_r2?.toFixed(3) }}</div>
            <div class="metric-subtext">{{ ((summary.model_r2 || 0) * 100).toFixed(1) }}% variance explained</div>
          </div>
        </div>

        <div class="col-xl-2 col-md-4 col-sm-6">
          <div class="metric-card">
            <div class="metric-label">Target Pollutant</div>
            <div class="metric-value">NO₂</div>
            <div class="metric-subtext">µg/m³ ground level</div>
          </div>
        </div>
      </div>

      <!-- Row 2: Charts and Map Preview -->
      <div class="row g-4 mb-4">
        <!-- Distribution Charts -->
        <div class="col-lg-6">
          <div class="card border-0 shadow-sm rounded-3 p-3 bg-white h-100">
            <div class="d-flex justify-content-between align-items-center mb-3">
              <div>
                <h6 class="fw-bold mb-0">Ground NO₂ Distribution</h6>
                <small class="text-secondary">Frequency of observed surface concentrations (µg/m³)</small>
              </div>
              <span class="badge badge-scientific">CPCB Ground</span>
            </div>
            <div style="height: 250px;">
              <canvas id="groundDistChart"></canvas>
            </div>
          </div>
        </div>

        <div class="col-lg-6">
          <div class="card border-0 shadow-sm rounded-3 p-3 bg-white h-100">
            <div class="d-flex justify-content-between align-items-center mb-3">
              <div>
                <h6 class="fw-bold mb-0">Satellite TROPOMI NO₂ Distribution</h6>
                <small class="text-secondary">Tropospheric column density (× 10⁻⁵ mol/m²)</small>
              </div>
              <span class="badge badge-scientific">Sentinel-5P</span>
            </div>
            <div style="height: 250px;">
              <canvas id="satDistChart"></canvas>
            </div>
          </div>
        </div>
      </div>

      <!-- Row 3: Map Preview & Research Methodology -->
      <div class="row g-4">
        <div class="col-lg-12">
          <div class="card border-0 shadow-sm rounded-3 p-3 bg-white">
            <div class="d-flex justify-content-between align-items-center mb-2">
              <div>
                <h6 class="fw-bold mb-0">Monitoring Station Network</h6>
                <small class="text-secondary">Preview of 181 continuous monitoring ground stations across India</small>
              </div>
              <router-link to="/explorer" class="btn btn-sm btn-outline-custom">
                Open Explorer <i class="bi bi-arrow-right ms-1"></i>
              </router-link>
            </div>
            <div id="previewMap" style="height: 320px; border-radius: 6px; border: 1px solid var(--border-color);"></div>
          </div>
        </div>

        <!-- <div class="col-lg-5">
          <div class="card border-0 shadow-sm rounded-3 p-4 bg-white h-100">
            <h6 class="fw-bold mb-3 text-dark">Research & Methodology Overview</h6>
            
            <div class="mb-3">
              <div class="fw-semibold small text-primary mb-1">
                <i class="bi bi-layers me-1"></i> 1. Multi-Source Geospatial Fusion
              </div>
              <p class="text-secondary small mb-0">
                Ground measurements from CPCB are paired temporally (within 1 hour) with Sentinel-5P TROPOMI satellite passes. Static features including OpenStreetMap road networks, WorldPop population density, Dynamic World land use, and SRTM elevation are integrated at 1km, 3km, and 5km buffers.
              </p>
            </div>

            <div class="mb-3">
              <div class="fw-semibold small text-primary mb-1">
                <i class="bi bi-cpu me-1"></i> 2. Gradient-Boosted Regression
              </div>
              <p class="text-secondary small mb-0">
                Trained with an XGBoost Regressor featuring 500 estimators and tree-based histogram binning. Preprocessed via median imputation and standard scaling in a leak-free scikit-learn pipeline.
              </p>
            </div>

            <div>
              <div class="fw-semibold small text-primary mb-1">
                <i class="bi bi-geo-alt me-1"></i> 3. Spatial Downscaling across Bengaluru
              </div>
              <p class="text-secondary small mb-0">
                Satellite column densities are downscaled to fine surface grids (~1.3 km), providing actionable localized NO₂ concentration maps across urban corridors and peripheral zones.
              </p>
            </div>
          </div>
        </div> -->
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted, nextTick } from 'vue'
import { apiService } from '@/services/api'
import Chart from 'chart.js/auto'
import L from 'leaflet'

const loading = ref(true)
const summary = ref({})
let groundChart = null
let satChart = null
let map = null

function formatNumber(val) {
  if (!val) return '0'
  return val.toLocaleString()
}

async function loadData() {
  try {
    const res = await apiService.getDashboardSummary()
    summary.value = res.data
    loading.value = false

    await nextTick()
    initCharts()
    initMap()
  } catch (err) {
    console.error('Failed to load dashboard summary:', err)
    loading.value = false
  }
}

function initCharts() {
  // Ground NO2 Distribution
  const gCanvas = document.getElementById('groundDistChart')
  if (gCanvas && summary.value.ground_no2_distribution) {
    const labels = summary.value.ground_no2_distribution.map(d => d.range)
    const data = summary.value.ground_no2_distribution.map(d => d.count)

    groundChart = new Chart(gCanvas, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: 'Observations',
          data,
          backgroundColor: '#16856B',
          borderRadius: 4
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { font: { size: 10 }, maxRotation: 45 }, grid: { display: false } },
          y: { grid: { color: '#F1F5F9' }, ticks: { font: { size: 10 } } }
        }
      }
    })
  }

  // Satellite NO2 Distribution
  const sCanvas = document.getElementById('satDistChart')
  if (sCanvas && summary.value.satellite_no2_distribution) {
    const labels = summary.value.satellite_no2_distribution.map(d => d.range)
    const data = summary.value.satellite_no2_distribution.map(d => d.count)

    satChart = new Chart(sCanvas, {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: 'Observations',
          data,
          backgroundColor: '#0F766E',
          borderRadius: 4
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { font: { size: 10 }, maxRotation: 45 }, grid: { display: false } },
          y: { grid: { color: '#F1F5F9' }, ticks: { font: { size: 10 } } }
        }
      }
    })
  }
}

async function initMap() {
  const mapContainer = document.getElementById('previewMap')
  if (!mapContainer) return

  map = L.map('previewMap', { attributionControl: false }).setView([22.0, 79.0], 4)
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 18
  }).addTo(map)

  try {
    const stRes = await apiService.getStations()
    const stations = stRes.data || []

    stations.forEach(st => {
      const isBlr = st.station.toLowerCase().includes('bangalore') || st.station.toLowerCase().includes('bengaluru')
      const circle = L.circleMarker([st.lat, st.lon], {
        radius: isBlr ? 6 : 4,
        fillColor: isBlr ? '#DC2626' : '#16856B',
        color: '#FFFFFF',
        weight: 1.5,
        opacity: 1,
        fillOpacity: 0.85
      }).addTo(map)

      circle.bindPopup(`
        <strong>${st.station}</strong><br/>
        Mean Ground NO₂: <b>${st.mean_ground_no2} µg/m³</b><br/>
        Observations: ${st.observation_count}
      `)
    })
  } catch (err) {
    console.error('Failed to load station preview markers:', err)
  }
}

onMounted(() => {
  loadData()
})
</script>
