<template>
  <div class="content-container p-0 d-flex flex-column" style="height: calc(100vh - 61px);">
    <!-- Floating Map Control Toolbar -->
    <div class="map-toolbar bg-white border-bottom px-4 py-2 d-flex justify-content-between align-items-center shadow-sm">
      <div class="d-flex align-items-center gap-3">
        <div>
          <h2 class="h6 fw-bold text-dark mb-0">Bengaluru Downscaled NO₂ Surface Distribution</h2>
          <small class="text-secondary">
            Spatial downscaling at ~1.3 km resolution using {{ modelName }}
            <span v-if="gridDate"> ({{ gridDate }})</span>
          </small>
        </div>
      </div>

      <div class="d-flex align-items-center gap-3">
        <!-- Layer Toggles -->
        <div class="form-check form-switch mb-0 small">
          <input class="form-check-input" type="checkbox" id="toggleGrid" v-model="showGrid" @change="toggleGridLayer">
          <label class="form-check-label text-dark fw-medium" for="toggleGrid">Prediction Grid</label>
        </div>

        <div class="form-check form-switch mb-0 small">
          <input class="form-check-input" type="checkbox" id="toggleStations" v-model="showStations" @change="toggleStationsLayer">
          <label class="form-check-label text-dark fw-medium" for="toggleStations">Ground Stations</label>
        </div>

        <!-- Opacity Slider -->
        <div class="d-flex align-items-center gap-2 border-start ps-3" style="width: 170px;">
          <small class="text-secondary text-nowrap" style="font-size: 0.75rem;">Opacity:</small>
          <input type="range" class="form-range" min="0.1" max="0.9" step="0.05" v-model="gridOpacity" @input="updateOpacity">
        </div>

        <!-- Download Map Image Button -->
        <button
          class="btn btn-sm btn-primary-custom d-flex align-items-center gap-1 text-nowrap"
          :disabled="exporting || loading"
          @click="downloadMapImage"
          title="Download map with NO₂ grid overlay as PNG"
        >
          <span v-if="exporting" class="spinner-border spinner-border-sm" role="status"></span>
          <i v-else class="bi bi-download"></i>
          <span>{{ exporting ? 'Exporting...' : 'Download PNG' }}</span>
        </button>
      </div>
    </div>

    <!-- Map Container -->
    <div ref="mapExportRef" class="position-relative flex-grow-1">
      <div id="spatialMap" style="width: 100%; height: 100%;"></div>

      <!-- Loading Overlay -->
      <div v-if="loading" class="position-absolute top-50 start-50 translate-middle bg-white p-3 rounded-3 shadow text-center" style="z-index: 1000;">
        <div class="spinner-border spinner-border-sm text-success me-2" role="status"></div>
        <span class="small fw-semibold text-dark">Loading Bengaluru Spatial Grid...</span>
      </div>

      <!-- Floating Legend -->
      <div class="floating-legend bg-white p-3 rounded-2 shadow-sm border">
        <div class="fw-bold small text-dark mb-1">Predicted Surface NO₂ (µg/m³)</div>
        <div class="legend-bar mb-1"></div>
        <div class="d-flex justify-content-between text-muted" style="font-size: 0.72rem;">
          <span>15</span>
          <span>25</span>
          <span>35</span>
          <span>45</span>
          <span>55+</span>
        </div>
        <div class="text-secondary mt-2 pt-2 border-top" style="font-size: 0.72rem;">
          <i class="bi bi-info-circle me-1"></i> Click any polygon cell to inspect local environmental features.
        </div>
      </div>

      <!-- Cell Inspection Detail Popup Card (Bottom Left) -->
      <div v-if="inspectedCell" class="floating-inspect bg-white p-3 rounded-2 shadow border">
        <div class="d-flex justify-content-between align-items-start mb-2 border-bottom pb-1">
          <div>
            <span class="badge badge-accent mb-1">{{ inspectedCell.cell_id }}</span>
            <div class="fw-bold text-dark small">Grid Cell Inspection</div>
            <small class="text-muted">Lat: {{ inspectedCell.center_lat }} | Lon: {{ inspectedCell.center_lon }}</small>
          </div>
          <button class="btn-close btn-close-sm" @click="inspectedCell = null"></button>
        </div>

        <div class="mb-2 text-center p-2 rounded bg-light border">
          <small class="text-secondary" style="font-size: 0.7rem;">PREDICTED NO₂ CONCENTRATION</small>
          <div class="fs-4 fw-bold text-success">{{ inspectedCell.predicted_no2 }} <span class="fs-6 fw-normal text-secondary">µg/m³</span></div>
        </div>

        <table class="table table-sm table-borderless small mb-0" style="font-size: 0.75rem;">
          <tbody>
            <tr>
              <td class="text-secondary py-0">Satellite TROPOMI:</td>
              <td class="fw-semibold text-end py-0">{{ inspectedCell.satellite_no2 }} ×10⁻⁵</td>
            </tr>
            <tr>
              <td class="text-secondary py-0">Pop. Density (3km):</td>
              <td class="fw-semibold text-end py-0">{{ inspectedCell.pop_density_3km?.toLocaleString() }} /km²</td>
            </tr>
            <tr>
              <td class="text-secondary py-0">Road Density (3km):</td>
              <td class="fw-semibold text-end py-0">{{ inspectedCell.road_density_3km?.toFixed(2) }} km/km²</td>
            </tr>
            <tr>
              <td class="text-secondary py-0">Built Surface:</td>
              <td class="fw-semibold text-end py-0">{{ (inspectedCell.built_3km * 100)?.toFixed(1) }}%</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { apiService } from '@/services/api'
import L from 'leaflet'
import html2canvas from 'html2canvas'

const loading = ref(true)
const exporting = ref(false)
const mapExportRef = ref(null)
const showGrid = ref(true)
const showStations = ref(true)
const gridOpacity = ref(0.65)
const inspectedCell = ref(null)
const modelName = ref('Active Regression Model')
const gridDate = ref('')

let map = null
let geojsonLayer = null
let stationsLayer = null

// Continuous Color scale for NO2: from Green (15) to Yellow (28) to Orange (40) to Dark Red (55+)
function getColor(val) {
  if (val <= 18) return '#22C55E'  // Clean green
  if (val <= 24) return '#84CC16'  // Lime
  if (val <= 30) return '#EAB308'  // Yellow
  if (val <= 38) return '#F97316'  // Orange
  if (val <= 46) return '#EF4444'  // Red
  return '#991B1B'                 // Deep Red
}

function styleFeature(feature) {
  const val = feature.properties?.predicted_no2 || 20
  return {
    fillColor: getColor(val),
    weight: 0.8,
    opacity: 0.8,
    color: '#FFFFFF',
    fillOpacity: parseFloat(gridOpacity.value)
  }
}

async function initSpatialMap() {
  map = L.map('spatialMap', { attributionControl: false, preferCanvas: true }).setView([12.975, 77.60], 11)
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 18,
    crossOrigin: 'anonymous'
  }).addTo(map)

  try {
    // 1. Load Bengaluru GeoJSON predictions
    const res = await apiService.getBengaluruSpatialMap()
    const geojsonData = res.data
    modelName.value = geojsonData?.metadata?.model || 'Active Regression Model'
    gridDate.value = geojsonData?.metadata?.date || ''

    geojsonLayer = L.geoJSON(geojsonData, {
      style: styleFeature,
      onEachFeature: (feature, layer) => {
        layer.on({
          mouseover: (e) => {
            const l = e.target
            l.setStyle({ weight: 2.5, color: '#1E293B', fillOpacity: 0.85 })
            l.bringToFront()
          },
          mouseout: (e) => {
            geojsonLayer.resetStyle(e.target)
          },
          click: (e) => {
            inspectedCell.value = feature.properties
          }
        })

        layer.bindTooltip(`
          <b>${feature.properties.cell_id}</b><br/>
          Predicted NO₂: <b>${feature.properties.predicted_no2} µg/m³</b>
        `)
      }
    }).addTo(map)

    // Fit map bounds to Bengaluru prediction grid
    if (geojsonLayer.getBounds().isValid()) {
      map.fitBounds(geojsonLayer.getBounds(), { padding: [20, 20] })
    }

    // 2. Load Bengaluru Stations Overlay
    loadBengaluruStations()
    loading.value = false
  } catch (err) {
    console.error('Failed to load spatial map data:', err)
    loading.value = false
  }
}

async function loadBengaluruStations() {
  try {
    const res = await apiService.getStations()
    const allStations = res.data || []
    const blrStations = allStations.filter(s =>
      s.station.toLowerCase().includes('bangalore') || s.station.toLowerCase().includes('bengaluru')
    )

    stationsLayer = L.layerGroup()
    blrStations.forEach(st => {
      const marker = L.circleMarker([st.lat, st.lon], {
        radius: 7,
        fillColor: '#0F766E',
        color: '#FFFFFF',
        weight: 2,
        opacity: 1,
        fillOpacity: 0.95
      })

      marker.bindPopup(`
        <div style="font-size: 0.82rem;">
          <span class="badge bg-secondary mb-1">CPCB Ground Station</span>
          <div class="fw-bold">${st.station}</div>
          <div>Observed Mean: <b>${st.mean_ground_no2} µg/m³</b></div>
          <div>Coordinates: ${st.lat}, ${st.lon}</div>
        </div>
      `)
      stationsLayer.addLayer(marker)
    })

    if (showStations.value) {
      stationsLayer.addTo(map)
    }
  } catch (err) {
    console.error('Failed to load Bengaluru stations overlay:', err)
  }
}

function toggleGridLayer() {
  if (!map || !geojsonLayer) return
  if (showGrid.value) {
    map.addLayer(geojsonLayer)
  } else {
    map.removeLayer(geojsonLayer)
  }
}

function toggleStationsLayer() {
  if (!map || !stationsLayer) return
  if (showStations.value) {
    map.addLayer(stationsLayer)
  } else {
    map.removeLayer(stationsLayer)
  }
}

function updateOpacity() {
  if (!geojsonLayer) return
  geojsonLayer.setStyle((feature) => styleFeature(feature))
}

async function downloadMapImage() {
  if (!mapExportRef.value || exporting.value) return
  exporting.value = true
  try {
    const canvas = await html2canvas(mapExportRef.value, {
      useCORS: true,
      allowTaint: false,
      scale: 2,
      backgroundColor: '#F8FAFC'
    })
    const link = document.createElement('a')
    const dateSuffix = gridDate.value || 'latest'
    link.download = `bengaluru-no2-spatial-grid-${dateSuffix}.png`
    link.href = canvas.toDataURL('image/png')
    link.click()
  } catch (err) {
    console.error('Failed to export map image:', err)
  } finally {
    exporting.value = false
  }
}

onMounted(() => {
  initSpatialMap()
})
</script>

<style scoped>
.map-toolbar {
  z-index: 10;
}
.floating-legend {
  position: absolute;
  bottom: 24px;
  right: 24px;
  z-index: 1000;
  width: 260px;
}
.legend-bar {
  height: 12px;
  border-radius: 3px;
  background: linear-gradient(to right, #22C55E 0%, #84CC16 25%, #EAB308 50%, #F97316 75%, #991B1B 100%);
}
.floating-inspect {
  position: absolute;
  bottom: 24px;
  left: 24px;
  z-index: 1000;
  width: 290px;
}
</style>
