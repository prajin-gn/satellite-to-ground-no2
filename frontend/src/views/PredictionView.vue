<template>
  <div class="content-container">
    <!-- Header -->
    <div class="mb-4 d-flex justify-content-between align-items-center">
      <div>
        <h2 class="h4 fw-bold text-dark mb-1">Location-Based NO₂ Prediction</h2>
        <p class="text-secondary mb-0 small">
          Estimate ground-level nitrogen dioxide concentrations by selecting any point within the Bengaluru metropolitan study area.
        </p>
      </div>
      <div class="d-flex align-items-center gap-2">
        <span v-if="activeObservationDate" class="badge bg-white text-dark border shadow-sm">
          <i class="bi bi-calendar-event text-success me-1"></i> Data: {{ activeObservationDate }}
        </span>
        <!-- <span class="badge badge-accent align-self-center">
          Offline Pre-Downloaded Spatial Lookup
        </span> -->
      </div>
    </div>

    <div class="row g-4">
      <!-- Left Column: Map Picker & Coordinate Form -->
      <div class="col-lg-7">
        <div class="card border-0 shadow-sm rounded-3 p-4 bg-white h-100">
          <div class="d-flex justify-content-between align-items-center mb-2">
            <div>
              <h6 class="fw-bold mb-0">Select Coordinate on Map</h6>
              <small class="text-secondary">Click anywhere within the highlighted Bengaluru bounding area</small>
            </div>
            <button class="btn btn-sm btn-outline-secondary" @click="resetToCityCenter">
              <i class="bi bi-geo-alt"></i> Bengaluru Center
            </button>
          </div>

          <!-- Location Search Bar -->
          <div class="position-relative mb-2">
            <div class="input-group input-group-sm">
              <span class="input-group-text bg-white text-secondary">
                <i class="bi bi-search"></i>
              </span>
              <input
                type="text"
                class="form-control"
                v-model="searchQuery"
                @keyup.enter="searchLocation"
                placeholder="Search Bengaluru location (e.g., Indiranagar, Whitefield, Silk Board)..."
              />
              <button
                class="btn btn-outline-secondary"
                type="button"
                :disabled="searchingLocation || !searchQuery.trim()"
                @click="searchLocation"
              >
                <span v-if="searchingLocation" class="spinner-border spinner-border-sm" role="status"></span>
                <span v-else>Search</span>
              </button>
            </div>
            <div
              v-if="searchResults.length > 0"
              class="list-group position-absolute w-100 shadow-sm mt-1"
              style="z-index: 1050; max-height: 200px; overflow-y: auto;"
            >
              <button
                v-for="(item, idx) in searchResults"
                :key="idx"
                type="button"
                class="list-group-item list-group-item-action py-2 px-3 small"
                @click="selectSearchResult(item)"
              >
                <div class="fw-semibold text-dark text-truncate">{{ item.display_name }}</div>
                <small class="text-muted">{{ parseFloat(item.lat).toFixed(4) }}°N, {{ parseFloat(item.lon).toFixed(4) }}°E</small>
              </button>
            </div>
            <div v-if="searchError" class="text-danger small mt-1">{{ searchError }}</div>
          </div>

          <!-- Leaflet Map Picker -->
          <div id="pickerMap" style="height: 420px; border-radius: 6px; border: 1px solid var(--border-color);" class="mb-3"></div>

          <!-- Coordinate Input Form -->
          <div class="row g-2 align-items-end">
            <div class="col-md-4">
              <label class="form-label small fw-semibold text-secondary mb-1">Latitude (°N)</label>
              <input type="number" step="0.0001" class="form-control form-control-sm" v-model.number="latInput" @input="onManualInput">
            </div>
            <div class="col-md-4">
              <label class="form-label small fw-semibold text-secondary mb-1">Longitude (°E)</label>
              <input type="number" step="0.0001" class="form-control form-control-sm" v-model.number="lonInput" @input="onManualInput">
            </div>
            <div class="col-md-4">
              <button class="btn btn-sm btn-primary-custom w-100" :disabled="predicting" @click="submitPrediction">
                <span v-if="predicting" class="spinner-border spinner-border-sm me-1" role="status"></span>
                <i v-else class="bi bi-cpu me-1"></i> Predict NO₂
              </button>
            </div>
          </div>
          <div class="text-muted mt-2" style="font-size: 0.75rem;">
            Supported bounds: <b>12.80°N – 13.15°N</b>, <b>77.45°E – 77.78°E</b>. Coordinate updates reflect dynamically on the map.
          </div>
        </div>
      </div>

      <!-- Right Column: Prediction Output Card -->
      <div class="col-lg-5">
        <div class="card border-0 shadow-sm rounded-3 p-4 bg-white h-100">
          <h6 class="fw-bold mb-3 text-dark border-bottom pb-2">Prediction Inference Result</h6>

          <!-- Error Alert if Outside Boundary -->
          <div v-if="predictionError" class="alert alert-danger py-3 px-3 mb-3 small" role="alert">
            <div class="d-flex">
              <i class="bi bi-exclamation-triangle-fill fs-5 me-2 flex-shrink-0 text-danger"></i>
              <div>
                <strong class="d-block mb-1">Unsupported Location</strong>
                <span>{{ predictionError }}</span>
              </div>
            </div>
          </div>

          <!-- Loading State -->
          <div v-if="predicting" class="text-center py-5">
            <div class="spinner-border text-success" role="status"></div>
            <p class="text-muted small mt-2">Retrieving pre-downloaded features and running inference pipeline...</p>
          </div>

          <!-- Success State -->
          <div v-else-if="predictionResult">
            <!-- Main Concentration Card -->
            <div class="p-3 rounded-3 mb-3 text-center" :class="getConcentrationBg(predictionResult.predicted_no2)">
              <small class="text-uppercase fw-bold text-secondary" style="font-size: 0.72rem; letter-spacing: 0.05em;">Estimated Ground NO₂ Concentration</small>
              <div class="display-5 fw-bold my-1" :class="getConcentrationText(predictionResult.predicted_no2)">
                {{ predictionResult.predicted_no2 }}
                <span class="fs-5 text-secondary fw-normal">µg/m³</span>
              </div>
              <span class="badge" :class="getConcentrationBadge(predictionResult.predicted_no2)">
                {{ getAirQualityLabel(predictionResult.predicted_no2) }}
              </span>
            </div>

            <!-- Coordinate & Proximity Metadata -->
            <div class="row g-2 mb-3">
              <div class="col-6">
                <div class="p-2 border rounded bg-light h-100">
                  <div class="text-secondary small" style="font-size: 0.72rem;">SELECTED LAT/LON</div>
                  <div class="fw-semibold text-dark small">{{ predictionResult.latitude?.toFixed(4) }}, {{ predictionResult.longitude?.toFixed(4) }}</div>
                </div>
              </div>
              <div class="col-6">
                <div class="p-2 border rounded bg-light h-100">
                  <div class="text-secondary small" style="font-size: 0.72rem;">NEAREST CELL</div>
                  <div class="fw-semibold text-dark small text-truncate" :title="predictionResult.nearest_cell_id">{{ predictionResult.nearest_cell_id }} ({{ predictionResult.distance_km?.toFixed(1) }} km)</div>
                </div>
              </div>
              <!-- <div class="col-4">
                <div class="p-2 border rounded bg-light">
                  <div class="text-secondary small" style="font-size: 0.72rem;">OBSERVATION DATE</div>
                  <div class="fw-semibold text-success small">{{ predictionResult.observation_date || activeObservationDate || 'Available' }}</div>
                </div>
              </div> -->
            </div>

            <!-- Associated Input Environmental Features -->
            <h6 class="fw-semibold text-dark small text-uppercase mb-2" style="letter-spacing: 0.04em;">Model Input Features at Location</h6>
            <div class="table-responsive" style="max-height: 200px; overflow-y: auto;">
              <table class="table table-sm table-borderless small mb-0">
                <tbody>
                  <tr>
                    <td class="text-secondary py-1">Satellite TROPOMI NO₂:</td>
                    <td class="fw-medium text-end py-1">{{ predictionResult.features?.satellite_no2_scaled }} ×10⁻⁵ mol/m²</td>
                  </tr>
                  <tr>
                    <td class="text-secondary py-1">Cloud Fraction:</td>
                    <td class="fw-medium text-end py-1">{{ predictionResult.features?.cloud_fraction }}</td>
                  </tr>
                  <tr>
                    <td class="text-secondary py-1">Population Density (3km):</td>
                    <td class="fw-medium text-end py-1">{{ predictionResult.features?.population_density_3km?.toLocaleString() }} / km²</td>
                  </tr>
                  <tr>
                    <td class="text-secondary py-1">Road Density (3km):</td>
                    <td class="fw-medium text-end py-1">{{ predictionResult.features?.road_density_3km }} km/km²</td>
                  </tr>
                  <tr>
                    <td class="text-secondary py-1">Major Highway Density:</td>
                    <td class="fw-medium text-end py-1">{{ predictionResult.features?.major_road_density_3km }} km/km²</td>
                  </tr>
                  <tr>
                    <td class="text-secondary py-1">Built-up Surface:</td>
                    <td class="fw-medium text-end py-1">{{ (predictionResult.features?.built_3km * 100)?.toFixed(1) }}%</td>
                  </tr>
                  <tr>
                    <td class="text-secondary py-1">Vegetation (NDVI 3km):</td>
                    <td class="fw-medium text-end py-1">{{ predictionResult.features?.NDVI_3km }}</td>
                  </tr>
                  <tr>
                    <td class="text-secondary py-1">Surface Elevation:</td>
                    <td class="fw-medium text-end py-1">{{ predictionResult.features?.elevation_3km }} m</td>
                  </tr>
                </tbody>
              </table>
            </div>

            <div class="alert alert-light border py-2 px-2 mt-3 mb-0" style="font-size: 0.72rem; color: #64748B;">
              <i class="bi bi-info-circle me-1"></i>
              <b>Model Estimate:</b> This concentration is derived via machine learning downscaling from satellite observations and geographical features; it is not a direct live hardware sensor reading.
            </div>
          </div>

          <!-- Empty State -->
          <div v-else class="text-center py-5 my-auto text-secondary">
            <i class="bi bi-pin-map text-muted fs-3 mb-2 d-block"></i>
            <div class="fw-medium">Ready for Location Inference</div>
            <small class="text-muted">Click any point inside Bengaluru on the map or input coordinates and click "Predict NO₂".</small>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { apiService } from '@/services/api'
import L from 'leaflet'

const latInput = ref(12.9716)
const lonInput = ref(77.5946)

const predicting = ref(false)
const predictionResult = ref(null)
const predictionError = ref('')
const activeObservationDate = ref('')

const searchQuery = ref('')
const searchingLocation = ref(false)
const searchResults = ref([])
const searchError = ref('')

let map = null
let marker = null
let boundsPolygon = null

function getConcentrationBg(val) {
  if (val < 20) return 'bg-success bg-opacity-10'
  if (val < 40) return 'bg-warning bg-opacity-10'
  if (val < 60) return 'bg-warning bg-opacity-25'
  return 'bg-danger bg-opacity-10'
}

function getConcentrationText(val) {
  if (val < 20) return 'text-success'
  if (val < 40) return 'text-warning'
  if (val < 60) return 'text-danger'
  return 'text-danger'
}

function getConcentrationBadge(val) {
  if (val < 20) return 'bg-success'
  if (val < 40) return 'bg-warning text-dark'
  if (val < 60) return 'bg-warning text-dark'
  return 'bg-danger'
}

function getAirQualityLabel(val) {
  if (val < 20) return 'Good Quality'
  if (val < 40) return 'Moderate'
  if (val < 60) return 'Unhealthy for Sensitive Groups'
  return 'Severe / Polluted'
}

function initMap() {
  map = L.map('pickerMap', { attributionControl: false }).setView([12.9716, 77.5946], 11)
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 18
  }).addTo(map)

  // Draw Bengaluru Coverage Bounding Rectangle
  const bounds = [
    [12.80, 77.45],
    [13.15, 77.78]
  ]
  boundsPolygon = L.rectangle(bounds, {
    color: '#16856B',
    weight: 2,
    dashArray: '4, 4',
    fillColor: '#16856B',
    fillOpacity: 0.05
  }).addTo(map)

  // Location Picker Marker
  marker = L.marker([latInput.value, lonInput.value], { draggable: true }).addTo(map)

  marker.on('dragend', (e) => {
    const pos = e.target.getLatLng()
    latInput.value = parseFloat(pos.lat.toFixed(4))
    lonInput.value = parseFloat(pos.lng.toFixed(4))
    submitPrediction()
  })

  map.on('click', (e) => {
    latInput.value = parseFloat(e.latlng.lat.toFixed(4))
    lonInput.value = parseFloat(e.latlng.lng.toFixed(4))
    marker.setLatLng([latInput.value, lonInput.value])
    submitPrediction()
  })
}

function onManualInput() {
  if (latInput.value && lonInput.value && marker) {
    marker.setLatLng([latInput.value, lonInput.value])
    map.panTo([latInput.value, lonInput.value])
  }
}

function resetToCityCenter() {
  latInput.value = 12.9716
  lonInput.value = 77.5946
  searchResults.value = []
  searchError.value = ''
  if (marker && map) {
    marker.setLatLng([12.9716, 77.5946])
    map.setView([12.9716, 77.5946], 12)
  }
  submitPrediction()
}

async function searchLocation() {
  const query = searchQuery.value.trim()
  if (!query) return

  searchingLocation.value = true
  searchError.value = ''
  searchResults.value = []

  try {
    const params = new URLSearchParams({
      q: query,
      format: 'json',
      limit: '5',
      viewbox: '77.45,13.15,77.78,12.80',
      bounded: '1'
    })
    const resp = await fetch(`https://nominatim.openstreetmap.org/search?${params.toString()}`, {
      headers: { Accept: 'application/json' }
    })
    if (!resp.ok) throw new Error('Geocoding service unavailable')
    const data = await resp.json()
    if (!data || data.length === 0) {
      searchError.value = 'No matching locations found within Bengaluru bounds.'
    } else if (data.length === 1) {
      selectSearchResult(data[0])
    } else {
      searchResults.value = data
    }
  } catch (err) {
    searchError.value = 'Could not search location right now. Please try clicking the map.'
  } finally {
    searchingLocation.value = false
  }
}

function selectSearchResult(item) {
  const lat = parseFloat(parseFloat(item.lat).toFixed(4))
  const lon = parseFloat(parseFloat(item.lon).toFixed(4))
  latInput.value = lat
  lonInput.value = lon
  searchResults.value = []
  searchError.value = ''
  if (marker && map) {
    marker.setLatLng([lat, lon])
    map.setView([lat, lon], 13)
  }
  submitPrediction()
}

async function fetchGridInfo() {
  try {
    const res = await apiService.getGridInfo()
    if (res.data?.observation_date) {
      activeObservationDate.value = res.data.observation_date
    }
  } catch (err) {
    console.debug('Grid metadata not available yet', err)
  }
}

async function submitPrediction() {
  predicting.value = true
  predictionError.value = ''
  predictionResult.value = null

  try {
    const res = await apiService.predictLocation(latInput.value, lonInput.value)
    if (res.data.status === 'error') {
      predictionError.value = res.data.message
    } else {
      predictionResult.value = res.data
      if (res.data.observation_date && !activeObservationDate.value) {
        activeObservationDate.value = res.data.observation_date
      }
    }
  } catch (err) {
    predictionError.value = err.response?.data?.message || 'Error executing model inference. Please try again.'
  } finally {
    predicting.value = false
  }
}

onMounted(() => {
  initMap()
  fetchGridInfo()
  submitPrediction()
})
</script>
