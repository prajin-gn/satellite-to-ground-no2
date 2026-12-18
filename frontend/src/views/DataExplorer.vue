<template>
  <div class="content-container">
    <div class="mb-4 d-flex justify-content-between align-items-center">
      <div>
        <h2 class="h4 fw-bold text-dark mb-1">Training Data Explorer</h2>
        <p class="text-secondary mb-0 small">
          Inspect 181 continuous monitoring ground stations, associated multi-buffer features, and 44,611 paired satellite observations.
        </p>
      </div>
      <div class="d-flex gap-2">
        <span class="badge badge-scientific align-self-center">
          <i class="bi bi-geo-alt-fill text-danger me-1"></i> Bengaluru Focus Available
        </span>
      </div>
    </div>

    <!-- Row 1: Interactive Map & Station Detail Panel -->
    <div class="row g-4 mb-4">
      <!-- Station Map -->
      <div class="col-lg-7">
        <div class="card border-0 shadow-sm rounded-3 p-3 bg-white h-100">
          <div class="d-flex justify-content-between align-items-center mb-2">
            <div>
              <h6 class="fw-bold mb-0">Station Map Network</h6>
              <small class="text-secondary">Click on any marker to view comprehensive environmental buffers and measurements</small>
            </div>
            <div class="d-flex align-items-center gap-2">
              <span class="badge bg-light text-dark border">Total: {{ stations.length }}</span>
            </div>
          </div>

          <div id="explorerMap" style="height: 480px; border-radius: 6px; border: 1px solid var(--border-color);"></div>

          <!-- Legend -->
          <div class="d-flex align-items-center justify-content-between mt-2 pt-2 border-top" style="font-size: 0.75rem;">
            <span class="text-muted fw-semibold">Mean Ground NO₂ (µg/m³):</span>
            <div class="d-flex align-items-center gap-3">
              <span class="d-flex align-items-center"><span class="legend-color me-1" style="background: #16A34A;"></span> &lt; 20 (Good)</span>
              <span class="d-flex align-items-center"><span class="legend-color me-1" style="background: #EAB308;"></span> 20 – 40 (Moderate)</span>
              <span class="d-flex align-items-center"><span class="legend-color me-1" style="background: #F97316;"></span> 40 – 60 (Unhealthy)</span>
              <span class="d-flex align-items-center"><span class="legend-color me-1" style="background: #DC2626;"></span> &gt; 60 (Severe)</span>
            </div>
          </div>
        </div>
      </div>

      <!-- Station Detail Sidepanel -->
      <div class="col-lg-5">
        <div class="card border-0 shadow-sm rounded-3 p-4 bg-white h-100">
          <div v-if="loadingStation" class="text-center py-5">
            <div class="spinner-border spinner-border-sm text-success" role="status"></div>
            <p class="text-muted small mt-2">Loading station environmental details...</p>
          </div>

          <div v-else-if="selectedStation">
            <div class="d-flex justify-content-between align-items-start mb-3 border-bottom pb-2">
              <div>
                <span class="badge badge-accent mb-1">Active Station</span>
                <h5 class="fw-bold text-dark mb-0">{{ selectedStation.station }}</h5>
                <small class="text-muted">Lat: {{ selectedStation.lat }} | Lon: {{ selectedStation.lon }}</small>
              </div>
              <button class="btn btn-sm btn-outline-secondary py-0 px-2" @click="zoomToStation(selectedStation)">
                <i class="bi bi-crosshair"></i> Focus
              </button>
            </div>

            <!-- Key metrics row -->
            <div class="row g-2 mb-3">
              <div class="col-6">
                <div class="p-2 border rounded bg-light h-100">
                  <div class="text-secondary small" style="font-size: 0.72rem;">MEAN GROUND NO₂</div>
                  <div class="fw-bold text-dark fs-6">{{ selectedStation.mean_ground_no2 }} µg/m³</div>
                </div>
              </div>
              <div class="col-6">
                <div class="p-2 border rounded bg-light h-100">
                  <div class="text-secondary small" style="font-size: 0.72rem;">SATELLITE TROPOMI</div>
                  <div class="fw-bold text-dark fs-6">{{ selectedStation.mean_satellite_no2 }} <span style="font-size: 0.7rem;">×10⁻⁵</span></div>
                </div>
              </div>
              <div class="col-6">
                <div class="p-2 border rounded bg-light h-100">
                  <div class="text-secondary small" style="font-size: 0.72rem;">RECORD COUNT</div>
                  <div class="fw-bold text-dark fs-6">{{ selectedStation.observation_count }} passes</div>
                </div>
              </div>
              <div class="col-6">
                <div class="p-2 border rounded bg-light h-100">
                  <div class="text-secondary small" style="font-size: 0.72rem;">RANGE [MIN - MAX]</div>
                  <div class="fw-bold text-dark fs-6">{{ selectedStation.min_ground_no2 }} - {{ selectedStation.max_ground_no2 }}</div>
                </div>
              </div>
            </div>

            <!-- Multi-buffer Environmental features -->
            <h6 class="fw-semibold text-dark small text-uppercase mb-2" style="letter-spacing: 0.04em;">Environmental Buffer Profile (3 km)</h6>
            <div class="table-responsive mb-3" style="max-height: 140px; overflow-y: auto;">
              <table class="table table-sm table-borderless small mb-0" style="font-size: 0.8rem;">
                <tbody>
                  <tr>
                    <td class="text-secondary py-1">Population Density:</td>
                    <td class="fw-medium text-end py-1">{{ selectedStation.features?.population_density_3km?.toLocaleString() }} / km²</td>
                  </tr>
                  <tr>
                    <td class="text-secondary py-1">Road Density:</td>
                    <td class="fw-medium text-end py-1">{{ selectedStation.features?.road_density_3km?.toFixed(2) }} km/km²</td>
                  </tr>
                  <tr>
                    <td class="text-secondary py-1">Major Highway Density:</td>
                    <td class="fw-medium text-end py-1">{{ selectedStation.features?.major_road_density_3km?.toFixed(2) }} km/km²</td>
                  </tr>
                  <tr>
                    <td class="text-secondary py-1">Built-up Surface:</td>
                    <td class="fw-medium text-end py-1">{{ (selectedStation.features?.built_3km * 100)?.toFixed(1) }}%</td>
                  </tr>
                  <tr>
                    <td class="text-secondary py-1">Tree Canopy Coverage:</td>
                    <td class="fw-medium text-end py-1">{{ (selectedStation.features?.trees_3km * 100)?.toFixed(1) }}%</td>
                  </tr>
                  <tr>
                    <td class="text-secondary py-1">Elevation / Slope:</td>
                    <td class="fw-medium text-end py-1">{{ selectedStation.features?.elevation_3km?.toFixed(0) }} m / {{ selectedStation.features?.slope_3km?.toFixed(1) }}°</td>
                  </tr>
                  <tr>
                    <td class="text-secondary py-1">Vegetation Index (NDVI):</td>
                    <td class="fw-medium text-end py-1">{{ selectedStation.features?.NDVI_3km?.toFixed(3) }}</td>
                  </tr>
                </tbody>
              </table>
            </div>

            <!-- Recent observations preview -->
            <h6 class="fw-semibold text-dark small text-uppercase mb-2" style="letter-spacing: 0.04em;">Recent Paired Satellite Passes</h6>
            <div class="table-responsive" style="max-height: 120px; overflow-y: auto;">
              <table class="table table-sm table-striped small mb-0" style="font-size: 0.75rem;">
                <thead>
                  <tr>
                    <th>Observation Time (IST)</th>
                    <th>Ground</th>
                    <th>Satellite</th>
                    <th>Δt</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="(obs, idx) in selectedStation.recent_observations" :key="idx">
                    <td>{{ obs.satellite_time_ist }}</td>
                    <td class="fw-semibold">{{ obs.ground_no2 }}</td>
                    <td>{{ obs.tropospheric_NO2_column_number_density }}</td>
                    <td>{{ obs.time_difference_minutes?.toFixed(0) }}m</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          <div v-else class="text-center py-5 my-auto text-secondary">
            <i class="bi bi-info-circle fs-3 text-muted mb-2 d-block"></i>
            <div class="fw-medium">No Station Selected</div>
            <small class="text-muted">Click any circle marker on the map to load full station feature profile.</small>
          </div>
        </div>
      </div>
    </div>

    <!-- Row 2: Filterable Observations Table -->
    <div class="card border-0 shadow-sm rounded-3 p-4 bg-white">
      <div class="d-flex flex-wrap justify-content-between align-items-center gap-3 mb-3">
        <div>
          <h6 class="fw-bold mb-0">Underlying Observation Records</h6>
          <small class="text-secondary">Filtered query on {{ totalObservations.toLocaleString() }} training instances</small>
        </div>

        <!-- Filter controls -->
        <div class="d-flex flex-wrap align-items-center gap-2">
          <!-- Station Dropdown -->
          <select class="form-select form-select-sm" style="width: 220px;" v-model="filters.station" @change="applyFilters">
            <option value="">All Stations (181)</option>
            <option v-for="st in stations" :key="st.station" :value="st.station">
              {{ st.station }}
            </option>
          </select>

          <!-- Year Dropdown -->
          <select class="form-select form-select-sm" style="width: 110px;" v-model="filters.year" @change="applyFilters">
            <option :value="null">All Years</option>
            <option :value="2018">2018</option>
            <option :value="2019">2019</option>
          </select>

          <!-- Reset Filter Button -->
          <button class="btn btn-sm btn-outline-secondary" @click="resetFilters" title="Reset Filters">
            <i class="bi bi-arrow-counterclockwise"></i> Reset
          </button>
        </div>
      </div>

      <!-- Observations Table -->
      <div class="table-responsive mb-3">
        <table class="table-scientific">
          <thead>
            <tr>
              <th>Station</th>
              <th>Date & Time (IST)</th>
              <th>Ground NO₂ (µg/m³)</th>
              <th>TROPOMI (×10⁻⁵)</th>
              <th>Cloud Frac</th>
              <th>Pop Dens (3km)</th>
              <th>Road Dens (3km)</th>
              <th>Built (3km)</th>
              <th>NDVI (3km)</th>
            </tr>
          </thead>
          <tbody>
            <tr v-if="loadingObservations">
              <td colspan="9" class="text-center py-4 text-muted">
                <div class="spinner-border spinner-border-sm text-success me-2" role="status"></div>
                Loading observation records...
              </td>
            </tr>
            <tr v-else-if="observations.length === 0">
              <td colspan="9" class="text-center py-4 text-muted">No observations matching the selected filters.</td>
            </tr>
            <tr v-else v-for="(row, idx) in observations" :key="idx">
              <td class="fw-medium text-dark">{{ row.station }}</td>
              <td>{{ row.satellite_time_ist }}</td>
              <td class="fw-bold" :class="getNo2Class(row.ground_no2)">{{ row.ground_no2?.toFixed(2) }}</td>
              <td>{{ row.tropospheric_NO2_column_number_density }}</td>
              <td>{{ row.cloud_fraction?.toFixed(2) }}</td>
              <td>{{ row.population_density_3km?.toFixed(0) }}</td>
              <td>{{ row.road_density_3km?.toFixed(1) }}</td>
              <td>{{ (row.built_3km * 100)?.toFixed(1) }}%</td>
              <td>{{ row.NDVI_3km?.toFixed(2) }}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <!-- Pagination -->
      <div class="d-flex justify-content-between align-items-center">
        <small class="text-muted">
          Showing page <b>{{ pagination.page }}</b> of <b>{{ pagination.totalPages }}</b> ({{ totalObservations.toLocaleString() }} total entries)
        </small>
        <div class="btn-group btn-group-sm">
          <button class="btn btn-outline-custom" :disabled="pagination.page <= 1" @click="changePage(pagination.page - 1)">
            <i class="bi bi-chevron-left"></i> Previous
          </button>
          <button class="btn btn-outline-custom" :disabled="pagination.page >= pagination.totalPages" @click="changePage(pagination.page + 1)">
            Next <i class="bi bi-chevron-right"></i>
          </button>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, onMounted } from 'vue'
import { apiService } from '@/services/api'
import L from 'leaflet'

const stations = ref([])
const selectedStation = ref(null)
const loadingStation = ref(false)
const observations = ref([])
const loadingObservations = ref(false)
const totalObservations = ref(0)

const filters = ref({
  station: '',
  year: null,
  min_no2: null,
  max_no2: null
})

const pagination = ref({
  page: 1,
  pageSize: 20,
  totalPages: 1
})

let map = null
let markerGroup = null

function getNo2Color(val) {
  if (val < 20) return '#16A34A'
  if (val < 40) return '#EAB308'
  if (val < 60) return '#F97316'
  return '#DC2626'
}

function getNo2Class(val) {
  if (val < 20) return 'text-success'
  if (val < 40) return 'text-warning'
  if (val < 60) return 'text-danger'
  return 'text-danger fw-bold'
}

async function loadStations() {
  try {
    const res = await apiService.getStations()
    stations.value = res.data || []
    renderMapMarkers()

    // Default select first Bengaluru station
    const blr = stations.value.find(s => s.station.toLowerCase().includes('bangalore') || s.station.toLowerCase().includes('bengaluru'))
    if (blr) {
      selectStation(blr.station)
    } else if (stations.value.length > 0) {
      selectStation(stations.value[0].station)
    }
  } catch (err) {
    console.error('Failed to load stations:', err)
  }
}

function initMap() {
  map = L.map('explorerMap', { attributionControl: false }).setView([20.5937, 78.9629], 5)
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 18
  }).addTo(map)

  markerGroup = L.layerGroup().addTo(map)
}

function renderMapMarkers() {
  if (!map || !markerGroup) return
  markerGroup.clearLayers()

  stations.value.forEach(st => {
    const color = getNo2Color(st.mean_ground_no2)
    const marker = L.circleMarker([st.lat, st.lon], {
      radius: 6,
      fillColor: color,
      color: '#FFFFFF',
      weight: 1.5,
      opacity: 1,
      fillOpacity: 0.85
    })

    marker.bindTooltip(`<b>${st.station}</b><br/>Ground: ${st.mean_ground_no2} µg/m³`)
    marker.on('click', () => {
      selectStation(st.station)
    })

    markerGroup.addLayer(marker)
  })
}

async function selectStation(stationName) {
  loadingStation.value = true
  try {
    const res = await apiService.getStationDetail(stationName)
    selectedStation.value = res.data
  } catch (err) {
    console.error('Failed to fetch station details:', err)
  } finally {
    loadingStation.value = false
  }
}

function zoomToStation(st) {
  if (!map || !st) return
  map.setView([st.lat, st.lon], 11, { animate: true })
}

async function loadObservations() {
  loadingObservations.value = true
  try {
    const params = {
      page: pagination.value.page,
      page_size: pagination.value.pageSize,
      station: filters.value.station || undefined,
      year: filters.value.year || undefined
    }
    const res = await apiService.getObservations(params)
    observations.value = res.data.data || []
    totalObservations.value = res.data.total || 0
    pagination.value.totalPages = res.data.total_pages || 1
  } catch (err) {
    console.error('Failed to load observations:', err)
  } finally {
    loadingObservations.value = false
  }
}

function applyFilters() {
  pagination.value.page = 1
  loadObservations()
}

function resetFilters() {
  filters.value.station = ''
  filters.value.year = null
  pagination.value.page = 1
  loadObservations()
}

function changePage(newPage) {
  pagination.value.page = newPage
  loadObservations()
}

onMounted(() => {
  initMap()
  loadStations()
  loadObservations()
})
</script>

<style scoped>
.legend-color {
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 50%;
}
</style>
