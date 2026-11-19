import axios from 'axios'

const apiClient = axios.create({
  baseURL: import.meta.env.VITE_API_URL || '/api',
  headers: {
    'Content-Type': 'application/json'
  },
  timeout: 30000
})

export const apiService = {
  // Health
  checkHealth() {
    return apiClient.get('/health')
  },

  // Dashboard
  getDashboardSummary() {
    return apiClient.get('/dashboard/summary')
  },

  // Data Explorer
  getStations() {
    return apiClient.get('/data/stations')
  },
  getStationDetail(stationId) {
    return apiClient.get(`/data/stations/${encodeURIComponent(stationId)}`)
  },
  getObservations(params = {}) {
    return apiClient.get('/data/observations', { params })
  },

  // Model Performance
  getMetrics() {
    return apiClient.get('/metrics')
  },
  getValidationPredictions(sampleSize = 400) {
    return apiClient.get('/metrics/predictions', { params: { sample_size: sampleSize } })
  },

  // Prediction
  predictLocation(latitude, longitude) {
    return apiClient.post('/predict/location', { latitude, longitude })
  },
  getGridInfo() {
    return apiClient.get('/predict/grid-info')
  },

  // Spatial Map
  getBengaluruSpatialMap() {
    return apiClient.get('/spatial/bengaluru')
  }
}

export default apiService
