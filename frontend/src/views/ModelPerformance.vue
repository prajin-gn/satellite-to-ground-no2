<template>
  <div class="content-container">
    <!-- Header -->
    <div class="mb-4 d-flex justify-content-between align-items-center">
      <div>
        <h2 class="h4 fw-bold text-dark mb-1">Model Performance & Validation</h2>
        <p class="text-secondary mb-0 small">
          Quantitative evaluation of {{ modelName }} against baseline and candidate models across cross-validation and holdout test splits.
        </p>
      </div>
      <span class="badge badge-accent align-self-center">
        {{ modelName }}
      </span>
    </div>

    <!-- Loading State -->
    <div v-if="loading" class="text-center py-5">
      <div class="spinner-border text-success" role="status"></div>
      <p class="text-muted small mt-2">Loading model evaluation metrics and validation predictions...</p>
    </div>

    <div v-else>
      <!-- Row 1: Holdout Metric Cards -->
      <div class="row g-3 mb-4">
        <div class="col-md-3">
          <div class="metric-card">
            <div class="metric-label">Holdout MAE</div>
            <div class="metric-value text-success">
              {{ metrics.primary_model?.holdout_metrics?.mae?.toFixed(2) }}
              <span class="fs-6 text-secondary fw-normal">µg/m³</span>
            </div>
            <div class="metric-subtext">Average magnitude of absolute error</div>
          </div>
        </div>

        <div class="col-md-3">
          <div class="metric-card">
            <div class="metric-label">Holdout RMSE</div>
            <div class="metric-value">
              {{ metrics.primary_model?.holdout_metrics?.rmse?.toFixed(2) }}
              <span class="fs-6 text-secondary fw-normal">µg/m³</span>
            </div>
            <div class="metric-subtext">Root Mean Squared Error</div>
          </div>
        </div>

        <div class="col-md-3">
          <div class="metric-card">
            <div class="metric-label">Holdout R² Score</div>
            <div class="metric-value text-primary">
              {{ metrics.primary_model?.holdout_metrics?.r2?.toFixed(3) }}
            </div>
            <div class="metric-subtext">{{ ((metrics.primary_model?.holdout_metrics?.r2 || 0) * 100).toFixed(1) }}% variance explained on unseen data</div>
          </div>
        </div>

        <div class="col-md-3">
          <div class="metric-card">
            <div class="metric-label">Cross-Validation MAE</div>
            <div class="metric-value text-dark">
              {{ metrics.primary_model?.cross_validation?.mean_mae?.toFixed(2) }}
              <span class="fs-6 text-secondary fw-normal">µg/m³</span>
            </div>
            <div class="metric-subtext">{{ cvLabel }}</div>
          </div>
        </div>
      </div>

      <!-- Row 2: Regression Charts (Actual vs Predicted & Residual Distribution) -->
      <div class="row g-4 mb-4">
        <!-- Actual vs Predicted Scatter -->
        <div class="col-lg-6">
          <div class="card border-0 shadow-sm rounded-3 p-4 bg-white h-100">
            <div class="d-flex justify-content-between align-items-center mb-3">
              <div>
                <h6 class="fw-bold mb-0">Actual vs. Predicted Concentrations</h6>
                <small class="text-secondary">Validation points with 1:1 perfect prediction reference line (red)</small>
              </div>
              <span class="badge badge-scientific">Scatter Plot</span>
            </div>
            <div style="height: 300px;">
              <canvas id="scatterActualVsPred"></canvas>
            </div>
          </div>
        </div>

        <!-- Residuals vs Predicted -->
        <div class="col-lg-6">
          <div class="card border-0 shadow-sm rounded-3 p-4 bg-white h-100">
            <div class="d-flex justify-content-between align-items-center mb-3">
              <div>
                <h6 class="fw-bold mb-0">Residuals vs. Predicted Values</h6>
                <small class="text-secondary">Assessment of heteroscedasticity and residual zero-line</small>
              </div>
              <span class="badge badge-scientific">Residual Plot</span>
            </div>
            <div style="height: 300px;">
              <canvas id="scatterResidualsVsPred"></canvas>
            </div>
          </div>
        </div>
      </div>

      <!-- Row 3: Residual Distribution & Model Comparison -->
      <div class="row g-4 mb-4">
        <!-- Residual Histogram -->
        <div class="col-lg-6">
          <div class="card border-0 shadow-sm rounded-3 p-4 bg-white h-100">
            <div class="d-flex justify-content-between align-items-center mb-3">
              <div>
                <h6 class="fw-bold mb-0">Residual Distribution</h6>
                <small class="text-secondary">Histogram of prediction errors centered around 0 µg/m³</small>
              </div>
              <span class="badge badge-scientific">Error Distribution</span>
            </div>
            <div style="height: 260px;">
              <canvas id="residualHistChart"></canvas>
            </div>
          </div>
        </div>

        <!-- Model Comparison Bar Chart -->
        <div class="col-lg-6">
          <div class="card border-0 shadow-sm rounded-3 p-4 bg-white h-100">
            <div class="d-flex justify-content-between align-items-center mb-3">
              <div>
                <h6 class="fw-bold mb-0">Model Comparison (MAE & RMSE)</h6>
                <small class="text-secondary">Benchmark: Baseline &amp; Candidate Models vs. {{ modelShortName }}</small>
              </div>
              <span class="badge badge-scientific">Benchmark</span>
            </div>
            <div style="height: 260px;">
              <canvas id="comparisonChart"></canvas>
            </div>
          </div>
        </div>
      </div>

      <!-- Row 4: GroupShuffleSplit Cross-Validation Table & Feature Importance -->
      <div class="row g-4">
        <!-- 5-Fold GroupSplit CV Table -->
        <div class="col-lg-6">
          <div class="card border-0 shadow-sm rounded-3 p-4 bg-white h-100">
            <h6 class="fw-bold mb-2">5-Fold Cross-Validation ({{ cvLabel }})</h6>
            <p class="text-secondary small mb-3">
              {{ metrics.validation_methodology || '5-fold cross-validation across the dataset to evaluate generalization performance.' }}
            </p>

            <div class="table-responsive">
              <table class="table-scientific">
                <thead>
                  <tr>
                    <th>Fold</th>
                    <th>MAE (µg/m³)</th>
                    <th>RMSE (µg/m³)</th>
                    <th>R² Score</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="fold in metrics.primary_model?.cross_validation?.folds" :key="fold.fold">
                    <td class="fw-bold">Fold {{ fold.fold }}</td>
                    <td>{{ fold.mae?.toFixed(2) }}</td>
                    <td>{{ fold.rmse?.toFixed(2) }}</td>
                    <td :class="fold.r2 > 0 ? 'text-success fw-semibold' : 'text-danger'">{{ fold.r2?.toFixed(3) }}</td>
                  </tr>
                  <tr class="table-light fw-bold border-top">
                    <td>Mean ± Std</td>
                    <td>{{ metrics.primary_model?.cross_validation?.mean_mae?.toFixed(2) }}</td>
                    <td>{{ metrics.primary_model?.cross_validation?.mean_rmse?.toFixed(2) }}</td>
                    <td>{{ metrics.primary_model?.cross_validation?.mean_r2?.toFixed(3) }}</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>

        <!-- Top Feature Importance Ranking -->
        <div class="col-lg-6">
          <div class="card border-0 shadow-sm rounded-3 p-4 bg-white h-100">
            <div class="d-flex justify-content-between align-items-center mb-2">
              <h6 class="fw-bold mb-0">Top Feature Importance (Gain / Weight)</h6>
              <span class="badge badge-scientific">{{ modelShortName }} Importance</span>
            </div>
            <p class="text-secondary small mb-3">
              Relative contribution of environmental and satellite features to the gradient-boosted decision trees.
            </p>

            <div class="table-responsive" style="max-height: 250px; overflow-y: auto;">
              <table class="table table-sm table-borderless small mb-0">
                <thead>
                  <tr class="border-bottom">
                    <th>Feature Name</th>
                    <th style="width: 45%;">Relative Importance</th>
                    <th class="text-end">Value</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="(feat, idx) in metrics.feature_importances?.slice(0, 10)" :key="idx">
                    <td class="fw-medium text-dark py-1">{{ feat.feature }}</td>
                    <td class="py-1">
                      <div class="progress" style="height: 6px;">
                        <div class="progress-bar bg-success" role="progressbar" :style="{ width: (feat.importance * 100 * 10) + '%' }"></div>
                      </div>
                    </td>
                    <td class="text-end text-secondary py-1">{{ (feat.importance * 100)?.toFixed(2) }}%</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, onMounted, nextTick } from 'vue'
import { apiService } from '@/services/api'
import Chart from 'chart.js/auto'

const loading = ref(true)
const metrics = ref({})
const modelName = computed(() => metrics.value.primary_model?.name || 'Active Model')
const modelShortName = computed(() => {
  const name = modelName.value
  if (name.toLowerCase().includes('lightgbm') || name.toLowerCase().includes('lgbm')) return 'LightGBM'
  if (name.toLowerCase().includes('xgboost') || name.toLowerCase().includes('xgb')) return 'XGBoost'
  if (name.toLowerCase().includes('stacking')) return 'Stacking Ensemble'
  if (name.toLowerCase().includes('voting')) return 'Voting Ensemble'
  return name.split('(')[0].trim()
})
const cvLabel = computed(() => {
  const meth = metrics.value.validation_methodology || ''
  if (meth.toLowerCase().includes('kfold')) return '5-Fold Random KFold CV'
  if (meth.toLowerCase().includes('groupshufflesplit')) return '5-Fold GroupShuffleSplit by station'
  return `${metrics.value.primary_model?.cross_validation?.n_splits || 5}-Fold Cross-Validation`
})
const chartData = ref({})

let scatterActualChart = null
let scatterResidChart = null
let residHistChart = null
let compChart = null

async function loadPerformanceData() {
  try {
    const [metRes, predRes] = await Promise.all([
      apiService.getMetrics(),
      apiService.getValidationPredictions(350)
    ])
    metrics.value = metRes.data
    chartData.value = predRes.data
    loading.value = false

    await nextTick()
    renderCharts()
  } catch (err) {
    console.error('Failed to load metrics:', err)
    loading.value = false
  }
}

function renderCharts() {
  const cd = chartData.value
  if (!cd) return

  // 1. Scatter: Actual vs Predicted
  const sc1Canvas = document.getElementById('scatterActualVsPred')
  if (sc1Canvas && cd.scatter_actual_vs_predicted) {
    const diagMin = cd.diagonal_line?.min || 0
    const diagMax = cd.diagonal_line?.max || 100

    scatterActualChart = new Chart(sc1Canvas, {
      type: 'scatter',
      data: {
        datasets: [
          {
            label: 'Validation Samples',
            data: cd.scatter_actual_vs_predicted,
            backgroundColor: 'rgba(22, 133, 107, 0.45)',
            borderColor: '#16856B',
            pointRadius: 3
          },
          {
            label: '1:1 Perfect Line',
            data: [{ x: diagMin, y: diagMin }, { x: diagMax, y: diagMax }],
            type: 'line',
            borderColor: '#DC2626',
            borderDash: [5, 5],
            pointRadius: 0,
            fill: false
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } } },
        scales: {
          x: { title: { display: true, text: 'Actual Ground NO₂ (µg/m³)', font: { size: 11 } } },
          y: { title: { display: true, text: 'Predicted Ground NO₂ (µg/m³)', font: { size: 11 } } }
        }
      }
    })
  }

  // 2. Scatter: Residuals vs Predicted
  const sc2Canvas = document.getElementById('scatterResidualsVsPred')
  if (sc2Canvas && cd.scatter_residuals_vs_predicted) {
    scatterResidChart = new Chart(sc2Canvas, {
      type: 'scatter',
      data: {
        datasets: [
          {
            label: 'Residuals (Actual - Pred)',
            data: cd.scatter_residuals_vs_predicted,
            backgroundColor: 'rgba(15, 118, 110, 0.45)',
            borderColor: '#0F766E',
            pointRadius: 3
          },
          {
            label: 'Zero Error Line',
            data: [{ x: 0, y: 0 }, { x: 80, y: 0 }],
            type: 'line',
            borderColor: '#DC2626',
            borderDash: [5, 5],
            pointRadius: 0,
            fill: false
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } } },
        scales: {
          x: { title: { display: true, text: 'Predicted NO₂ (µg/m³)', font: { size: 11 } } },
          y: { title: { display: true, text: 'Residual (µg/m³)', font: { size: 11 } } }
        }
      }
    })
  }

  // 3. Residual Distribution Histogram
  const rhCanvas = document.getElementById('residualHistChart')
  if (rhCanvas && cd.residual_distribution) {
    residHistChart = new Chart(rhCanvas, {
      type: 'bar',
      data: {
        labels: cd.residual_distribution.map(d => d.range),
        datasets: [{
          label: 'Residual Frequency',
          data: cd.residual_distribution.map(d => d.count),
          backgroundColor: '#16856B',
          borderRadius: 3
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { font: { size: 9 }, maxRotation: 45 }, grid: { display: false } },
          y: { grid: { color: '#F1F5F9' }, ticks: { font: { size: 10 } } }
        }
      }
    })
  }

  // 4. Model Comparison Bar Chart
  const compCanvas = document.getElementById('comparisonChart')
  if (compCanvas && metrics.value.model_comparison) {
    const models = metrics.value.model_comparison
    compChart = new Chart(compCanvas, {
      type: 'bar',
      data: {
        labels: models.map(m => m.model),
        datasets: [
          {
            label: 'MAE (µg/m³)',
            data: models.map(m => m.mae),
            backgroundColor: '#16856B',
            borderRadius: 4
          },
          {
            label: 'RMSE (µg/m³)',
            data: models.map(m => m.rmse),
            backgroundColor: '#94A3B8',
            borderRadius: 4
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } } },
        scales: {
          x: { ticks: { font: { size: 10 } }, grid: { display: false } },
          y: { grid: { color: '#F1F5F9' }, ticks: { font: { size: 10 } }, title: { display: true, text: 'Error (µg/m³)' } }
        }
      }
    })
  }
}

onMounted(() => {
  loadPerformanceData()
})
</script>
