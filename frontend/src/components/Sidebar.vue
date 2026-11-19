<template>
  <aside class="sidebar">
    <!-- Brand / Logo Area -->
    <div class="p-3 border-bottom d-flex align-items-center">
      <div class="logo-box me-2 d-flex align-items-center justify-content-center">
        <i class="bi bi-globe-americas text-white fs-5"></i>
      </div>
      <div>
        <div class="fw-bold fs-6 text-dark lh-1">NO₂ Downscaler</div>
        <div class="text-secondary" style="font-size: 0.72rem; letter-spacing: 0.02em;">Spatial AI Platform</div>
      </div>
    </div>

    <!-- Navigation Menu -->
    <nav class="nav flex-column py-3 flex-grow-1">
      <div class="px-3 pb-2 text-uppercase text-muted" style="font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em;">
        Main Navigation
      </div>

      <router-link to="/" class="nav-link-custom" active-class="active" exact>
        <i class="bi bi-speedometer2"></i>
        <span>Overview</span>
      </router-link>

      <router-link to="/explorer" class="nav-link-custom" active-class="active">
        <i class="bi bi-database-check"></i>
        <span>Data Explorer</span>
      </router-link>

      <router-link to="/performance" class="nav-link-custom" active-class="active">
        <i class="bi bi-graph-up-arrow"></i>
        <span>Model Performance</span>
      </router-link>

      <router-link to="/prediction" class="nav-link-custom" active-class="active">
        <i class="bi bi-pin-map-fill"></i>
        <span>NO₂ Prediction</span>
      </router-link>

      <router-link to="/spatial" class="nav-link-custom" active-class="active">
        <i class="bi bi-map"></i>
        <span>Spatial Map</span>
      </router-link>
    </nav>

    <!-- Footer / Project Info -->
    <div class="p-3 border-top mt-auto bg-light">
      <div class="d-flex align-items-center justify-content-between mb-1">
        <!-- <span class="badge badge-scientific">Academic ML</span>
        <span class="text-muted" style="font-size: 0.75rem;">v1.0</span> -->
      </div>
      <div class="text-secondary" style="font-size: 0.75rem; line-height: 1.3;">
        TROPOMI NO2 downscaling dashboard
      </div>
    </div>
  </aside>
</template>

<style scoped>
.logo-box {
  width: 34px;
  height: 34px;
  background-color: var(--accent-primary);
  border-radius: 6px;
}
</style>
