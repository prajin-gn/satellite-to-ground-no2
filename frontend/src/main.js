import { createApp } from 'vue'
import App from './App.vue'
import router from './router'

// Bootstrap 5 & Icons
import 'bootstrap/dist/css/bootstrap.min.css'
import 'bootstrap-icons/font/bootstrap-icons.css'

// Custom Minimalist Scientific Stylesheet
import './assets/styles.css'

const app = createApp(App)
app.use(router)
app.mount('#app')
