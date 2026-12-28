import {createApp} from 'vue'
import Attribution from './Attribution.vue'

const options=JSON.parse(document.getElementById('metrics').textContent)
createApp(Attribution,options).mount('#app')
