import {createApp} from 'vue'
import Attribution from './Attribution.vue'

const record=JSON.parse(document.getElementById('metrics').textContent)
createApp(Attribution,{record}).mount('#app')
