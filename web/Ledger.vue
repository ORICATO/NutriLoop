<script setup>
import {ref, onMounted, onBeforeUnmount} from 'vue'
import {mountLedger} from './m6/ledger.js'
import './m6/ledger.css'

const element=ref(null), failure=ref(''), loading=ref(true)
let instance,alive=true
async function request(url,body){
  const response=await fetch(url,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
  const payload=await response.json()
  if(!response.ok)throw new Error(payload.detail||'暂时无法加载已封存结果')
  return payload
}
async function init(){
  failure.value=''
  loading.value=true
  try{
    const data=await request('/api/ledger')
    if(!alive)return
    instance?.destroy()
    instance=mountLedger(element.value,data,{
      status:()=>request('/api/replay/status'),
      replay:model_id=>request('/api/replay',{model_id,seal_hash:data.summary.seal}),
      download:name=>'/api/ledger/files/'+name
    })
  }catch(e){if(alive)failure.value=e.message}
  finally{loading.value=false}
}
onMounted(init)
onBeforeUnmount(()=>{alive=false;instance?.destroy()})
</script>
<template>
  <p class="warning" v-if="failure" role="alert">{{failure}}<button class="secondary" @click="init">重试</button></p>
  <p class="center muted" v-if="loading">正在核对封存编号与历史记录</p>
  <div class="m6" ref="element" data-release="m6-ui-v2"></div>
</template>
