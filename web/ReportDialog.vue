<script setup>
import {ref,computed} from 'vue'
import {Flag,X,ArrowRight} from 'lucide-vue-next'
import {labels,kinds,reasons,suggestTypes} from './decisions.mjs'

const p=defineProps({result:Object,field:Object,region:Object,sending:Boolean,error:String})
const emit=defineEmits(['report'])
const dlg=ref(),correction=ref(''),types=ref([]),nutrients=ref([]),ids=ref([]),confirmed=ref(false)
const boxes=computed(()=>{
  const related=new Set(p.result?.fields.filter(f=>nutrients.value.includes(f.nutrient)).flatMap(f=>[...Object.values(f.evidence||{}),...(f.candidates||[]).map(c=>c.id)]))
  return [...(p.result?.regions||[])].sort((a,b)=>Number(related.has(b.region_id))-Number(related.has(a.region_id))||a.box[1]-b.box[1])
})
function show(){
  types.value=p.result.regions.length?suggestTypes(p.field):['missing_table']
  nutrients.value=p.field?[p.field.nutrient]:[]
  ids.value=p.region?[p.region.region_id]:[]
  correction.value=''
  confirmed.value=false
  dlg.value.showModal()
}
function send(){
  if(!confirmed.value||!types.value.length||p.sending)return
  emit('report',{error_type:types.value[0],error_types:[...types.value],nutrients:[...nutrients.value],
    region_id:ids.value[0]||null,region_ids:[...ids.value],correction:correction.value})
}
defineExpose({show,close:()=>dlg.value.close()})
</script>

<template>
  <dialog ref="dlg" class="reportbox" @cancel="sending&&$event.preventDefault()">
    <div class="rowtitle"><h2><Flag/>反馈识别问题</h2><button class="icon" :disabled="sending" @click="dlg.close()" aria-label="关闭"><X/></button></div>
    <p>同图的问题可一起上报。原图和预测会保留，建议须独立复核。</p>
    <fieldset @change="confirmed=false"><legend>错误类型 · 可多选</legend>
      <label v-for="(title,key) in reasons" :key="key" :class="{on:types.includes(key)}">
        <input type="checkbox" v-model="types" :value="key">{{title}}
      </label>
    </fieldset>
    <fieldset @change="confirmed=false"><legend>涉及的营养素</legend>
      <label v-for="(title,key) in labels" :key="key" :class="{on:nutrients.includes(key)}">
        <input type="checkbox" v-model="nutrients" :value="key">{{title}}
      </label>
    </fieldset>
    <details v-if="boxes.length" open>
      <summary>相关区域 · 已选 {{ids.length}} 个</summary>
      <div class="choices8" @change="confirmed=false">
        <label v-for="r in boxes" :key="r.region_id" :data-region-id="r.region_id" :class="{on:ids.includes(r.region_id)}">
          <input type="checkbox" v-model="ids" :value="r.region_id">
          <small>{{r.region_id}} · {{kinds[r.kind]}}</small> {{r.text||'区域'}}
        </label>
      </div>
    </details>
    <label class="write">更正内容 <small>选填</small><textarea maxlength="250" v-model="correction" placeholder="可注明对应行、正确数值和单位"></textarea></label>
    <label class="consent"><input type="checkbox" v-model="confirmed">我已核对所选的错误类型、营养素和区域</label>
    <p v-if="error" class="amber">{{error}}</p>
    <button class="primary" :disabled="sending||!confirmed||!types.length" @click="send"><ArrowRight/>提交并生成复核任务</button>
  </dialog>
</template>

<style scoped>
.reportbox{width:min(590px,95vw);max-height:92dvh;overflow:auto}
.reportbox fieldset{border:0;min-width:0;padding:0;margin:0 0 13px;display:flex;gap:5px;flex-wrap:wrap}
.reportbox legend,.reportbox summary{font-weight:650;font-size:14px;padding:0 0 8px;cursor:pointer}
.reportbox label:not(.write){display:flex;gap:5px;align-items:center;margin:0;font-size:13px;line-height:1.45;font-weight:500;cursor:pointer;overflow-wrap:anywhere}
.reportbox input[type="checkbox"]{width:14px;height:14px;flex:none;accent-color:var(--green);margin:0}
.reportbox fieldset label,.choices8 label{background:#f5f7f5;border:1px solid #e4ebe8;border-radius:6px;padding:6px 9px}
.reportbox label.on{background:#e9f6ef;border-color:#78ad9c;color:#105949}
.choices8{display:flex;flex-wrap:wrap;max-height:112px;overflow-y:auto;gap:5px}.choices8 small{font-size:11px;color:#556d64}
.reportbox textarea{height:65px}.reportbox .primary{margin-top:13px}.reportbox p{margin-bottom:12px}
@media(max-width:580px){.reportbox{padding:18px 14px}.reportbox fieldset label,.choices8 label{padding:5px 7px}.reportbox label:not(.write){font-size:12px}}
</style>
