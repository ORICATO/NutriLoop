<script setup>
import {computed} from 'vue'
import {ScanLine,Rows3} from 'lucide-vue-next'
import {explainRow,issueNames,labels,reasons} from './decisions.mjs'

const p=defineProps({snap:Object,history:Object})
const emit=defineEmits(['focus','record'])
const original=computed(()=>p.history?.baseline||p.snap?.baseline_fields||[])
const updated=computed(()=>p.history?.original||p.snap?.fields||[])
const baselineCount=computed(()=>original.value.filter(f=>explainRow(f).review).length)
const extras=computed(()=>p.snap?.additional_rows||[])
function rowText(f){
  if(!f)return '—'
  const v=explainRow(f)
  return v.amount+' · '+v.reference
}
const same=(f,g)=>f&&g&&rowText(f)===rowText(g)&&f.raw_text.basis===g.raw_text.basis&&explainRow(f).review===explainRow(g).review
</script>
<template>
<div class="v2panel">
  <p class="callout" role="status" v-if="snap?.layout?.layout?.startsWith('ambiguous')">{{issueNames[snap.layout.layout]}}。当前结果不作自动采纳。</p>
  <p class="callout" role="status" v-else-if="snap?.layout?.no_reference_detected">未检出 NRV% 列。保留可读含量，参考值留空，请对照包装确认是否印有该列。</p>
  <div v-if="history" class="timeline">
    <b>核准进度</b>
    <span>{{history.approved?'已核准':'暂无有效核准'}}</span><span>{{history.registered?'已登记':'未登记'}}</span>
    <span>{{history.trained?'已训练':'未训练'}}</span><span>{{history.published?'已发布':'未发布'}}</span>
  </div>
  <details v-if="original.length||history" :open="!!history" :key="history?.first_request||snap?.request_id">
    <summary><ScanLine/>同图解析对照 <span v-if="original.length">待核对 {{baselineCount}} → {{updated.filter(r=>explainRow(r).review).length}} 项</span></summary>
    <p v-if="snap" class="note">检测和文字输入相同。{{snap.layout?.support?'估计行倾角 '+snap.layout.angle_deg.toFixed(1)+'° · '+snap.layout.support+' 行支持。':'未启用倾斜补偿。'}}只比较解析结果，不代表人工确认。</p>
    <div class="comparison">
      <div :class="{quad:history?.approved}" class="cmp head"><span>营养素</span><span>原版</span><span>识别时结果</span><span v-if="history?.approved">人工核准</span></div>
      <div v-for="(f,i) in updated" :key="f.nutrient" class="cmp" :class="{quad:history?.approved,changed:original.length&&!same(original[i],f)}">
        <strong>{{labels[f.nutrient]}}</strong>
        <span :title="original[i]?.issues?.map(k=>issueNames[k]||k).join(' · ')">{{rowText(original[i])}}</span>
        <span :class="{pending:explainRow(f).review}">{{rowText(f)}}</span>
        <span v-if="history?.approved">{{rowText(history.approved.find(a=>a.nutrient===f.nutrient))}}</span>
      </div>
    </div>
    <p v-if="history" class="note">核准结果单独保存。模型须训练、通过验证并切换版本后才会变化。</p>
  </details>
  <details v-if="extras.length" class="extra">
    <summary><Rows3/>附加营养项 <span>{{extras.length}} 行 · 不计入核心五项</span></summary>
    <div class="extra-row" v-for="r in extras" :key="r.evidence.name">
      <button @click="emit('focus',r.evidence.name)">{{r.label}}</button>
      <button :disabled="!r.evidence.amount" @click="emit('focus',r.evidence.amount)">{{r.status==='ok'?r.raw_text.amount:'待核对'}}</button>
      <button :disabled="!r.evidence.reference" @click="emit('focus',r.evidence.reference)">{{r.reference_status==='ok'?r.raw_text.reference:'—'}}</button>
    </div>
  </details>
  <div v-if="history" class="timeline">
    <b>上报记录</b>
    <button v-for="(e,i) in history.events" :key="i" @click="emit('record',e.request_id)">
      #{{i+1}}　{{e.error_types.map(k=>reasons[k]).join('、')}} · {{e.request_id.slice(0,8)}} ↗
    </button>
  </div>
</div>
</template>
<style scoped>
.v2panel{min-width:0;font-size:13px}
details{border:1px solid var(--border);border-radius:10px;background:white}
details+details,.callout+details{margin-top:7px}
summary{display:flex;gap:7px;align-items:center;cursor:pointer;padding:10px 12px;font-weight:650}
summary::-webkit-details-marker{display:none}
summary span,.note{font-weight:400;color:var(--muted);font-size:12px}
summary span{margin-left:auto}summary:after{content:'＋';font-size:15px}details[open] summary:after{content:'−'}
summary svg{width:16px;height:16px;color:var(--green)}
.note{padding:4px 12px 9px}
.cmp,.extra-row{display:grid;grid-template-columns:1.05fr 1.5fr 1.5fr;gap:8px;padding:7px 11px;border-top:1px solid var(--border);font-size:12px;overflow-wrap:anywhere}
.quad{grid-template-columns:1fr repeat(3,1.5fr)}
.head{color:#647770}.extra-row button{justify-content:flex-start;white-space:normal;overflow-wrap:anywhere}
.changed{background:#edf8f2}.pending{color:#a45708}
.callout{padding:10px 12px;border-radius:8px;color:#8f4f0a;background:#fff4e4}
.timeline{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:12px 0}
.timeline span,.timeline button{padding:4px 8px;background:#e4f2eb;color:#195747;border-radius:6px;font-size:12px;white-space:normal}
@media(max-width:540px){.cmp,.extra-row{font-size:11px;padding:7px 8px;gap:5px}summary{padding:9px;flex-wrap:wrap}.quad{grid-template-columns:.9fr repeat(3,1.15fr)}}
</style>
