<script setup>
import {computed} from 'vue'
import {ZoomIn,LocateFixed} from 'lucide-vue-next'
import {kinds,labels,issueNames,confidenceIssues,confidencePct as pct,suspiciousColumn} from './decisions.mjs'

const p=defineProps({field:Object,region:Object,result:Object,url:String})
const emit=defineEmits(['choose'])
const active=computed(()=>p.region?.region_id)
const box=computed(()=>{const [x,y,r,b]=p.region.box;return [x,y,r-x,b-y].join(' ')})
const byId=computed(()=>new Map(p.result.regions.map(r=>[r.region_id,r])))
const linked=computed(()=>Object.values(p.field?.evidence||{}).includes(active.value))
const desc=computed(()=>{
  if(p.region&&suspiciousColumn(p.result).some(r=>r.region_id===active.value))return '列类型不确定 · 仅供核对'
  const extra=p.result?.additional_rows?.find(x=>Object.values(x.evidence||{}).includes(active.value))
  if(!p.field&&extra)return extra.status==='ok'?'附加行 · '+extra.label:'未配对名称 · 待核对'
  if(!p.field)return p.region?.kind==='basis'?'表头基准 · 多行共用':'独立框 · 未关联营养素'
  if(!p.region)return labels[p.field.nutrient]+' · 无匹配框'
  return labels[p.field.nutrient]+(linked.value?' · 已关联':' · 候选框')
})
const roles={shared:'多行争用',candidate:'未采用',other_name:'相邻行',linked:'已关联',same_name:'同名',
  invalid_format:'格式不符',duplicate:'重复框',not_nutrient:'非营养素',low_confidence:'可信度低',
  wrong_unit:'单位不符',cross_row:'跨行框',reserved:'附加行',header:'表头',outside:'未采纳'}
const warnings=computed(()=>confidenceIssues(p.field,p.result.parser_version))
const issues=computed(()=>p.field?.issues?.filter(k=>!warnings.value.length||!['low_confidence','reference_confidence'].includes(k))||[])
const candidates=computed(()=>p.field?.candidates||[])
const ownerNames=computed(()=>candidates.value.find(c=>c.id===active.value)?.owners?.map(id=>byId.value.get(id)?.text||id)||[])
</script>

<template>
  <section class="detail evidence-panel" aria-live="polite">
    <div class="rowtitle"><b><ZoomIn/>原文证据</b><span class="tie" :class="{loose:!linked}">{{desc}}</span></div>
    <template v-if="region">
      <div class="crop">
        <svg :viewBox="box" preserveAspectRatio="xMidYMid meet"><image :href="url" :width="result.width" :height="result.height"/></svg>
        <div><strong>{{region.text||'文字待确认'}}</strong><small>{{kinds[region.kind]}} · {{active}}</small></div>
      </div>
      <div class="confidence"><span>单框 OCR {{pct(region.ocr_confidence)}}</span><span>检测 {{pct(region.detection_confidence)}}</span><span>仅说明当前框</span></div>
      <p class="issuelist" v-if="ownerNames.length>1 && !linked">几何候选行　{{ownerNames.join('、')}}</p>
    </template>
    <p class="noevidence" v-else>该行没有可用原文框，点选左图检查其他区域。</p>
    <p v-if="warnings.length" class="issuelist gate-warning">{{warnings.join(' · ')}}。请核对框的位置和框内原文。</p>
    <p v-if="issues.length" class="issuelist">{{issues.map(t=>issueNames[t]||t).join(' · ')}}</p>
    <div v-if="candidates.some(c=>c.linked)" class="boxchips">
      <button v-for="c in candidates.filter(c=>c.linked)" :key="c.id" :title="c.id+' · '+kinds[c.kind]+' · 已关联'"
        :class="{active:active===c.id,excluded:!c.linked}" :aria-pressed="c.id===active" :data-box="c.id" @click="emit('choose',c.id)">
        <LocateFixed/>{{c.text||kinds[c.kind]}}<small v-if="!c.linked">{{roles[c.relation]||'候选'}}</small>
      </button>
    </div>
    <details v-if="candidates.some(c=>!c.linked)" :key="result.request_id+'-'+field?.nutrient"
      class="excluded-items" :open="!!field?.row_needs_review||candidates.some(c=>!c.linked&&c.id===active)">
      <summary>未采用的候选框 · {{candidates.filter(c=>!c.linked).length}} 个</summary>
      <div class="boxchips">
        <button v-for="c in candidates.filter(c=>!c.linked)" :key="c.id" :title="c.id+' · '+kinds[c.kind]" class="excluded"
          :class="{active:active===c.id}" :aria-pressed="c.id===active" :data-box="c.id" @click="emit('choose',c.id)">
          <LocateFixed/>{{c.text||kinds[c.kind]}}<small>{{roles[c.relation]||'未采用'}}</small>
        </button>
      </div>
    </details>
  </section>
</template>
<style scoped>
.evidence-panel{min-width:0}.rowtitle{gap:8px;flex-wrap:wrap}.tie{font-size:12px;color:#126452;font-weight:550}.loose{color:#965410}
.excluded-items{font-size:12px;margin-top:8px;color:#76521b}.excluded-items summary{cursor:pointer}
.gate-warning{font-size:13px;line-height:1.55}
.crop div{min-width:0}.crop small{display:block;color:var(--muted);font-size:12px}
.confidence{display:flex;gap:5px 15px;flex-wrap:wrap;margin-top:6px;color:var(--muted);font-variant-numeric:tabular-nums;font-size:12px}
.boxchips{display:flex;gap:5px;flex-wrap:wrap;max-height:96px;overflow-y:auto;margin-top:9px;padding:1px}
.boxchips button{display:inline-flex;gap:4px;flex-wrap:wrap;white-space:normal;overflow-wrap:anywhere;max-width:100%;font-size:12px;border:1px solid #d5e1dd;padding:4px 7px;background:#fff;border-radius:6px}
.boxchips button.active{border-color:var(--green);color:var(--green);background:#e2f5ed}
.boxchips svg{width:12px;height:12px}.boxchips .excluded small{color:#98520b;font-size:11px}.boxchips button.excluded{border-style:dashed}
</style>
