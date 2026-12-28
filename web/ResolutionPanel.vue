<script setup>
import {computed} from 'vue'
import {ScanLine,Rows3} from 'lucide-vue-next'
import {signalText} from './feedbackAdvice.mjs'
import {explainRow,issueNames,labels,reasons,extraGroups,suspiciousColumn} from './decisions.mjs'

const p=defineProps({snap:Object,history:Object})
const emit=defineEmits(['focus','record'])
const original=computed(()=>p.history?.baseline||p.snap?.baseline_fields||[])
const updated=computed(()=>p.history?.original||p.snap?.fields||[])
const baselineCount=computed(()=>original.value.filter(f=>explainRow(f).review).length)
const extras=computed(()=>extraGroups(p.snap?.additional_rows))
const uncertainColumn=computed(()=>suspiciousColumn(p.snap))
const latest=computed(()=>p.history?.latest)
const edited=computed(()=>p.history?.edits)
const stamp=value=>value?.slice(0,19).replace('T',' ')||''
const probe=computed(()=>p.history?.diagnostic?.scope==='training_image_only'?p.history.diagnostic:null)
const columnCount=computed(()=>2+Number(!!original.value.length)+Number(!!p.history?.approved)+Number(!!latest.value)+Number(!!probe.value))
function rowText(f){
  if(!f)return '—'
  const v=explainRow(f)
  return v.amount+' · '+v.reference
}
const same=(f,g)=>f&&g&&rowText(f)===rowText(g)&&f.raw_text?.basis===g.raw_text?.basis&&explainRow(f).review===explainRow(g).review
</script>
<template>
<div class="v2panel">
  <p class="callout" role="status" v-if="snap?.layout?.layout?.startsWith('ambiguous')">{{issueNames[snap.layout.layout]}}。当前结果不作自动采纳。</p>
  <section v-else-if="uncertainColumn.length" class="callout raw-review">
    <b>请核对列类型</b>
    <p>没有识别到有效的 NRV%。被框为参考值的文字中出现了含量单位。点选原文查看位置，这些读数尚未分配到营养素。</p>
    <div><button v-for="r in uncertainColumn" :key="r.region_id" :data-raw="r.region_id" @click="emit('focus',r.region_id)">{{r.text}}</button></div>
  </section>
  <p class="callout" role="status" v-else-if="snap?.layout?.no_reference_detected">没有识别到有效的 NRV%。请对照包装确认是否印有该列，未印时请留空。</p>
  <div v-if="history" class="timeline">
    <b>核准进度</b>
    <span>{{history.approved?'已核准':'暂无有效核准'}}</span><span>{{history.registered?'已登记':'未登记'}}</span>
    <span>{{history.trained?'已训练':'未训练'}}</span><span>{{history.published?'已发布':'未发布'}}</span>
  </div>
  <details v-if="original.length||history" :open="!!history" :key="history?.first_request||snap?.request_id">
    <summary><ScanLine/>{{history?'预测与复核记录':'同图解析对照'}} <span v-if="original.length">待核对 {{baselineCount}} → {{updated.filter(r=>explainRow(r).review).length}} 项</span></summary>
    <p v-if="snap" class="note">检测和文字输入相同。{{snap.layout?.support?'估计行倾角 '+snap.layout.angle_deg.toFixed(1)+'° · '+snap.layout.support+' 行支持。':'未启用倾斜补偿。'}}只比较解析结果，不代表人工确认。</p>
    <p v-if="latest" class="note">最近识别 · {{latest.profile_label||latest.model.slice(0,10)}} · {{latest.parser_version||'v1'}}　<button class="link" @click="emit('record',latest.request_id)">打开快照 ↗</button></p>
    <div class="comparison" :style="{'--cols':columnCount-1}">
      <div class="cmp head"><span>营养素</span><span v-if="original.length">原版解析</span><span>{{history?'首报预测':'识别时结果'}}</span><span v-if="history?.approved">人工核准</span><span v-if="probe">候选自检</span><span v-if="latest">最近识别</span></div>
      <div v-for="(f,i) in updated" :key="f.nutrient" class="cmp" :class="{changed:original.length&&!same(original[i],f)}">
        <strong>{{labels[f.nutrient]}}</strong>
        <span v-if="original.length" :title="original[i]?.issues?.map(k=>issueNames[k]||k).join(' · ')">{{rowText(original[i])}}</span>
        <span :class="{pending:explainRow(f).review}">{{rowText(f)}}</span>
        <span v-if="history?.approved">{{rowText(history.approved.find(a=>a.nutrient===f.nutrient))}}</span>
        <span v-if="probe">{{rowText(probe.fields.find(a=>a.nutrient===f.nutrient))}}</span>
        <span v-if="latest">{{rowText(latest.fields.find(a=>a.nutrient===f.nutrient))}}</span>
      </div>
    </div>
    <div v-if="edited" class="editbox">
      <b>核准前后 · 可编辑建议 {{edited.before}} 框 → 核准 {{edited.after}} 框</b>
      <p>新增 {{edited.added}}，未保留 {{edited.removed}}。成功匹配的 {{edited.matched}} 个框中，{{edited.box_changes}} 个调整过位置，{{edited.text_changes}} 个修改过文字。</p>
      <p v-if="edited.removed_names.length">未保留的名称框　{{edited.removed_names.join('、')}}</p>
      <p v-if="edited.new_names.length">新增的名称框　{{edited.new_names.join('、')}}</p>
      <small>同类框按重叠度 ≥ 50% 配对，坐标变化超过 1 像素计作调整。核准于 {{stamp(history.approved_at)}}</small>
    </div>
    <div v-if="history?.training_signal" class="editbox">
      <b>训练建议 · {{signalText(history.training_signal)}}</b>
      <p>{{history.training_signal.score?'核心含量错项有可核对的检测或文字差异。可在增量训练中查看推荐。':'目前没有足够证据将核心含量错误归到检测或文字识别，建议先检查解析和附加行。'}}</p>
      <small>使用首报框、文字和人工核准结果，按完整解析规则复查。实际收益需在其他商品上验证。</small>
    </div>
    <div v-if="probe" class="callout check-fit">
      <b>未发布的候选模型 · 训练图自检</b>
      <p>核准时未保留的框中，候选模型在相同位置再次检出 {{probe.after.raw_repeat}} 个，进入建议 {{probe.after.suggested_repeat}} 个。核准稿共 {{probe.after.reference}} 框，候选建议少配 {{probe.after.missed}} 框，多出 {{probe.after.extra}} 框。</p>
      <p>这张图参与过训练，只能复查原问题。该结果不计入验证或准入。</p>
    </div>
    <p v-if="history" class="note">核准结果单独保存。模型须训练、通过验证并切换版本后才会变化。</p>
  </details>
  <details v-if="extras.valid.length||extras.unpaired.length" class="extra" :key="snap?.request_id+'-extra'">
    <summary><Rows3/>附加营养项 <span>{{extras.valid.length}} 行已配对<span v-if="extras.unpaired.length"> · {{extras.unpaired.length}} 个名称待核对</span></span></summary>
    <p class="note">只在含量已配对时列为附加行，单独核对，不计入核心五项。</p>
    <div class="extra-row" v-for="r in extras.valid" :key="r.evidence.name">
      <button @click="emit('focus',r.evidence.name)">{{r.label}}</button>
      <button :disabled="!r.evidence.amount" @click="emit('focus',r.evidence.amount)">{{r.status==='ok'?r.raw_text.amount:'待核对'}}</button>
      <button :disabled="!r.evidence.reference" @click="emit('focus',r.evidence.reference)">{{r.reference_status==='ok'?r.raw_text.reference:r.reference_status==='review'?'待核对':'未匹配'}}</button>
    </div>
    <div v-if="extras.unpaired.length" class="raw-review aside">
      <p>以下名称缺少可靠的含量配对，可能是表头、重叠框或漏配的附加行。</p>
      <div><button v-for="r in extras.unpaired" :key="r.evidence.name" @click="emit('focus',r.evidence.name)">{{r.label}}</button></div>
    </div>
  </details>
  <div v-if="history" class="timeline">
    <b>上报记录</b>
    <button v-for="(e,i) in history.events" :key="i" @click="emit('record',e.request_id)">
      #{{i+1}}　{{e.error_types.map(k=>reasons[k]).join('、')}} · {{stamp(e.at)}} <span v-if="e.model">模型 {{e.model.slice(0,8)}}</span> · {{e.request_id.slice(0,8)}} ↗
    </button>
  </div>
</div>
</template>
<style scoped>
.v2panel{min-width:0;font-size:13px}
.check-fit{margin:10px;line-height:1.6}
.editbox{padding:10px 13px;border-radius:9px;background:#eff6f3;color:#174d3e;margin:8px 10px;line-height:1.65}
.editbox p{margin:3px 0;overflow-wrap:anywhere}.editbox small{color:var(--muted);font-size:12px}
details{border:1px solid var(--border);border-radius:10px;background:white}
details+details,.callout+details{margin-top:7px}
summary{display:flex;gap:7px;align-items:center;cursor:pointer;padding:10px 12px;font-weight:650}
summary::-webkit-details-marker{display:none}
summary span,.note{font-weight:400;color:var(--muted);font-size:12px}
summary span{margin-left:auto}summary:after{content:'＋';font-size:15px}details[open] summary:after{content:'−'}
summary svg{width:16px;height:16px;color:var(--green)}
.note{padding:4px 12px 9px}
.cmp,.extra-row{display:grid;grid-template-columns:1.05fr 1.5fr 1.5fr;gap:8px;padding:7px 11px;border-top:1px solid var(--border);font-size:12px;overflow-wrap:anywhere}
.comparison{overflow-x:auto}.cmp{grid-template-columns:minmax(52px,1fr) repeat(var(--cols),minmax(84px,1.5fr))}
.link{color:var(--green);text-decoration:underline}
.raw-review{line-height:1.55}.raw-review>div{display:flex;gap:5px;flex-wrap:wrap;margin-top:8px}
.raw-review button{font-size:12px;font-weight:600;color:#75490c;border:1px solid #e5bb78;padding:4px 8px;border-radius:6px;background:#fff;white-space:normal;overflow-wrap:anywhere}
.raw-review button:hover{background:#fff9df}.aside{background:#fff6e8;color:#804b13;font-size:12px;padding:10px 12px;border-radius:0 0 10px 10px;border-top:1px solid #f4e3cf}
.head{color:#647770}.extra-row button{justify-content:flex-start;white-space:normal;overflow-wrap:anywhere}
.changed{background:#edf8f2}.pending{color:#a45708}
.callout{padding:10px 12px;border-radius:8px;color:#8f4f0a;background:#fff4e4}
.timeline{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:12px 0}
.timeline span,.timeline button{padding:4px 8px;background:#e4f2eb;color:#195747;border-radius:6px;font-size:12px;white-space:normal}
@media(max-width:540px){.cmp,.extra-row{font-size:11px;padding:7px 8px;gap:5px}summary{padding:9px;flex-wrap:wrap}.quad{grid-template-columns:.9fr repeat(3,1.15fr)}}
</style>
