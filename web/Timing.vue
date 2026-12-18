<script setup>
import {ref, computed, onMounted} from 'vue'
import {Timer, ScanLine, CheckCheck, Download, ChevronDown, ChevronUp} from 'lucide-vue-next'
const report=ref(null),error=ref(''),group=ref('all'),opened=ref('')
const seconds=(x,places=1)=>Number(x).toFixed(places)
const pct=x=>(x*100).toFixed(2)+'%'
const modes=['manual','assisted'],titles=['手工标注','预标注校正']
const filters=[['all','全部'],['with','有建议'],['without','无建议']]
const rows=computed(()=>report.value?.pairs.filter(r=>group.value==='all'||(group.value==='with')===(r.proposals>0))||[])
const maxTime=computed(()=>Math.max(1,...rows.value.flatMap(r=>modes.map(m=>r[m].active_ms))))
const activeMean=m=>rows.value.length?rows.value.reduce((t,r)=>t+r[m].active_ms,0)/rows.value.length/1000:0
const metrics=[
  ['平均有效耗时',t=>seconds(t.mean_active_s,2)+' 秒'],
  ['中位有效耗时',t=>seconds(t.median_active_s,2)+' 秒'],
  ['漏标率',t=>pct(t.miss_rate)+' · '+t.missed+'/'+t.reference],
  ['多出的框',t=>t.extra+' 个'],
  ['行关联正确率',t=>pct(t.row_accuracy)],
  ['全部文字完全匹配',t=>pct(t.full_text_accuracy)],
  ['除名称外完全匹配',t=>pct(t.non_name_accuracy)],
  ['名称框中未填文字',t=>t.blank_names+' 个']
]
function download(){
  const blob=new Blob([JSON.stringify(report.value,null,2)],{type:'application/json'})
  const a=document.createElement('a')
  a.href=URL.createObjectURL(blob);a.download='NutriLoop-人工计时对照.json';a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),8000)
}
onMounted(async()=>{
  try{
    const res=await fetch('/api/timing')
    if(!res.ok)throw Error('计时记录不完整或需要重新核对。')
    report.value=await res.json()
  }catch(e){error.value=e.message}
})
</script>

<template>
<section class="study">
  <div class="pagehead">
    <div><h1>人工标注对照</h1><p>同一张图由两人分别手工标注与校正预标注，成员 01 独立核准参考。</p></div>
    <button class="secondary" v-if="report" @click="download"><Download/>导出统计</button>
  </div>
  <p v-if="error" class="warning">{{error}}</p>
  <p v-else-if="!report" class="muted">正在核对计时数据…</p>
  <template v-else>
    <div class="card study-lead">
      <div><small><Timer/>平均有效耗时节省</small><strong>{{pct(report.saved_fraction)}}</strong><span>每张平均省 {{seconds(report.mean_saved_s,2)}} 秒</span></div>
      <div><small><CheckCheck/>校正更快的图片</small><strong>{{report.faster}} <em>/ {{report.paired_images}}</em></strong><span>每张配对差值中位数 {{seconds(report.median_saved_s)}} 秒</span></div>
      <div><small><ScanLine/>漏标率变化</small><strong>{{pct(report.manual.miss_rate)}} <em>→</em> {{pct(report.assisted.miss_rate)}}</strong><span>两组分别遗漏 {{report.manual.missed}} 个和 {{report.assisted.missed}} 个参考框</span></div>
    </div>
    <div class="studygrid">
      <article class="card charts">
        <div class="rowtitle">
          <h2>逐图用时</h2>
          <div class="switcher"><button v-for="item in filters" :key="item[0]" :class="{chosen:item[0]===group}" @click="group=item[0];opened=''">{{item[1]}}</button></div>
        </div>
        <div class="chartkey">
          <span v-for="(m,i) in modes" :key="m"><i :class="m"></i>{{titles[i]}}平均 {{seconds(activeMean(m))}} 秒</span>
        </div>
        <div class="barrow caption"><span>编号</span><span>有效操作时间（秒）</span><span>节省秒数</span><span></span></div>
        <template v-for="r in rows" :key="r.id">
          <button class="barrow paired" @click="opened=opened===r.id?'':r.id" :aria-expanded="opened===r.id">
            <span>{{r.id}}<small v-if="!r.proposals">无建议</small></span>
            <div class="bars">
              <div v-for="m in modes" :key="m"><i :class="m" :style="{width:(r[m].active_ms/maxTime*100)+'%'}"></i><span>{{seconds(r[m].active_ms/1000)}}</span></div>
            </div>
            <strong :class="{slow:r.saved_s<0}">{{r.saved_s>0?'+':''}}{{seconds(r.saved_s)}}</strong>
            <ChevronUp v-if="opened===r.id"/><ChevronDown v-else/>
          </button>
          <aside v-if="opened===r.id" class="pairdetail">
            模型给出 {{r.proposals}} 个建议区域，预生成耗时 {{seconds(r.generation_ms,0)}} 毫秒。
            <p v-for="(m,i) in modes" :key="m">{{titles[i]}} · 成员 {{r[m].annotator}}　漏 {{r[m].missed}} 框　多 {{r[m].extra}} 框　文字匹配 {{r[m].correct}}/{{r[m].readable}}　暂停 {{seconds(r[m].pause_ms/1000)}} 秒</p>
          </aside>
        </template>
        <p class="fine">点选一行可看两人的操作记录。正数表示校正省时。图上方的平均值随筛选变化，其他指标保留全部 12 对。</p>
      </article>
      <article class="card measurements">
        <h2>速度与标注质量</h2>
        <table>
          <thead><tr><th>指标</th><th v-for="title in titles" :key="title">{{title}}</th></tr></thead>
          <tbody><tr v-for="m in metrics" :key="m[0]"><td>{{m[0]}}</td><td v-for="k in modes" :key="k">{{m[1](report[k])}}</td></tr></tbody>
        </table>
        <div class="interpret">
          <h3>如何理解这组数字</h3>
          <p>在 {{report.groups.with_hints.n}} 张有建议的图上，校正平均用时 {{seconds(report.groups.with_hints.assisted_s)}} 秒。另 {{report.groups.without_hints.n}} 张未生成建议，校正组需要从头标注，平均用时 {{seconds(report.groups.without_hints.assisted_s)}} 秒。两类都保留在统计中。</p>
          <p>两组都有名称框未填文字。去掉名称后，预标注组在基准、含量及百分比上的完全匹配率较低。建议逐一复查数字和单位。</p>
          <p>计时不含预生成和暂停，模型预生成平均 {{seconds(report.mean_generation_ms,0)}} 毫秒。发放版切换标签页会暂停，并排窗口切出时可能仍会计时。小样本结果仅描述这次实验。</p>
        </div>
        <p class="fine">同类框按 IoU ≥ 0.5 一对一匹配。行关联要求名称、含量、已印百分比及基准关系同时正确。未填文字按未命中计。</p>
      </article>
    </div>
  </template>
</section>
</template>

<style scoped>
.study-lead,.studygrid{display:grid;gap:18px;align-items:start}
.study-lead{grid-template-columns:repeat(3,1fr);padding:21px 0;margin-bottom:18px}
.study-lead div{padding:0 24px;display:grid;gap:3px;border-left:1px solid var(--border)}
.study-lead div:first-child{border:none}.study-lead small{display:flex;align-items:center;gap:7px;color:var(--muted);font-size:13px}.study-lead span{font-size:12px;color:var(--muted)}.study-lead strong{color:var(--green);font:650 clamp(22px,2vw,32px)/1.6 system-ui;font-variant-numeric:tabular-nums}.study-lead em{font-style:normal;font-size:.74em;color:#85958d}
.studygrid{grid-template-columns:1.16fr 1fr}.charts,.measurements{padding:22px}.switcher{display:flex;gap:3px;background:#f0f4f1;border-radius:9px;padding:4px}
.switcher button{padding:5px 12px;color:var(--muted);font-size:12px;border-radius:6px}
.switcher .chosen{background:#fff;box-shadow:0 1px 4px #23443d20;color:var(--green);font-weight:650}
.chartkey,.chartkey span,.bars>div{display:flex;gap:8px;align-items:center}.chartkey{gap:20px;margin:14px 0;font-size:12px;color:#456158;flex-wrap:wrap}.chartkey i{height:9px;width:9px;border-radius:3px}
.manual{background:#91a6bb}.assisted{background:#16957c}.barrow{display:grid;grid-template-columns:56px minmax(0,1fr) 72px 16px;justify-content:stretch;gap:12px;align-items:center;font-variant-numeric:tabular-nums}.barrow>*:nth-child(3){text-align:right}
.caption{font-size:12px;color:var(--muted);padding:7px 0}.paired{width:100%;text-align:left;border-top:1px solid #e8eeeb;padding:7px 0;font-size:13px}.paired:hover{background:#f5faf8}.paired>span{font-weight:bold}.paired small{display:block;color:#a65a1c;font-size:10px;font-weight:500}
.paired strong{color:var(--green)}.paired strong.slow{color:#ae5712}.paired svg{color:#879990}.bars{padding-right:42px;color:#516961}
.bars i{height:8px;flex:none;border-radius:3px}.bars span{font-size:11px}.bars>div{min-height:16px}.pairdetail{background:#f2f6f3;padding:9px 13px;font-size:12px;color:#365d54;line-height:1.95;border-radius:9px}
.measurements table{margin-top:17px;white-space:normal;font-size:13px}.measurements td,.measurements th{padding:11px 8px}.measurements td:not(:first-child),.measurements th:not(:first-child){text-align:right}.measurements td:last-child{font-weight:600;color:#184c42}
.interpret{background:#edf6f2;padding:16px 18px;border-radius:12px;margin-top:22px;font-size:13px;color:#294b42;line-height:1.8}.interpret h3{color:var(--green);font-size:14px}.interpret p{margin-top:9px}.fine{margin:15px 0 0;font-size:12px;color:#60736a;line-height:1.8}
@media(max-width:1000px){.studygrid{grid-template-columns:1fr}.study-lead div{padding:0 12px}}
@media(max-width:650px){.study-lead{grid-template-columns:1fr;padding:12px 0;gap:10px}.study-lead div{display:flex;align-items:center;justify-content:space-between;border:0;gap:0}.study-lead span{display:none}.charts,.measurements{padding:13px}.switcher button{padding:4px 8px}.barrow{grid-template-columns:38px minmax(0,1fr) 54px 16px;gap:5px}.chartkey{gap:6px}.measurements table{font-size:12px}.measurements td,.measurements th{padding:9px 4px}}
</style>
