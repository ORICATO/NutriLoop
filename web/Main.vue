<script setup>
import {computed,onMounted,onUnmounted,ref,watch} from 'vue'
import {ScanLine, Layers, Inbox, ArrowRight, ArrowUpFromLine, SquareDashed, CircleCheck,
  CircleAlert, ArrowLeftRight, Download, Plus, Check, X, Clock3, RefreshCw, Box, Image as Picture,
  ChevronDown, Database, FileSearch, ZoomIn, LoaderCircle, ShieldCheck, Cpu, ExternalLink, Flag, CheckCircle2,
  ScanSearch, ArrowUpRight, FlaskConical, History, ChartNoAxesColumn, ChevronRight, Info, RotateCcw} from 'lucide-vue-next'
import Photo from './Photo.vue'
import Timing from './Timing.vue'
import Release from './Release.vue'
import Iteration from './Iteration.vue'
import Ledger from './Ledger.vue'

import RowEvidence from './RowEvidence.vue'
import ResolutionPanel from './ResolutionPanel.vue'
import Verification from './Verification.vue'
import Attribution from './Attribution.vue'
import {supplementFor} from './attribution.mjs'
const study=Object.values(import.meta.glob('../evidence/m9/summary.json',{eager:true,import:'default'}))[0]
const supplementPacket=Object.values(import.meta.glob('../evidence/m9/supplement.json',{eager:true,import:'default'}))[0]
const supplement=computed(()=>study&&supplementFor(study,supplementPacket))
import {ChartSpline} from 'lucide-vue-next'
import ReportDialog from './ReportDialog.vue'
import {labels,kinds,explainRow,fieldForBox,reasons,preview,latestFor} from './decisions.mjs'
const states={pending:'等待同步',submitted:'待复核',reviewed:'已复核',excluded:'已排除'}
const pages=[{id:'scan',name:'图像识别',icon:ScanLine},{id:'compare',name:'商品对比',icon:ArrowLeftRight},{id:'queue',name:'反馈队列',icon:Inbox},{id:'models',name:'模型部署',icon:ChartNoAxesColumn},{id:'timing',name:'标注对照',icon:Clock3}]
const status=ref({metrics:{runs:[]},stats:{},demos:[]}),error=ref(''),notice=ref(''),busy=ref(false),syncing=ref(false)
const chain=ref(null)
// A late history response must never overwrite a new file or demo selection.
// Reveal the controls after the initial snapshot or its error has been handled.
const restoring=ref(true)
const nextStep={demo_excluded:'演示图只用于演练，不能加入下一轮训练',isolated:'隔离自检，不能发布',excluded:'已由复核员排除',needs_review:'等待标注平台复核',needs_registration:'等待核实新的商品编号与使用权限',available:'已登记，可在增量训练中选用',reserved:'已由训练任务预留',consumed:'已生成训练子版本',revised:'后续子版本将重新核验最新修订'}
const correctionLog=ref(null),search=ref(''),findResults=ref([]),searching=ref(false)
let searchRun=0,traceRun=0
async function historySearch(){
  const run=++searchRun
  const q=search.value.trim()
  searching.value=!!q
  if(!q){findResults.value=[];return}
  try{
    const items=await api('requests?limit=60&q='+encodeURIComponent(q))
    if(run===searchRun)findResults.value=items
  }catch(e){if(run===searchRun)fail(e)}
  finally{if(run===searchRun)searching.value=false}
}
const historyList=computed(()=>search.value.trim()?findResults.value:recent.value)
async function fetchTrace(uid){
  const seq=++traceRun
  correctionLog.value=null
  const snapshot=await api('queue/'+uid+'/trace')
  if(seq!==traceRun)return
  chain.value=snapshot
  const info=await api('queue/'+uid+'/comparison')
  if(seq!==traceRun||chain.value?.input!==uid)return
  correctionLog.value=info
  // Fetch only existing observations. Opening a ticket must never run inference.
  const [recent]=await api('requests?limit=1&q='+encodeURIComponent(uid))
  if(!recent||recent.request_id===info.first_request||seq!==traceRun)return
  const seen=await api('requests/'+recent.request_id)
  if(seq===traceRun&&chain.value?.input===uid)
    correctionLog.value={...info,latest:latestFor(uid,info.first_request,seen)}
}
async function openTrace(q){
  if(chain.value?.input===q.uid){chain.value=null;correctionLog.value=null;traceRun++;return}
  try{await fetchTrace(q.uid)}catch(e){fail(e)}
}
const navigation=computed(()=>[
  ...pages,...(status.value.optimization?[{id:'revision',name:'整改验证',icon:ChartSpline}]:[]),
  ...(status.value.ledger_available?[{id:'ledger',name:'进化账本',icon:Database}]:[])
])
const page=ref('scan'),localFile=ref(null),url=ref(''),upload=ref(null),selected=ref(''),masks=ref([]),masking=ref(false)
const result=ref(null),fieldKey=ref('energy'),boxId=ref(''),scope=ref(''),queue=ref([]),recent=ref([]),rightChoice=ref(''),leftChoice=ref(''),diff=ref(null)
const form=ref(null),feedback=ref(null),sending=ref(false),exporting=ref(false)
const compareBusy=ref(false),historyOpen=ref(false),busyText=ref('读取图像')
let localURL='',notifyTimer,waiter,refreshId
const fmt=x=>Number.isFinite(x)?(x*100).toFixed(2)+'%':'—'
const id=x=>x?.slice(0,9)||'—'
const totalPending=computed(()=>(status.value.stats.pending||0)+(status.value.stats.submitted||0))
const selectedField=computed(()=>result.value?.fields?.find(x=>x.nutrient===fieldKey.value))
const rows=computed(()=>(result.value?.fields||[]).map(f=>({...f,view:explainRow(f)})))
const highlight=computed(()=>{
  if(boxId.value)return [boxId.value]
  const f=selectedField.value
  if(!f)return []
  return [...new Set([...Object.values(f.evidence||{}),...(f.row_needs_review?f.candidates?.map(c=>c.id)||[]:[])])]
})
const currentBoxes=computed(()=>result.value?.regions||[])
const mismatch=computed(()=>result.value?.review_count??rows.value.filter(f=>f.view.review).length)
const observedBasis=computed(()=>result.value?.regions?.find(x=>x.kind==='basis')?.text||'基准待核对')
const selectedRegion=computed(()=>{
  const k=boxId.value||preview(selectedField.value)
  return currentBoxes.value.find(x=>x.region_id===k)
})
const supplemental=computed(()=>status.value.supplements?.find(s=>s.id===selected.value))
const shortName=computed(()=>result.value?(result.value.supplement_id||result.value.demo_id||'上传图片')+' · '+id(result.value.request_id):
     localFile.value?.name||((supplemental.value?'补拍照片':'示例照片')+' · '+selected.value))
const activeMetric=computed(()=>status.value.metrics.runs?.find(r=>r.model===status.value.model))
async function api(path,options={}){
  const res=await fetch('/api/'+path,options)
  const data=await res.json().catch(()=>({}))
  if(!res.ok)throw Error(typeof data.detail==='string'?data.detail:'请求未完成，请检查本机服务')
  return data
}
const post=(path,data)=>api(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})
function fail(e){error.value=e.message||'服务连接失败'}
function toast(t){notice.value=t;clearTimeout(notifyTimer);notifyTimer=setTimeout(()=>notice.value='',4800)}
function reset(){result.value=null;feedback.value=null;fieldKey.value='energy';boxId.value='';masking.value=false;masks.value=[];error.value='';exporting.value=false;historyOpen.value=false}
function pick(d){if(busy.value)return; reset();localFile.value=null;selected.value=d.id;url.value=d.image}
function selectFile(f){
  if(!f||busy.value)return
  if(!['image/png','image/jpeg','image/webp'].includes(f.type)||f.size>24*1024*1024){error.value='请使用 24 MiB 内的 PNG、JPEG 或 WebP 图片';return}
  reset()
  if(localURL)URL.revokeObjectURL(localURL)
  localURL=URL.createObjectURL(f);localFile.value=f;selected.value='';url.value=localURL
}
function selectField(key){fieldKey.value=key;boxId.value=''}
function selectBox(k){
  fieldKey.value=fieldForBox(result.value?.fields||[],k)
  boxId.value=k
}
function apply(r){
  reset()
  result.value=r;url.value=r.image;selected.value=r.supplement_id||r.demo_id||'';localFile.value=null
  fieldKey.value=r.fields.find(x=>explainRow(x).review)?.nutrient||r.fields[0]?.nutrient||''
}
async function openRecord(rid){
  try{apply(await api('requests/'+rid));page.value='scan';window.scrollTo({top:0,behavior:'smooth'})}catch(e){fail(e)}
}
async function recognize(){
  if(busy.value||!url.value)return
  if(result.value){await openRecord(result.value.request_id);return}
  busy.value=true;error.value='';masking.value=false;busyText.value='检测营养表和文字区域'
  waiter=setTimeout(()=>busyText.value='正在本机加载模型并识别，首次会稍慢',2400)
  const form=new FormData()
  if(localFile.value)form.append('file',localFile.value);else form.append(supplemental.value?'supplement_id':'demo_id',selected.value)
  form.append('masks',JSON.stringify(masks.value))
  try{
    const r=await api('recognize',{method:'POST',body:form})
    apply(r);await loadRecent()
  }catch(e){fail(e)}finally{busy.value=false;clearTimeout(waiter)}
}
async function loadRecent(){recent.value=await api('requests')}
async function loadQueue(){
  const r=await api('queue');queue.value=r.items;status.value.stats=r.stats
  if(chain.value){
    await fetchTrace(chain.value.input)
  }
}
async function refresh(){
  syncing.value=true
  try{await post('annotations/sync',{});await loadQueue();toast('已核对本机与标注平台状态')}catch(e){fail(e)}finally{syncing.value=false}
}
function go(target){
  page.value=target;error.value='';historyOpen.value=false;exporting.value=false
  if(target==='queue')loadQueue().catch(fail)
  if(target==='compare'&&!leftChoice.value&&result.value)leftChoice.value=result.value.request_id
}
function changeMask(){
  if(!result.value)masking.value=!masking.value
}
function report(){form.value.show()}
let lastEvent=null
async function submitFeedback(correct,detail={}){
  if(sending.value||!result.value)return
  sending.value=true;error.value=''
  const body={request_id:result.value.request_id,correct}
  if(!correct)Object.assign(body,detail)
  const fingerprint=JSON.stringify(body)
  if(lastEvent?.fingerprint!==fingerprint)lastEvent={fingerprint,event_id:crypto.randomUUID()}
  try{
    const r=await post('feedback',{...body,event_id:lastEvent.event_id})
    feedback.value=r
    status.value.stats=r.stats
    if(!correct)form.value.close()
    toast(correct?'已记录本次识别正确':r.state==='pending'?'已保存到本机，等待平台同步':(r.merged?'已合并同图反馈':'已创建复核任务')+' · #'+r.task_id)
    await loadQueue()
  }catch(e){fail(e)}finally{sending.value=false}
}
function addCompare(){
  const key=result.value.request_id
  if(!leftChoice.value||leftChoice.value===key)leftChoice.value=key
  else rightChoice.value=key
  go('compare');if(leftChoice.value&&rightChoice.value)calculate()
}
let comparisonRevision=0
async function calculate(){
  const revision=++comparisonRevision
  diff.value=null;compareBusy.value=false
  if(!leftChoice.value||!rightChoice.value||leftChoice.value===rightChoice.value)return
  compareBusy.value=true
  try{
    const rows=await post('compare',{left:leftChoice.value,right:rightChoice.value})
    if(revision===comparisonRevision)diff.value=rows
  }catch(e){if(revision===comparisonRevision)fail(e)}
  finally{if(revision===comparisonRevision)compareBusy.value=false}
}
function exportFile(ext){
  exporting.value=false
  const a=document.createElement('a')
  if(ext==='csv')a.href='/api/requests/'+result.value.request_id+'/export.csv'
  else a.href=URL.createObjectURL(new Blob([JSON.stringify(result.value,null,2)],{type:'application/json'}))
  a.download='NutriLoop-'+id(result.value.request_id)+'.'+ext
  document.body.append(a);a.click();a.remove();if(ext==='json')setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
async function setup(){
  try{
    status.value=await api('status')
    await Promise.all([loadRecent(),loadQueue()])
    const previous=recent.value.find(r=>r.source==='demo'&&r.deployment_id===status.value.deployment_id)
    const replay=new URLSearchParams(location.search).get("request")
    if(replay&&/^[a-f0-9]{32}$/.test(replay))await openRecord(replay)
    else if(["iterations",...(study&&status.value.optimization?['attribution']:[]),...navigation.value.map(p=>p.id)].includes(new URLSearchParams(location.search).get("tab"))){
      if(previous)apply(await api("requests/"+previous.request_id))
      else if(status.value.demos.length)pick(status.value.demos[0])
      go(new URLSearchParams(location.search).get("tab"))
    }
    else if(previous)await openRecord(previous.request_id)
    else if(status.value.demos.length)pick(status.value.demos.find(d=>d.id==='A4962')||status.value.demos[0])
  }catch(e){fail(e)}finally{restoring.value=false}
}
async function refreshStatus(message=''){
  try{
    status.value=await api('status')
    if(message)toast(message)
  }catch(e){fail(e)}
}
function pageFocus(){
  if(page.value==='queue')loadQueue().catch(()=>{})
  if(!document.hidden)refreshStatus()
}
onMounted(()=>{setup();window.addEventListener('focus',pageFocus);refreshId=setInterval(pageFocus,9000)})
onUnmounted(()=>{if(localURL)URL.revokeObjectURL(localURL);clearInterval(refreshId);clearTimeout(waiter);window.removeEventListener('focus',pageFocus)})
</script>

<template>
<main v-if="restoring" class="container center" role="status" aria-busy="true">
  <LoaderCircle class="spin" aria-hidden="true"/> 正在载入最近识别记录…
</main>
<template v-else>
<header class="mast">
  <div class="navbar">
    <button class="wordmark" @click="go('scan')"><span class="logo"><ScanLine/></span> NutriLoop</button>
    <nav><button v-for="p in navigation" :key="p.id" :class="{active:p.id===page||p.id==='queue'&&page==='iterations'||p.id==='revision'&&page==='attribution'}" @click="go(p.id)"><component :is="p.icon"/>{{p.name}}<b v-if="p.id==='queue'&&totalPending">{{totalPending}}</b></button></nav>
    <button class="device" @click="go('models')"><i></i>{{status.device==='gpu'?'本机 GPU':'本机 CPU'}}<span v-if="status.model">{{status.metrics.title||('R0 · '+status.metrics.seed)}}</span></button>
  </div>
</header>
<main class="container">
  <div v-if="status.optimization" class="delivered v2banner">
    <span><ShieldCheck/>M8 独立工作台 · {{status.optimization.models.includes(status.model)?'新版解析':'当前权重使用原版解析'}} · {{status.device==='gpu'?'GPU':'CPU'}}</span>
    <span>部署页为原版验证指标　<a href="http://127.0.0.1:8841/" rel="noopener" target="_blank">M7 对照 <ExternalLink/></a></span>
  </div>
  <div v-if="status.delivery" class="delivered">
    <span><ShieldCheck/>课程交付版 · {{status.delivery.mode==='gpu'?'GPU 优先':'CPU 兼容'}} · {{status.delivery.release.slice(0,8)}}</span>
    <span>{{status.delivery.reference_ready?'已连接只读评估档案':'未接入评估档案，可查看账本'}}　<a href="/api/course/notice" target="_blank" rel="noopener">源码与许可 <ExternalLink/></a></span>
  </div>
  <div v-if="error" class="warning" role="alert"><CircleAlert/>{{error}}<button @click="error=''"><X/></button></div>
  <section v-show="page==='scan'" class="scan">
  <div class="pagehead">
    <div><h1>营养成分表识别</h1><p>上传一张包装照片，逐项核对营养数值和原文。</p></div>
    <div class="headtools">
      <button class="secondary" @click="historyOpen=!historyOpen"><History/>识别记录<ChevronDown/></button>
      <button class="primary" :disabled="busy" @click="upload.click()"><ArrowUpFromLine/>上传图片</button>
      <input type="file" ref="upload" accept="image/png,image/jpeg,image/webp" hidden @change="e=>{selectFile(e.target.files[0]);e.target.value=''}">
      <div class="dropdown recent" v-if="historyOpen">
        <input type="search" v-model="search" @input="historySearch" aria-label="搜索历史记录" placeholder="查请求号、照片编号或模型版本" maxlength="100">
        <p v-if="searching">正在查询…</p><p v-else-if="!historyList.length">暂无匹配的识别记录</p>
        <button v-for="r in historyList" :key="r.request_id" @click="openRecord(r.request_id)"><img :src="r.image" alt=""><span>{{r.supplement_id||r.demo_id||'上传图片'}} · {{id(r.request_id)}}<small>{{r.created.slice(0,19).replace('T',' ')}}</small></span></button>
      </div>
    </div>
  </div>
  <div class="workspace">
    <div class="card viewer" @dragover.prevent @drop.prevent="selectFile($event.dataTransfer.files[0])">
      <div class="cardtop"><h2><Picture/>包装原图</h2><span class="filename">{{shortName}}</span>
        <span v-if="!result&&supplemental" class="chip">{{supplemental.role==='boundary'?'边界样例 · 不入训':'补拍候选 · 先复核'}}</span>
        <button v-else-if="!result" class="flat" :class="{on:masking}" @click="changeMask" :disabled="busy"><SquareDashed/>{{masking?'完成遮挡':'隐私遮挡'}}</button>
        <button v-else class="flat" @click="upload.click()"><RefreshCw/>更换图片</button>
      </div>
      <Photo :url="url" :boxes="currentBoxes" :focus="highlight" :masking="masking" :masks="masks" @mask="masks.push($event)" @undo="masks.pop()" @select="selectBox"/>
      <div v-if="result" class="legend">
        <span v-for="(v,k) in kinds" :key="k"><i :class="k"></i>{{v}}</span><b>{{currentBoxes.length}} 个框</b>
      </div>
      <div v-else class="before"><ShieldCheck/>本机处理，遮挡后的图片用于识别</div>
      <div class="examples">
        <div class="supplements" v-if="status.supplements?.length">
          <div class="rowtitle"><b>小组补拍</b><small>已隔离独立核验图</small></div>
          <div class="pick8"><button v-for="s in status.supplements" :key="s.id" :class="{chosen:selected===s.id}" :disabled="busy" @click="pick(s)" :data-sample="s.id"><img :src="s.image" alt=""><span>{{s.id}}<small>{{s.role==='boundary'?'边界':'反馈'}}</small></span></button></div>
        </div>
        <div class="rowtitle"><b>示例图片</b><small>选择图片后点击开始识别</small></div>
        <div class="strip"><button v-for="(d,i) in status.demos" :key="d.id" :title="'示例 '+(i+1)+' · '+d.id" :aria-label="'示例 '+(i+1)" :class="{chosen:selected===d.id}" @click="pick(d)" :disabled="busy"><img loading="lazy" :src="d.image" alt=""><i v-if="selected===d.id"><Check/></i></button></div>
      </div>
    </div>
    <div class="card analysis">
      <div class="cardtop"><h2><ScanSearch/>识别结果</h2><span class="chip" v-if="result"><Clock3/>{{Math.round(result.elapsed_ms)}} ms</span>
        <div v-if="result" class="menu"><button class="flat" @click="exporting=!exporting"><Download/>导出<ChevronDown/></button>
          <div v-if="exporting" class="dropdown"><button @click="exportFile('csv')">CSV 表格</button><button @click="exportFile('json')">JSON 快照</button></div>
        </div>
      </div>
      <div class="empty" v-if="!result">
        <div class="abstract"><span></span><span></span><span></span><span></span><div class="illus"><ScanSearch/></div></div>
        <h2>{{busy?'正在识别':'核对图片，准备识别'}}</h2>
        <p v-if="busy">{{busyText}}</p><p v-else>请确认整张营养表清晰可见。<br>如有个人信息，可先在原图上遮挡。</p>
        <button class="primary run" @click="recognize" :disabled="busy||!url"><LoaderCircle v-if="busy" class="spin"/><ScanLine v-else/>{{busy?'处理中':'开始识别'}}<ArrowRight v-if="!busy"/></button>
      </div>
      <template v-else>
        <div class="resultinner">
          <p class="snapshotLabel" :class="{historical:result.deployment_id!==status.deployment_id}">
            <History v-if="result.deployment_id!==status.deployment_id"/>
            {{result.deployment_id!==status.deployment_id?'历史快照':'识别版本'}}　{{result.profile_label||id(result.model)}} · {{result.parser_version||'v1'}} · {{result.deployment_id}}
          </p>
          <div class="basisline"><div><small>计量基准</small><strong>{{observedBasis}}</strong></div>
            <div :class="['flag',mismatch?'warn':'']"><CircleAlert v-if="mismatch"/><CircleCheck v-else/>{{mismatch?mismatch+' 项待核对':'五项已提取'}}</div>
          </div>
          <div class="fieldgrid"><div class="frow fhead"><span>营养素</span><span>含量及单位</span><span>NRV%</span><span></span></div>
            <button v-for="f in rows" :key="f.nutrient" :data-nutrient="f.nutrient" :data-row-status="f.row_status" :aria-pressed="fieldKey===f.nutrient" :class="['frow',fieldKey===f.nutrient&&'selected']" @click="selectField(f.nutrient)">
              <span>{{labels[f.nutrient]}}</span>
              <span :class="{uncertain:f.view.amountReview}" :data-status="f.amount_status">{{f.view.amount}}</span>
              <span :class="{uncertain:f.view.referenceReview}" :data-status="f.reference_status">{{f.view.reference}}</span>
              <CircleAlert v-if="f.view.review" class="amber" aria-label="该行待核对"/><ChevronRight v-else/>
            </button>
          </div>
          <RowEvidence :result="result" :field="selectedField" :region="selectedRegion" :url="url" @choose="boxId=$event"/>
          <ResolutionPanel v-if="result.baseline_fields" :snap="result" @focus="selectBox"/>
          <button class="compareaction" @click="addCompare"><ArrowLeftRight/>加入商品对比<ArrowUpRight/></button>
        </div>
        <div class="feedback">
          <div v-if="feedback" class="response"><CheckCircle2/>{{feedback.state==='correct'?'已记录正确反馈':feedback.state==='pending'?'已保存，等待同步':'已关联复核任务 #'+feedback.task_id}}<button v-if="feedback.task_id" @click="go('queue')">查看队列</button></div>
          <template v-else><strong>结果是否正确？</strong><div class="choices">
            <button class="secondary" :disabled="sending" @click="submitFeedback(true)"><Check/>正确</button>
            <button class="primary" @click="report"><Flag/>有误，反馈</button>
          </div></template>
        </div>
      </template>
    </div>
  </div>
  </section>
  <section v-if="page==='compare'">
    <div class="pagehead"><div><h1>商品对比</h1><p>仅换算同一物理量的可读数值，保留包装上的比较符。</p></div><button class="primary" @click="go('scan')"><Plus/>识别另一件</button></div>
    <div class="card pad">
      <div class="picks">
        <label v-for="side in ['left','right']" :key="side">
          <b>{{side==='left'?'商品 A':'商品 B'}}</b>
          <img v-if="side==='left'?leftChoice:rightChoice" :src="'/api/requests/'+(side==='left'?leftChoice:rightChoice)+'/image'" alt="">
          <select :value="side==='left'?leftChoice:rightChoice" @change="e=>{if(side==='left')leftChoice=e.target.value;else rightChoice=e.target.value;diff=null;calculate()}">
            <option value="">选择识别记录</option><option v-for="r in recent" :key="r.request_id" :value="r.request_id">{{r.source==='demo'?'示例':'上传'}} · {{id(r.request_id)}} · {{r.created.slice(11,19)}}</option>
          </select>
        </label>
      </div>
      <p class="muted center" v-if="!diff">{{leftChoice&&leftChoice===rightChoice?'请选择两条不同记录':'选择两条识别记录即可对比。'}}</p>
      <table v-else><thead><tr><th>项目</th><th>商品 A</th><th>商品 B</th><th>A − B</th></tr></thead><tbody>
        <tr v-for="r in diff" :key="r.nutrient"><th>{{labels[r.nutrient]}}</th>
          <td v-for="(side,index) in [r.left,r.right]" :key="index"><template v-if="side">{{side.operator==='='?'':side.operator}}{{side.value}} {{side.unit}} / {{side.per}}<small>{{side.original}} × 100 ÷ {{side.quantity}}</small></template><template v-else>—</template></td>
          <td>{{r.reason||((Number(r.delta)>0?'+':'')+r.delta+' '+r.left.unit)}}</td></tr>
      </tbody></table>
    </div>
  </section>
  <section v-if="page==='queue'">
    <div class="pagehead"><div><h1>反馈队列</h1><p>同一张图合并为一项任务，每次反馈均保留当时的识别记录。</p></div>
      <div class="headtools"><button class="secondary" :disabled="syncing" @click="refresh"><RefreshCw :class="{spin:syncing}"/>同步标注平台</button>
      <button v-if="status.metrics.title" class="primary" @click="go('iterations')"><Layers/>增量训练</button></div></div>
    <div class="summarybar card"><div v-for="(label,key) in {pending:'等待同步',submitted:'待复核',reviewed:'已复核',excluded:'已排除',events:'全部反馈'}" :key="key"><small>{{label}}</small><strong>{{status.stats[key]||0}}</strong></div></div>
    <div class="card queue">
      <div v-if="!queue.length" class="center muted">暂无异常图片。识别后点击“有误，反馈”可创建复核任务。</div>
      <article v-for="q in queue" :key="q.uid">
        <div v-if="q.campus_ref" class="campus-origin">
          <strong>校园发布版 · 回执 {{q.campus_ref}}</strong>　只授权本次复核，入训前须另行核实授权
        </div>
        <img :src="q.image" alt=""><div class="qdetail"><b>{{(q.error_types||[q.error_type]).map(t=>reasons[t]).join('、')}} <span class="chip">{{states[q.state]}}</span></b><p>{{q.correction||'没有附加更正'}}</p>
        <small>{{q.supplement_id||''}} 任务 {{q.task_id?'#'+q.task_id:'待同步'}}　{{q.reports}} 次上报　优先分 {{q.priority}}　{{q.source==='demo'?'演示图，不入库':q.registration?.consumed?'已入库':q.registration?.job?'已关联训练任务':q.training_eligible?'已登记':q.source==='live_unverified'?'新上传':''}}</small></div>
        <button class="secondary" @click="openTrace(q)" :aria-expanded="chain?.input===q.uid"><Layers/>{{chain?.input===q.uid?'收起来源':'查看来源'}}</button>
        <button class="secondary" @click="openRecord(q.request_id)">查看原预测</button>
        <a class="primary" v-if="q.state==='submitted'" :href="'/review/'+q.uid" target="_blank" rel="noopener">去复核<ExternalLink/></a>
        <section class="lineage" v-if="chain?.input===q.uid">
          <div class="lineageTop"><b>反馈来源 · 任务 #{{chain.task}}</b><span>{{chain.reviewer?'成员 '+chain.reviewer+' 已核准 · 当前版本 '+chain.revision:states[chain.decision]}}</span></div>
          <p>{{nextStep[chain.disposition]}}</p>
          <ResolutionPanel v-if="correctionLog" :history="correctionLog" @record="openRecord"/>
          <div class="records">
            <template v-for="[label,value] in [['图片摘要',chain.input],['首次请求',chain.original],['部署编号',chain.deployment],['模型编号',chain.model],['原预测摘要',chain.prediction],['核准结果',chain.result_sha],['入库登记',chain.review_id],['迭代任务',chain.job],['子版本',chain.dataset],['新模型',chain.trained_model]]" :key="label">
              <template v-if="value"><small>{{label}}</small><code>{{value}}</code></template>
            </template>
          </div>
        </section>
      </article>
    </div>
  </section>
  <Timing v-if="page==='timing'"/>
  <div v-if="study&&status.optimization&&['revision','attribution'].includes(page)" class="revisionTabs" role="group" aria-label="实验记录">
    <button :aria-pressed="page==='revision'" @click="go('revision')">M8　解析与工时</button>
    <button :aria-pressed="page==='attribution'" @click="go('attribution')">M9　选样归因</button>
  </div>
  <Attribution v-if="page==='attribution'&&status.optimization&&study" :record="study" :supplement="supplement"/>
  <Verification v-if="page==='revision'&&status.optimization"/>
  <Ledger v-if="page==='ledger'&&status.ledger_available"/>
  <Iteration v-if="page==='iterations'" @back="go('queue')" @changed="refreshStatus()" @models="go('models')"/>
  <Release v-if="page==='models'&&status.metrics.title" @updated="refreshStatus"/>
  <section v-else-if="page==='models'">
    <div class="pagehead"><div><h1>模型基线</h1><p>30 张冷启动训练图 · 30 张独立验证图 · 三个随机种子</p></div></div>
    <div class="card pad modeltable">
      <h2><Cpu/>当前部署 {{status.deployment_id}}</h2>
      <p class="muted">优先选择符合门槛且验证字段 F1 最高的版本。以下指标均来自验证集。</p>
      <table><thead><tr><th>版本</th><th>检测 mAP@0.5</th><th>文字准确率</th><th>字段 F1</th><th>自动覆盖率</th><th>P95 时延</th></tr></thead>
      <tbody><tr v-for="r in status.metrics.runs" :key="r.seed" :class="{best:r.model===status.model}"><th>R0 · {{r.seed}} <span class="chip" v-if="r.model===status.model">使用中</span></th><td>{{fmt(r.map50)}}</td><td>{{fmt(r.text_accuracy)}}</td><td>{{fmt(r.field_f1)}}</td><td>{{fmt(r.coverage)}}</td><td>{{Math.round(r.latency.p95_ms)}} ms</td></tr></tbody></table>
      <div class="records"><small>模型版本</small><code>{{status.model}}</code><small>训练版本</small><code>{{status.metrics.dataset}}</code><small>验证版本</small><code>{{status.metrics.version}}</code></div>
    </div>
  </section>
  <footer><span>NutriLoop · 本地识别工作台</span><span>示例图片来自 Open Food Facts contributors · CC BY-SA 3.0</span></footer>
</main>
<ReportDialog ref="form" :result="result" :field="selectedField" :region="selectedRegion" :sending="sending" :error="error" @report="submitFeedback(false,$event)"/>
<div v-if="notice" class="toast" role="status"><CircleCheck/>{{notice}}</div>
</template>
</template>
