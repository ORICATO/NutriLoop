<script setup>
import {ref,computed,onMounted,onUnmounted} from 'vue'
import {admissionText,taskAdvice,conditionName} from './decisions.mjs'
import {signalText,selectionIsCurrent} from './feedbackAdvice.mjs'
import {Layers, FlaskConical, RefreshCw, Play, ShieldCheck, CircleAlert, ArrowLeft, ChevronRight, Check, Hourglass, Save, LoaderCircle} from 'lucide-vue-next'

const emit=defineEmits(['back','changed','models'])
const data=ref(null),queue=ref([]),error=ref(''),message=ref(''),selected=ref([]),pending=ref('')
const policy=ref({auto_queue:false,threshold:10,auto_publish:false})
const product=ref({}),confirmed=ref({}),dirty=ref(false)
const labels={queued:'等待启动',building:'核对并构建数据',training:'训练中',validating:'验证中',paused:'中断可恢复',candidate:'可供部署',invalid:'核准失效',cancelled:'已取消',rejected:'未通过准入',published:'已发布'}
const f=x=>(x*100).toFixed(2)+'%'
const blocking=j=>j.result?.gate?.reasons?.length?j.result.gate.reasons.map(admissionText).join('、'):j.reason
const jobActive=j=>['building','training','validating'].includes(j.state)
const live=computed(()=>queue.value.filter(r=>r.source==='live_unverified'&&r.state==='reviewed'&&
  (!r.registration||r.registration.revision!==r.revision&&!r.registration.job)))
const rehearsal=computed(()=>data.value?.rehearsal)
const advice=ref(null),limit=ref(5)
const canSuggest=computed(()=>Number.isInteger(limit.value)&&limit.value>=1&&limit.value<=20)
const adviceRows=computed(()=>Object.fromEntries((advice.value?.items||[]).map(r=>[r.review_id,r])))
const waiting=computed(()=>data.value?.jobs.filter(j=>['queued','paused'].includes(j.state)).length||0)
let timer,rev=0
async function api(path,body){
  const r=await fetch('/api/'+path,body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)})
  const x=await r.json().catch(()=>({}))
  if(!r.ok)throw Error(x.detail||'服务暂不可用')
  return x
}
async function refresh(){
  const n=++rev
  try{
    const [d,q]=await Promise.all([api('iterations'),api('queue')])
    if(rev!==n)return
    data.value=d;queue.value=q.items
    if(advice.value?.items.some(r=>!d.available.some(a=>a.review_id===r.review_id)))advice.value=null
    for(const r of q.items)if(r.supplement_id&&!product.value[r.uid])product.value[r.uid]=r.supplement_id
    selected.value=selected.value.filter(k=>d.available.some(x=>x.review_id===k))
    if(!dirty.value)policy.value={...d.settings}
  }catch(e){error.value=e.message}
}
async function submit(key,request,success){
  if(pending.value)return
  pending.value=key;error.value='';message.value=''
  try{
    await request()
    message.value=success
    emit('changed')
  }catch(e){error.value=e.message}
  finally{pending.value='';await refresh()}
}
function register(r){
  return submit(r.uid,()=>api('iteration-reviews',{uid:r.uid,revision:r.revision,product:product.value[r.uid],confirmed:!!confirmed.value[r.uid]}),'已核对标注平台，商品登记完成')
}
function savePolicy(){
  if(policy.value.auto_publish&&!data.value.settings.auto_publish&&!confirm('启用后，明确选择自动发布的任务通过全部门槛且父部署未变化时可自动上线。继续吗？'))return
  submit('settings',async()=>{await api('iterations/settings',policy.value);dirty.value=false},'已保存设置')
}
function enqueue(){
  submit('create',()=>api('iterations',{review_ids:selected.value,auto_publish:data.value.settings.auto_publish}),'任务已创建，等待手动启动')
}
async function recommend(apply=false){
  if(pending.value||!canSuggest.value)return
  pending.value='recommend';error.value='';message.value=''
  try{
    const previous=advice.value
    const latest=await api('iterations/recommend',{limit:limit.value})
    advice.value=latest
    if(apply){
      if(!selectionIsCurrent(previous,latest,data.value.available)){
        error.value='可选商品或部署已变化。已保留原勾选，请刷新并重新核对。'
        return
      }
      selected.value=[...latest.selected]
      message.value='已更新勾选。可手动调整，尚未创建训练任务。'
    }
  }catch(e){advice.value=null;error.value=e.message}
  finally{pending.value=''}
}
function launch(j){
  if(!confirm('将核验核准版本并启动本机 GPU，训练期间原生 GPU 识别可能暂时不可用。确认继续？'))return
  submit(j.id,()=>api('iterations/'+j.id+'/run',{}),'任务已完成，请查看准入结果')
}
function cancel(j){submit(j.id,()=>api('iterations/'+j.id+'/cancel',{}),'已取消任务，释放未入库记录')}
onMounted(()=>{refresh();timer=setInterval(()=>{if(!document.hidden&&(pending.value||data.value?.jobs.some(jobActive)))refresh()},3500)})
onUnmounted(()=>clearInterval(timer))
</script>
<template>
<section class="iteration">
  <div class="pagehead">
    <div><button class="return" @click="emit('back')"><ArrowLeft/>反馈队列</button><h1>增量训练</h1>
      <p>复核通过后核实商品身份，再将脱敏图片和已确认的标注加入子版本。</p></div>
    <button class="secondary" @click="refresh"><RefreshCw/>刷新进度</button>
  </div>
  <p v-if="error" class="warning" role="alert"><CircleAlert/>{{error}}</p>
  <p v-if="message" class="success" role="status"><Check/>{{message}}</p>
  <template v-if="data">
  <p v-if="data.training_notice" class="warning" role="status"><CircleAlert/>{{data.training_notice}}</p>
  <p v-else class="advice" role="status">{{taskAdvice(data,queue)}}</p>
  <div class="card counts">
    <div v-for="[label,num] in [['待登记',live.length],['可选商品',data.available.length],['等待启动',waiting],['已入库',data.ingested]]" :key="label"><small>{{label}}</small><strong>{{num}}</strong></div>
  </div>
  <div class="layout">
    <div class="stack">
      <section class="card block">
        <h2><Layers/>真实回流商品</h2>
        <p class="muted">创建任务时逐一回读已核准标注。保留商品、近重复图、演示图和自检图均不入库。</p>
        <p v-if="data.platform_ready===false" class="warning" role="status">标注平台暂时无法核准。已保留本机记录，恢复后请刷新进度。</p>
        <article v-for="r in live" :key="r.uid" class="entry">
          <img :src="r.image" alt="已复核的商品"><div><b>回流任务 #{{r.task_id}} · 修订 {{r.revision-1}}</b>
            <input :aria-label="'商品编号 '+r.task_id" :readonly="!!r.supplement_id" type="text" placeholder="条码，或组内唯一商品编号" maxlength="64" v-model.trim="product[r.uid]">
            <label><input type="checkbox" v-model="confirmed[r.uid]">已核实为新商品，并确认可用于本机训练</label></div>
          <button class="secondary" :disabled="!!pending||data.platform_ready===false||!confirmed[r.uid]||!product[r.uid]" @click="register(r)">登记</button>
        </article>
        <div class="selection" v-if="data.can_queue!==false&&data.available.length">
          <strong>根据核准结果推荐</strong>
          <p>优先选择能定位到检测或文字错误的商品。每满 5 个名额，从其余有训练信号的商品中随机留 1 个。仅参考值或解析问题不自动勾选。</p>
          <div class="selection-actions">
            <label>最多 <input type="number" min="1" max="20" step="1" v-model.number="limit" aria-label="推荐上限" :disabled="!!pending" @input="advice=null"> 款</label>
            <button class="secondary" :disabled="!!pending||!canSuggest||data.platform_ready===false" @click="recommend()">查看推荐</button>
          </div>
          <small v-if="!canSuggest">请输入 1 至 20 的整数。</small>
          <div v-if="advice" class="selection-actions" role="status">
            <small>{{advice.selected.length?'建议选用 '+advice.selected.length+' 款':'暂无符合条件的商品'}}{{advice.invalidated?'，有 '+advice.invalidated+' 款核准已失效':''}}</small>
            <button v-if="advice.selected.length" class="link" :disabled="!!pending" @click="recommend(true)">用推荐替换勾选</button>
          </div>
        </div>
        <label class="choice" v-for="r in data.available" :key="r.review_id">
          <input type="checkbox" :disabled="data.can_queue===false||!!pending" v-model="selected" :value="r.review_id"><span>任务 #{{r.task}} · 复核版本 {{r.approval}}
            <small v-if="adviceRows[r.review_id]" class="reason"><b v-if="advice.selected.includes(r.review_id)">推荐 · </b>{{signalText(adviceRows[r.review_id])}}</small>
          </span><code>{{r.review_id.slice(0,12)}}</code>
        </label>
        <div v-if="data.platform_ready!==false&&!live.length&&!data.available.length" class="emptyInbox"><ShieldCheck/>暂无可添加的真实反馈</div>
        <div class="actions" v-if="data.can_queue!==false"><small>已选 {{selected.length}} 款</small>
          <button class="primary" :disabled="!selected.length||!!pending" @click="enqueue">创建迭代任务<ChevronRight/></button>
        </div>
      </section>
      <section class="card block">
        <h2><Hourglass/>任务记录</h2>
        <p class="muted" v-if="!data.jobs.length">还没有真实训练任务。隔离自检单独展示。</p>
        <article class="job" v-for="j in data.jobs" :key="j.id">
          <div class="cap"><b>{{j.count}} 款新商品 · {{labels[j.state]}}</b><span>{{j.auto_publish?'准入后可自动发布':'手动发布'}}</span></div>
          <small>任务 {{j.id.slice(0,12)}} · 父部署 {{j.deployment}} · {{j.trigger==='threshold'?'同步触发':'手动创建'}}</small>
          <div v-for="s in j.progress" :key="s.component" class="step"><span>{{s.component==='det'?'检测':'识别'}}</span><progress :max="s.total" :value="s.step"/><code>{{s.step}} / {{s.total}}</code></div>
          <p v-if="blocking(j)" class="why">{{blocking(j)}}</p>
          <p v-if="j.result">原解析验证 F1 {{f(j.result.metrics.field_f1)}} · 基准或单位错误 {{j.result.metrics.serious}} 项 · P95 {{j.result.metrics.p95_ms.toFixed(1)}} ms</p>
          <div v-if="j.result?.structured" class="guard-table">
            <div class="guard-line"><strong>新版解析 · 验证</strong><b>父模型</b><b>子模型</b></div>
            <div v-for="[key,label,format] in [['field_f1','字段 F1',f],['amount_emitted','自动输出含量'],['fp','错误含量'],['nrv_correct','正确 NRV%'],['tables_exact','五项整表全对']]" :key="key" class="guard-line">
              <span>{{label}}</span><span v-for="k in ['previous','score']" :key="k">{{format?format(j.result.structured[k][key]):j.result.structured[k][key]}}</span>
            </div>
            <details v-if="j.result.structured.conditions">
              <summary>分组 F1 · {{j.result.structured.conditions.checks.passed?'通过':'未通过'}}</summary>
              <div v-for="(r,k) in j.result.structured.conditions.previous" :key="k" class="guard-line">
                <span>{{conditionName[k]||k}} · {{r.images}} 张</span><span>{{f(r.field_f1)}}</span><span>{{f(j.result.structured.conditions.score[k].field_f1)}}</span>
              </div>
            </details>
            <small>共 30 张开发验证图、150 个核心字段。入库、训练和发布分别记录。</small>
          </div>
          <p v-if="j.installed">首次发布 {{j.installed}}。当前使用版本请查看模型部署页。</p>
          <p v-if="j.budget?.revised_ids?.length||j.budget?.removed_ids?.length">继承样本中更新 {{j.budget.revised_ids.length}} 张，移除 {{j.budget.removed_ids.length}} 张。历史版本保留原标注。</p>
          <details v-if="j.budget"><summary>查看版本链</summary><code>父集 {{j.budget.parent}}</code><code>子集 {{j.dataset}}</code>
            <code v-if="j.trained">模型 {{j.trained}}</code><code v-for="r in j.reviews" :key="r">审核 {{r}}</code></details>
          <div class="actions"><button v-if="['queued','paused','invalid'].includes(j.state)" class="secondary" :disabled="!!pending" @click="cancel(j)">取消任务</button>
          <button v-if="jobActive(j)||['queued','paused'].includes(j.state)" class="primary" :disabled="!!pending||!!data.training_notice" @click="launch(j)"><LoaderCircle class="spin" v-if="j.id===pending"/><Play v-else/>{{j.id===pending?'正在执行':j.state==='queued'?'启动训练':'检查并恢复'}}</button>
          <button v-if="j.state==='candidate'" class="secondary" @click="emit('models')">查看部署</button></div>
        </article>
      </section>
    </div>
    <section class="card block policy" v-if="data.can_queue!==false">
      <h2>排队与发布</h2>
      <label><input type="checkbox" v-model="policy.auto_queue" @change="dirty=true">同步时按阈值排队</label>
      <div class="threshold"><span>最少新商品</span><input type="number" min="1" max="1000" aria-label="最少新商品" v-model.number="policy.threshold" @input="dirty=true" :disabled="!policy.auto_queue"> 款</div>
      <p>默认 10 款。达到阈值只会创建任务，训练必须手动启动。</p>
      <label><input type="checkbox" v-model="policy.auto_publish" @change="dirty=true">允许新任务通过准入后自动发布</label>
      <p>默认关闭。手动模式只登记通过准入的候选。训练期间父部署发生变化时停止自动切换。</p>
      <button class="secondary" :disabled="!!pending||!dirty" @click="savePolicy"><Save/>保存设置</button>
    </section>
    <section class="card block policy" v-else>
      <h2>已登记商品会保留</h2>
      <p>CPU 兼容模式不创建训练任务，也不触发自动排队。用 stop.cmd 停止后，在同一目录运行 start.cmd gpu 即可继续。</p>
    </section>
  </div>
  <section v-if="rehearsal" class="card block rehearsal">
    <div class="cap"><h2><FlaskConical/>隔离自检</h2><span>合成样例 · 0 次人工复核 · 未上线</span></div>
    <p>使用独立标注项目和合成布局答案，实际执行上报、复核回读、双模型微调与验证。以下数据不计入真实回流或正式三轮对照。</p>
    <div class="flow">
      <div><small>回流与复核</small><b>任务 #{{rehearsal.task}} · 修订 {{rehearsal.review_revision-1}}</b><small>生成器核准原文</small></div>
      <div><small>训练图</small><b>{{rehearsal.parent_images}} → {{rehearsal.child_images}} 张</b><small>新增 1 款合成商品</small></div>
      <div><small>模型更新</small><b>{{rehearsal.weights.det.steps}} + {{rehearsal.weights.rec.steps}} 步</b><small>YOLO 与 PaddleOCR</small></div>
      <div><small>验证集 · {{rehearsal.validation_images}} 张</small><b>{{f(rehearsal.field_f1)}} 字段 F1</b><small>{{rehearsal.state==='candidate'?'仅登记自检候选':'未通过准入，保留旧版'}}</small></div>
    </div>
    <p v-if="rehearsal.decision.reasons.length" class="why">{{rehearsal.decision.reasons.join('、')}}</p>
    <details><summary>核对自检版本</summary><code>任务 {{rehearsal.job}}</code><code>子集 {{rehearsal.child_dataset}}</code><code>模型 {{rehearsal.child_model}}</code></details>
  </section>
  </template>
</section>
</template>
<style scoped>
.iteration{font-variant-numeric:tabular-nums}
.selection{background:#f3f8f6;border-radius:10px;padding:14px;margin-top:16px;font-size:14px}
.selection p,.selection small,.reason{font-size:13px;line-height:1.6;color:#4b625b}
.selection-actions{display:flex;align-items:center;gap:10px;flex-wrap:wrap;justify-content:space-between;margin-top:10px}
.selection-actions input{width:69px}
.reason{display:block;margin-top:4px}.reason b,.selection .link{color:var(--green)}
.advice{padding:12px 16px;margin:0 0 16px;border-radius:9px;font-size:14px;background:#e4f2ec;color:#185848}
.guard-table{padding:12px;background:#f4f7f5;border-radius:10px}
.guard-line{display:grid;grid-template-columns:1.6fr 1fr 1fr;gap:8px;padding:6px 0;font-size:13px}
.guard-line>*:not(:first-child){text-align:right}
.guard-line+.guard-line{border-top:1px solid #dce6df}
.guard-table summary{font-size:13px;margin-bottom:6px}
.return{color:var(--green);margin-bottom:8px;font-size:13px}
.counts,.flow{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0;padding:21px 0}
.counts div,.flow div{padding:0 24px;border-left:1px solid var(--border)}.counts div:first-child,.flow div:first-child{border:0}
.counts strong{display:block;font-size:26px;line-height:1.4}
.layout{display:grid;grid-template-columns:1.8fr 1fr;align-items:start;gap:18px;margin:18px 0}
.stack{display:grid;gap:18px;min-width:0}
.block{padding:21px 23px}.block p,.job small{font-size:13px;color:var(--muted);margin:8px 0;line-height:1.8}
.policy label,.entry label,.choice,.threshold,.actions,.cap,.success,.step{display:flex;gap:9px;align-items:center}
.policy label,.threshold{margin-top:17px}.threshold{background:#f4f7f5;padding:8px 15px;border-radius:10px}
input{accent-color:var(--green)}input[type=number],input[type=text]{background:white;border:1px solid var(--border);border-radius:7px;padding:7px 10px;min-width:0}
input[type=number]{margin-left:auto;width:76px}input[type=text]{width:100%;margin:7px 0}
input[type=checkbox]{width:16px;height:16px;flex-shrink:0;margin:0}
button:disabled{cursor:default}
.policy button{margin-top:12px;width:100%}
.emptyInbox{background:#f5f8f6;border-radius:9px;text-align:center;padding:30px 12px;color:#6a7a72;margin:20px 0}
.emptyInbox svg{display:block;margin:0 auto 7px;height:25px;width:25px;color:#317763}
.actions,.cap{justify-content:space-between;flex-wrap:wrap;margin-top:10px}
.entry{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:15px 0;border-bottom:1px solid var(--border)}
.entry img{width:64px;height:76px;object-fit:cover;border-radius:7px}.entry>div{flex:1;min-width:160px}
.entry label,.choice,.cap span{font-size:13px}.choice{padding:12px 0;justify-content:flex-start}
.choice code{margin-left:auto}.cap span{color:var(--green);background:#e6f4ec;padding:5px 9px;border-radius:7px}
.job{padding:12px 0;border-top:1px solid var(--border);margin-top:14px}.job small{display:block}
.step span{min-width:36px}.step progress{accent-color:var(--green);flex:1}.step{font-size:12px}
.why{color:#8d4f16!important}.success{background:var(--tint);color:var(--green);padding:10px 16px;border-radius:9px;margin:10px 0}
details{margin-top:10px}summary{cursor:pointer;color:var(--green)}details code{display:block;font-size:12px;word-break:break-all;margin-top:7px;color:var(--muted)}
.flow{background:#f3f8f4;border-radius:10px;margin:15px 0}.flow b{font-size:19px;display:block;padding:4px 0}
.rehearsal .cap{margin:0}
@media(max-width:900px){.layout{grid-template-columns:1fr}.counts div,.flow div{padding:0 12px}.flow b{font-size:15px}}
@media(max-width:590px){.block{padding:17px 14px}.counts div{padding:0 9px}.counts small{font-size:11px}.counts strong{font-size:22px}.flow{grid-template-columns:1fr 1fr;row-gap:16px}.flow div:nth-child(3){border:0}.step progress{min-width:30px}}
</style>
