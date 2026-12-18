<script setup>
import {computed, onMounted, ref} from 'vue'
import {Check, ChevronRight, Cpu, History, LoaderCircle, RefreshCw, RotateCcw, ShieldCheck, ArrowUpRight, Server, CircleAlert, Box} from 'lucide-vue-next'

const emit=defineEmits(['updated'])
const data=ref(null),error=ref(''),loading=ref(false),changing=ref(''),which=ref('native'),filter=ref('all')
const fmt=x=>Number.isFinite(x)?(100*x).toFixed(2)+'%':'—'
const size=x=>(x/1048576).toFixed(2)
const name={native:'原生 CPU',fp32:'ONNX FP32',int8:'ONNX INT8',w16:'ONNX W16'}
const active=computed(()=>data.value?.active)
const byId=computed(()=>new Map((data.value?.items||[]).map(r=>[r.id,r])))
const serving=computed(()=>byId.value.get(active.value?.model))
const previous=computed(()=>data.value?.history.find(h=>h.id===active.value?.back))
const rows=computed(()=>data.value?.items.filter(r=>r.mode==='native'&&(filter.value==='all'||'R'+r.round===filter.value))||[])
const benchmark=computed(()=>data.value?.benchmark)
const cpu=computed(()=>benchmark.value?[...['native','fp32','int8'].map(k=>benchmark.value.models[k]),...(benchmark.value.supplement?[benchmark.value.supplement.profile]:[])]:[])
function reasons(values){
  const labels=new Set()
  for(const text of values){
    if(text.includes('字段 F1')||text.includes('准确率下降'))labels.add('字段 F1 未达更新要求')
    else if(text.includes('严重错误')||text.includes('单位错误'))labels.add('严重错误增加')
    else if(text.includes('P95'))labels.add('P95 超限')
    else labels.add(text)
  }
  return Array.from(labels).join('、')
}
const comparison=r=>r.mode==='w16'?benchmark.value.supplement.decision:benchmark.value.comparisons[r.mode]
const available=computed(()=>data.value?.items.filter(r=>r.admission.passed).length||0)
const maxCpu=computed(()=>Math.max(1,...cpu.value.map(r=>r.p95_ms)))
const timingKeys={det_ms:'检测',rec_ms:'OCR',parse_ms:'解析',transfer_ms:'内存传递',io_ms:'图片读取'}
const endpoint=async(route,body)=>{
  const res=await fetch('/api/'+route,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{})
  const x=await res.json().catch(()=>({}))
  if(!res.ok)throw Error(x.detail||'工作台未连接')
  return x
}
async function load(){
  loading.value=true
  try{data.value=await endpoint('models');error.value=''}
  catch(e){error.value=e.message}
  finally{loading.value=false}
}
async function deploy(key){
  if(changing.value||!active.value)return
  const original=active.value.id
  changing.value=key||'rollback';error.value=''
  let note=''
  try{
    const response=await endpoint(key?'deploy':'rollback',key?{model_id:key,expected_id:original}:{expected_id:original})
    note='当前部署已切换至 '+byId.value.get(response.model).title
  }catch(e){note=e.message}
  finally{
    await load()
    if(!error.value&&!note.startsWith('当前部署已切换至'))error.value=note
    changing.value=''
    emit('updated',note.startsWith('当前部署已切换至')?note:'')
  }
}
onMounted(load)
</script>
<template>
  <section class="releases">
    <div class="pagehead">
      <div><h1>模型部署</h1><p>使用独立验证结果检查准入。切换只影响新请求，历史快照随原版本保留。</p></div>
      <button class="secondary" :disabled="loading||!!changing" @click="load"><RefreshCw :class="{spin:loading}"/>刷新版本</button>
    </div>
    <div v-if="error" role="alert" class="warning"><CircleAlert/>{{error}}</div>
    <div v-if="!data&&!error" class="center"><LoaderCircle class="spin"/>正在核对版本</div>
    <template v-if="serving">
      <section class="running card">
        <div class="intro"><span><Server/>当前部署　{{serving.device.toUpperCase()}}</span>
          <h2>{{serving.title}}</h2><code>{{active.id}}</code>
        </div>
        <div class="score"><small>字段 F1</small><strong>{{fmt(serving.field_f1)}}</strong></div>
        <div class="score"><small>P95 时延</small><strong>{{Math.round(serving.p95_ms)}} <em>ms</em></strong></div>
        <div class="score"><small>双模型体积</small><strong>{{size(serving.bytes)}} <em>MiB</em></strong></div>
        <div class="roll">
          <button class="secondary" id="rollback" :disabled="!previous||!!changing" @click="deploy(null)"><RotateCcw/>回滚上一版</button>
          <small>{{previous?byId.get(previous.model)?.title:'暂无更早的部署'}}</small>
        </div>
      </section>
      <div v-if="changing" role="status" class="wait"><LoaderCircle class="spin"/>正在校验权重与预热，在途请求继续由原版本处理。</div>
      <div class="sections">
        <button v-for="[key,label,icon] in [['native','原生版本',Box],['cpu','轻量化对照',Cpu],['history','部署记录',History]]"
          :key="key" :data-section="key" :class="{on:key===which}" @click="which=key"><component :is="icon"/>{{label}}</button>
      </div>

      <section class="card content" v-if="which==='native'">
        <div class="cap"><div><h2>验证与准入</h2><p>30 张验证图 · {{available}} 个当前可切换版本（含轻量版）</p></div>
          <div class="tabs"><button v-for="r in ['all','R0','R1','R2','R3']" :key="r" :class="{on:r===filter}" @click="filter=r">{{r==='all'?'全部':r}}</button></div>
        </div>
        <div class="rule"><ShieldCheck/>常规更新须提高字段 F1，基准和单位错误不得增加，P95 最多增加 {{Math.round((data.limits.max_p95_ratio-1)*100)}}%。</div>
        <div class="scroll"><table class="native">
          <thead><tr><th>版本 / 模型编号</th><th>字段 F1</th><th>mAP@0.5</th><th>文字准确率</th><th>严重错误</th><th>P95</th><th>准入判断</th><th>操作</th></tr></thead>
          <tbody><tr v-for="r in rows" :key="r.id" :class="{best:r.id===active.model}" :data-key="r.id">
            <th>{{r.title}}<small><code>{{r.id.slice(0,12)}}</code></small></th>
            <td><b>{{fmt(r.field_f1)}}</b></td><td>{{fmt(r.map50)}}</td><td>{{fmt(r.text_accuracy)}}</td><td>{{r.serious}} 项</td><td>{{Math.round(r.p95_ms)}} ms</td>
            <td class="reason"><span v-if="r.id===active.model||r.admission.passed" class="pass"><Check/>{{r.id===active.model?'使用中':'通过'}}</span>
              <span v-else :title="r.admission.reasons.join('、')">{{reasons(r.admission.reasons)}}</span></td>
            <td><button v-if="r.admission.passed" class="primary" :disabled="!!changing" @click="deploy(r.id)">切换部署<ChevronRight/></button>
              <span v-else class="muted">—</span></td>
          </tr></tbody>
        </table></div>
        <p class="note">A 为分层随机组，B 为 AI 反馈组。R0 是两组共享的起点。严重错误按基准和单位错误的合计次数计算。</p>
      </section>

      <template v-else-if="which==='cpu'">
        <section class="card content">
          <div class="cap"><div><h2>同一父模型的 CPU 对照</h2><p>{{byId.get(benchmark.models.native.id)?.title}} · {{benchmark.cpu}} · 4 线程 · 批量 1</p></div></div>
          <div class="rule"><ShieldCheck/>每次预热 5 张，30 张验证图按正反顺序各测一次。精度按 30 张计，时延取 60 次测量。W16 为补充试验。</div>
          <div class="scroll"><table class="compact">
            <thead><tr><th>推理方案</th><th>字段 F1</th><th>文字准确率</th><th>严重错误</th><th>P50 / P95 (ms)</th><th>双模型体积</th><th>CPU 准入</th><th>操作</th></tr></thead>
            <tbody><tr v-for="r in cpu" :key="r.mode" :data-mode="r.mode" :class="{best:r.mode!=='native'&&r.id===active.model}">
              <th>{{name[r.mode]}} <small v-if="r.mode==='w16'">半精度权重，单精度计算</small></th>
              <td>{{fmt(r.field_f1)}}</td><td>{{fmt(r.text_accuracy)}}</td><td>{{r.serious}} 项</td>
              <td class="barcell">{{r.p50_ms.toFixed(1)}} / {{r.p95_ms.toFixed(1)}}<i><b :style="{width:100*r.p95_ms/maxCpu+'%'}"></b></i></td>
              <td>{{size(r.bytes)}} MiB<small v-if="comparison(r)">{{comparison(r).size_delta_pct<0?'节省 ':'增加 '}}{{Math.abs(comparison(r).size_delta_pct).toFixed(1)}}%</small></td>
              <td class="reason"><template v-if="!comparison(r)">同机参考</template>
                <span v-else-if="comparison(r).passed" class="pass"><Check/>通过</span>
                <span v-else>{{comparison(r).reasons.join('、')}}</span></td>
              <td><template v-if="comparison(r)">
                <button :disabled="!!changing" v-if="byId.get(r.id)?.admission.passed" @click="deploy(r.id)" class="primary">切换部署<ChevronRight/></button>
                <span v-else class="reason">{{r.id===active.model?'使用中':comparison(r).passed?byId.get(r.id)?.admission.reasons[0]:'已拒绝'}}</span>
              </template><span v-else>—</span></td>
            </tr></tbody>
          </table></div>
          <p class="note">仅比较同一 CPU 上的模型。时延含框筛选和进程通信，单列文件读取与输入准备。参考框 OCR 只用于评分。</p>
        </section>
        <section class="card content"><h2>分项时延与错误</h2><p>各环节分别取 P50，分位数不可相加。冷启动列为两次加载的平均耗时。</p>
          <div class="scroll"><table><thead><tr><th>推理方案</th><th v-for="v of timingKeys" :key="v">{{v}} (ms)</th><th>冷启动 (s)</th><th>小数点错误</th><th>单位错误</th></tr></thead>
          <tbody><tr v-for="r in cpu" :key="r.mode"><th>{{name[r.mode]}}</th>
            <td v-for="(v,k) in timingKeys" :key="k">{{r.latency[k].p50_ms.toFixed(2)}}</td>
            <td>{{(r.load_ms/1000).toFixed(2)}}</td><td>{{r.decimal}}</td><td>{{r.unit}}</td></tr></tbody>
          </table></div>
        </section>
      </template>

      <section v-else class="card content">
        <h2>版本切换记录</h2><p>每次回滚都生成新部署编号。点击记录查看模型和训练快照摘要。</p>
        <details v-for="h in [...data.history].reverse()" :key="h.id">
          <summary><span>{{h.created.slice(0,19).replace('T',' ')}}</span>
            <b>{{ ({initial:'初始部署',promote:'切换',rollback:'回滚'})[h.action] }} · {{byId.get(h.model).title}}</b><code>{{h.id}}</code></summary>
          <div class="records"><small>模型</small><code>{{h.model}}</code><small>训练数据</small><code>{{byId.get(h.model).dataset}}</code>
           <small>上一部署</small><code>{{h.previous||'—'}}</code><small>验证版本</small><code>{{byId.get(h.model).version}}</code>
           <small>模型记录摘要</small><code>{{h.model_digest}}</code>
           <small>检测权重</small><code>{{byId.get(h.model).weights.det}}</code>
           <small>识别权重</small><code>{{byId.get(h.model).weights.rec}}</code></div>
        </details>
      </section>
    </template>
  </section>
</template>

<style scoped>
.running{display:grid;grid-template-columns:1.6fr repeat(3,1fr) auto;align-items:center;gap:20px;padding:24px 28px;background:linear-gradient(105deg,#f3fcf7,#fff);font-variant-numeric:tabular-nums}
.intro span,.pass,.rule,.wait{display:flex;align-items:center;gap:7px;color:#00634e;font-size:13px}
.intro h2{font-size:20px;margin:5px 0}.intro code,.note,summary span,summary code{font-size:12px;color:var(--muted)}
.score{padding-left:24px;border-left:1px solid #dce9df}.score strong{display:block;font:650 27px/1.4 system-ui,sans-serif;letter-spacing:-.6px}.score em{font-size:13px;font-style:normal;color:#526a63}
.roll{display:grid;gap:6px;text-align:center}.roll button:disabled{cursor:default}
.sections,.tabs,.cap{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.sections{margin-top:24px;gap:4px}.sections button{padding:10px 17px;border-radius:9px;font-weight:550;color:var(--muted)}
.sections button.on{background:#115f50;color:white}.cap{justify-content:space-between;gap:15px}
.tabs{border:1px solid var(--border);padding:4px;border-radius:9px;gap:2px}.tabs button{padding:6px 12px;border-radius:6px;font-size:13px}
.tabs button.on,.tabs button:hover{color:#096957;background:#e3f2e9}
.rule,.wait{margin-top:15px;background:#f1f7f3;border-radius:9px;padding:11px 14px;color:#456b5d}
.content{padding:23px;margin-top:15px}.content p{color:var(--muted);font-size:13px;margin-top:7px}.content .note{margin-top:15px}
.scroll{overflow-x:auto}.scroll small{display:block;font-weight:400;margin-top:3px}td,th{padding:13px 11px}.scroll .reason{white-space:normal;max-width:252px;min-width:138px;color:#875020;font-size:12px}
.pass{font-weight:600}.pass svg{width:16px}td button.primary{padding:6px 10px;min-height:34px}
.barcell{min-width:137px}.barcell i{height:4px;background:#e4eee8;display:block;border-radius:10px;overflow:hidden;margin-top:5px}.barcell i b{display:block;height:100%;background:#399681}
details{border-top:1px solid var(--border);margin-top:12px}summary{display:flex;flex-wrap:wrap;gap:22px;justify-content:space-between;align-items:center;padding:17px 0 5px;cursor:pointer}
.records{padding:12px;border-radius:8px;background:#f6f9f7}
@media(max-width:960px){.running{grid-template-columns:repeat(3,1fr);gap:17px}.intro{grid-column:span 2}.roll{grid-row:1;grid-column:3}.score{padding:0;border:0}.roll small{white-space:normal}.content{padding:17px}.sections button{padding:9px 12px}}
@media(max-width:590px){.running{padding:17px;gap:15px 7px}.score strong{font-size:19px;letter-spacing:-.3px}.score em{font-size:10px}.intro h2{font-size:16px}.sections button{padding:9px 10px;font-size:12px;gap:4px}.roll button{font-size:12px;padding:6px}.roll small{font-size:10px}.content{padding:15px}.rule{align-items:flex-start}.cap h2{font-size:16px}.intro code{font-size:10px}.tabs button{padding:5px 9px}summary{gap:7px}.record{grid-template-columns:1fr}}
@media(max-width:700px){
  .compact,.native,.compact tbody,.native tbody{display:block;white-space:normal}
  .compact thead,.native thead{display:none}
  .compact tr,.native tr{display:grid;grid-template-columns:1fr 1fr;gap:9px;border:1px solid var(--border);border-radius:10px;padding:13px;margin-bottom:12px}
  .compact td,.compact th,.native td,.native th{display:block;padding:0;border:0;min-width:0}
  .compact th,.native th{grid-column:span 2;padding-bottom:7px;border-bottom:1px solid var(--border);font-size:14px}
  .compact td:before,.native td:before{display:block;font-size:11px;color:#627570}
  .compact td:nth-child(2):before,.native td:nth-child(2):before{content:'字段 F1'}
  .compact td:nth-child(3):before,.native td:nth-child(4):before{content:'文字准确率'}
  .compact td:nth-child(4):before,.native td:nth-child(5):before{content:'严重错误'}
  .compact td:nth-child(5):before{content:'P50 / P95 (ms)'}
  .compact td:nth-child(6):before{content:'双模型体积'}
  .native td:nth-child(3):before{content:'mAP@0.5'}
  .native td:nth-child(6):before{content:'P95'}
  .compact td:nth-child(7),.native td:nth-child(7){grid-column:span 2}
  .compact td:last-child,.native td:last-child{color:var(--muted);font-size:12px;grid-column:span 2}
  .compact td:last-child button,.native td:last-child button{width:100%}
  .barcell{min-width:0}.tabs button{min-width:36px}.records{grid-template-columns:1fr}
}
</style>
