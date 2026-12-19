<script setup>
import {computed,onMounted,ref} from 'vue'
import {ArrowRight,Clock3,Database,Download,ZoomIn,ArrowUpRight,Scale,Gauge} from 'lucide-vue-next'
import {conditionName} from './decisions.mjs'
import {pct,pp,verifiedStudy,scopeRows} from './verification.mjs'

const sources=import.meta.glob('../evidence/m8/{validation,groups,independent,controls,fallback,trace,exploration,fit}.json',{import:'default'})
const record=ref(null),error=ref(''),scope=ref('validation')
const rows=computed(()=>record.value?scopeRows(record.value,scope.value):null)
const external=computed(()=>scope.value==='external')
const human=computed(()=>record.value?.independent?.human)
const t=computed(()=>human.value?.timing)
const ctrl=computed(()=>record.value?.controls)
const exploration=computed(()=>record.value?.exploration)
const strategies={A:'随机',B:'反馈优先',C:'随机补位',D:'兼顾覆盖'}
function strategyMean(key,field){
  return [17,43,89].reduce((sum,s)=>sum+exploration.value.records[key+s][field],0)/3
}
const hardware=computed(()=>record.value?.fallback)
const measureLabels={baseline:'原版解析',quality:'先筛候选',deskew:'筛选与校斜',ordered:'筛选与全表配行',full:'筛选、校斜与配行'}
const scopeName={validation:'开发验证 · 30 款',external:'独立核验 · 4 款'}
const pctWidth=x=>({width:Math.max(0,Math.min(100,100*x))+'%'})
const duration=x=>Number.isFinite(x)?x.toFixed(2)+' 秒':'—'
const ms=x=>Number.isFinite(x)?x.toFixed(1)+' ms':'—'
const compare=computed(()=>{const r=rows.value
  return [
    ['正确含量',r.baseline.tp,r.full.tp],['错误放行',r.baseline.fp,r.full.fp],
    ['含量未输出',r.baseline.reference_fields-r.baseline.amount_emitted,r.full.reference_fields-r.full.amount_emitted],
    ['自动覆盖率',pct(r.baseline.coverage),pct(r.full.coverage)],
    ['正确 NRV%',r.baseline.nrv_correct,r.full.nrv_correct],['错误 NRV%',r.baseline.nrv_wrong,r.full.nrv_wrong],
    ['五项整表全对',r.baseline.tables_exact+' / '+r.baseline.images,r.full.tables_exact+' / '+r.full.images]
  ]
})
const performance=computed(()=>Object.entries({native_gpu:'原生 GPU',native_cpu:'原生 CPU',fp32:'ONNX FP32',w16:'ONNX W16'}).map(([key,title])=>({title,...hardware.value.runs[key].summary})))
function download(){
  const a=document.createElement('a')
  a.download='NutriLoop-M8-匿名汇总.json'
  a.href=URL.createObjectURL(new Blob([JSON.stringify(record.value,null,2)],{type:'application/json'}))
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}
onMounted(async()=>{
  try {
    const data=await Promise.all(Object.entries(sources).map(async([path,load])=>[path.split('/').pop().slice(0,-5),await load()]))
    record.value=verifiedStudy(Object.fromEntries(data))
  } catch(e){error.value=e.message}
})
</script>
<template>
<section class="verification">
  <div class="pagehead">
    <div><h1>整改验证</h1><p>主对照固定 R1-B17 的检测框与文字，比较同一张图的配行和读数结果。</p></div>
    <button class="secondary" v-if="record" @click="download"><Download/>导出核验数据</button>
  </div>
  <p v-if="error" class="warning">{{error}}</p>
  <p v-else-if="!record" class="muted">正在核对证据版本…</p>
  <template v-else>
    <div class="top">
      <div class="choice" role="group" aria-label="评估范围">
        <button v-for="(title,k) in scopeName" :key="k" :disabled="k==='external'&&!record.independent" :aria-pressed="scope===k" @click="scope=k">{{title}}</button>
      </div>
      <small><Database/>两个分区分开统计，均不计入原 40 款锁定测试。</small>
    </div>
    <div class="two">
      <article class="card overview">
        <div class="sectionline"><h2>含量字段 F1</h2><span class="delta" :class="{negative:rows.full.field_f1<rows.baseline.field_f1}">{{pp(100*(rows.full.field_f1-rows.baseline.field_f1))}} 个百分点</span></div>
        <div class="big">{{pct(rows.baseline.field_f1)}} <ArrowRight/> <strong>{{pct(rows.full.field_f1)}}</strong></div>
        <p v-if="external">双人独立复标，经第三人核准后评分。仅 {{rows.full.reference_fields}} 项，结论限于本批补拍商品。</p>
        <p v-else>按商品重抽的 95% 区间为 {{pp(record.groups.diagnostic.paired_delta_pp.field_f1.ci95[0])}} 至 {{pp(record.groups.diagnostic.paired_delta_pp.field_f1.ci95[1])}} 个百分点。未计入重新训练的波动。</p>
        <div class="metrics">
          <div class="numbers head"><span>共 {{rows.full.reference_fields}} 个字段</span><span>原版</span><span>新版</span></div>
          <div v-for="line in compare" :key="line[0]" class="numbers"><span>{{line[0]}}</span><span>{{line[1]}}</span><strong>{{line[2]}}</strong></div>
        </div>
        <p v-if="external&&rows.full.fp" class="risk">新版仍有 {{rows.full.fp}} 项错误放行，含 {{rows.full.decimal}} 项小数点数量级错误。请逐项核对原文。</p>
      </article>
      <article class="card">
        <div class="sectionline"><h2>不同拍摄条件下的表现</h2><div class="legend"><i></i>原版<i></i>新版</div></div>
        <p>按含量字段 F1 对比。{{external?'同一款可有多种拍摄条件，行数不能相加。':'每款只列入一种主要成像条件。'}}</p>
        <div class="strata">
          <div class="group" v-for="g in rows.groups" :key="g.tag">
            <div>{{conditionName[g.tag]||g.tag}} <small>{{g.full.images}} 款</small></div>
            <div><div v-for="m in ['baseline','full']" :key="m" class="bar"><i><em :style="pctWidth(g[m].field_f1)"/></i><b>{{pct(g[m].field_f1)}}</b></div></div>
          </div>
        </div>
        <div class="aux"><b>附加行另算</b><span>完整匹配 {{rows.extras.exact_rows}} / {{rows.extras.reference_rows}} 行</span></div>
        <p>名称、含量、实际印出的百分比与对应框均匹配才算正确。未配对的名称仍保留为候选。</p>
      </article>
    </div>
    <article class="card changes">
      <h2><ZoomIn/>原来对的保住了多少</h2>
      <p>逐商品、逐营养素比较。原本正确但变成待核对也计为退化，不能只看净增量。</p>
      <div class="scroll"><table><thead><tr><th>指标</th><th>持续正确</th><th>这次修复</th><th>这次退化</th><th>两版都未正确</th></tr></thead>
        <tbody><tr v-for="(name,k) in {amount:'含量',nrv:'NRV%'}" :key="k">
          <th>{{name}}</th><td v-for="field in ['retained','repaired','regressed','both_incorrect']" :key="field" :class="field">{{rows.changes[k][field]}}</td></tr></tbody>
      </table></div>
      <details v-if="!external"><summary>查看 5 组解析对照</summary>
        <div class="scroll"><table><thead><tr><th>处理方式</th><th>含量 F1</th><th>自动覆盖率</th><th>正确 NRV%</th><th>整表全对</th></tr></thead>
          <tbody><tr v-for="(name,k) in measureLabels" :key="k">
            <th>{{name}}</th><td>{{pct(record.validation.ablation[k].field_f1)}}</td><td>{{pct(record.validation.ablation[k].coverage)}}</td>
            <td>{{record.validation.ablation[k].nrv_correct}} / 150</td><td>{{record.validation.ablation[k].tables_exact}} / 30</td></tr></tbody>
        </table></div>
        <p>新版四种组合共用相同的候选筛选和格式处理。比较校斜或全表配行时，以“先筛候选”为起点。</p>
      </details>
    </article>
    <article v-if="human" class="card">
      <div class="sectionline"><h2><Clock3/>本机人工复测</h2><small>24 份已核准记录 · 3 名成员</small></div>
      <p>在 4 张公开图上同图交叉对照，每人做 2 张手工和 2 张预标注校正。计入 {{t.no_hints}} 张无建议图，失焦暂停。原 12 张实验见“标注对照”。</p>
      <div class="scroll"><table><thead><tr><th>条件</th><th>平均有效时间</th><th>漏框</th><th>数值类正确</th><th>整行关联正确</th></tr></thead>
        <tbody><tr v-for="(name,k) in {manual:'手工',assisted:'校正'}" :key="k">
          <th>{{name}}</th><td>{{duration(t[k].active_s)}}</td><td>{{t[k].missed}} / {{t[k].reference}}</td>
          <td>{{t[k].number_hits}} / {{t[k].numbers}}</td><td>{{t[k].linked}} / {{t[k].rows}}</td></tr></tbody>
      </table></div>
      <p>平均节省 {{pct(t.saved_fraction)}}，按图重抽的 95% 区间为 {{pct(t.paired_savings_interval[0])}} 至 {{pct(t.paired_savings_interval[1])}}。小样本波动较大。</p>
      <p>在另 4 款补拍图上，两份盲标的核心字段一致 {{human.external.agreement_fields}} / 20。数值类原文按基准、含量及百分比统计，一致 {{human.external.blind_agreement.number_hits}} / {{human.external.blind_agreement.numbers}}。</p>
    </article>
    <article v-if="ctrl" class="card">
      <h2><Scale/>复核工时与学习次数</h2>
      <p>回顾三轮已审核商品，在相同复核时间上限下重新裁切两组名单。每轮 {{ctrl.cost.cap_s}} 秒，九对名单最大实际差距 {{ctrl.cost.max_abs_gap_s.toFixed(2)}} 秒。工时不含 AI 粗审和初标。</p>
      <div class="scroll"><table><thead><tr><th>训练条件</th><th>随机组 F1</th><th>反馈组 F1</th><th>反馈减随机</th><th>95% 区间</th></tr></thead>
        <tbody><tr v-for="(name,k) in {original:'原预算 · 90 款',time:'按复核时间裁切',exposure:'90 款 · 补偿曝光次数'}" :key="k">
          <th>{{name}}</th><td>{{pct(ctrl.averages[k+'-A'].field_f1)}}</td><td>{{pct(ctrl.averages[k+'-B'].field_f1)}}</td>
          <td>{{pp(ctrl.differences[k+'_B_minus_A'].baseline.mean_pp)}}</td>
          <td>{{ctrl.differences[k+'_B_minus_A'].baseline.ci95.map(pp).join(' 至 ')}}</td>
        </tr></tbody>
      </table></div>
      <p>以上只比较原版解析，三个种子取平均，差值单位为百分点。按验证商品配对重抽，不能代表不同训练种子的全部波动。反馈来自原 AI 粗审。</p>
    </article>
    <article v-if="exploration" class="card">
      <h2><Database/>多选不同商品是否有帮助</h2>
      <p>每份名单均为 20 款，三种种子按商品去重。C、D 各保留 16 款反馈优先商品，另外 4 款来自同层的原随机名单。D 在补位时优先覆盖更多不同商品。</p>
      <div class="scroll"><table><thead><tr><th>策略</th><th>第 1 轮</th><th>第 2 轮</th><th>第 3 轮</th><th>原解析 F1</th><th>新版 F1</th></tr></thead>
        <tbody><tr v-for="(title,k) in strategies" :key="k">
          <th>{{k}} · {{title}}</th><td v-for="(n,i) in exploration.sizes" :key="i">{{n[k]}} 款</td>
          <td>{{pct(strategyMean(k,'field_f1'))}}</td><td>{{pct(strategyMean(k,'full_f1'))}}</td>
        </tr></tbody>
      </table></div>
      <p>原解析下 C−B 为 {{pp(exploration.deltas.C_minus_B.baseline.mean_pp)}} 个百分点，D−C 为 {{pp(exploration.deltas.D_minus_C.baseline.mean_pp)}} 个百分点。D 使用跨种子信息，各份名单相互关联。</p>
    </article>
    <article v-if="hardware" class="card">
      <h2><Gauge/>本机性能复测</h2>
      <p>计时从读图到完成新版解析。每种配置正逆序各 30 次，预热和首次请求单列。</p>
      <div class="scroll"><table><thead><tr><th>配置</th><th>模型体积</th><th>加载和首次识别</th><th>热 P95</th><th>新版 F1</th></tr></thead>
        <tbody><tr v-for="x in performance" :key="x.title"><th>{{x.title}}</th><td>{{(x.weight_bytes/1048576).toFixed(2)}} MiB</td><td>{{ms(x.cold_with_load_ms)}}</td><td>{{ms(x.full.p95_ms)}}</td><td>{{pct(x.full.field_f1)}}</td></tr></tbody>
      </table></div>
    </article>
    <article v-if="record.trace" class="card">
      <h2><ArrowUpRight/>真实回流记录</h2>
      <p>{{record.trace.feedback.length}} 款组员上报并人工核准的商品已进入子版本，训练图片从 {{record.trace.parent_images}} 增至 {{record.trace.child_stats.images}} 张。原解析验证 F1 由 {{pct(record.trace.field_f1_before)}} 变为 {{pct(record.trace.field_f1_after)}}。{{record.trace.gate.passed?'通过准入，记录时未发布。':'未通过准入，保留原部署。'}}</p>
      <p>按新版解析计算，F1 由 {{pct(record.trace.before.field_f1)}} 变为 {{pct(record.trace.after.field_f1)}}。NRV% 错误放行从 {{record.trace.before.nrv_wrong}} 项变为 {{record.trace.after.nrv_wrong}} 项。</p>
      <p v-if="record.fit" class="risk">仅复查 P07 训练图。原先被删除的 {{record.fit.removed}} 个框中，候选模型在相同位置再次检出 {{record.fit.after.raw_repeat}} 个，进入可编辑建议 {{record.fit.after.suggested_repeat}} 个。该图不计入验证、准入或独立核验。</p>
    </article>
    <p class="foot">核验对象为固定父模型 {{record.validation.model.slice(0,12)}}，解析版本 {{record.validation.parser}}。本页展示构建时的验证回执，实时状态以模型部署页为准。</p>
  </template>
</section>
</template>
<style scoped>
.verification{font-variant-numeric:tabular-nums;min-width:0;padding-bottom:20px}
.top,.sectionline,.verification h2,.top small,.big,.legend,.aux,.choice{display:flex;align-items:center;gap:8px}
.top,.sectionline,.aux{justify-content:space-between;flex-wrap:wrap}
.choice{background:#e5ebe7;gap:4px;padding:4px;border-radius:11px}
.choice button{font-size:14px;border-radius:8px;padding:9px 15px;font-weight:600;color:#526d64}
.choice button[aria-pressed=true]{background:white;color:var(--green);box-shadow:0 1px 4px #19382618}
.choice button:disabled{opacity:.45}
.verification small,.legend{color:var(--muted);font-size:13px}
.top svg{width:15px}.two{display:grid;grid-template-columns:1fr 1fr;gap:18px}
.verification article{margin-top:18px;min-width:0;padding:24px 25px}
.verification h2{font-size:18px;line-height:1.5}.verification article>p,.foot{font-size:14px;line-height:1.7;color:var(--muted);margin:9px 0 0}
.verification h2 svg{color:var(--green);width:20px}
.delta{font-size:13px;font-weight:600;color:#116552;background:#e5f5ef;padding:6px 11px;border-radius:7px}
.delta.negative{color:#94570a;background:#fff1dc}
.big{font-size:clamp(27px,2.2vw,36px);font-weight:550;letter-spacing:-1px;color:#6c817b;gap:15px;margin:18px 0 8px}
.big svg{width:25px;height:25px}.big strong,.numbers strong,.repaired,.aux b{color:var(--green)}.regressed{color:#9b5b0e}
.metrics{margin-top:16px}.numbers{display:grid;grid-template-columns:1.7fr 1fr 1fr;padding:8px 2px;border-top:1px solid #e5ece7;font-size:14px}
.numbers>*:not(:first-child){text-align:right}.numbers.head{font-size:13px;color:var(--muted);border:none}
.legend i{display:inline-block;height:9px;width:9px;background:#a6b9b4;border-radius:50%}.legend i:last-of-type{background:#13836f;margin-left:9px}
.strata{margin:20px 0;display:flex;flex-direction:column;gap:13px}
.group{display:grid;grid-template-columns:112px 1fr;align-items:center;font-size:14px;font-weight:600}
.group small{display:block;font-weight:400;margin-top:3px;font-size:12px}
.bar{display:grid;grid-template-columns:1fr 67px;align-items:center;height:18px}
.bar i,.bar em{display:block;height:7px;background:#eff4f1;border-radius:4px}.bar em{background:#a6b9b4}
.bar:last-child em{background:#13836f}.bar b{text-align:right;font-size:12px;font-weight:600}.bar:first-child b{color:#69807b}
.aux{background:#f0f7f4;border-radius:8px;padding:10px 13px;font-size:14px}
.scroll{overflow-x:auto;padding:1px 0}.verification table{width:100%;border-collapse:collapse;white-space:nowrap;margin:15px 0 2px}
.verification th,.verification td{text-align:right;font-size:14px;padding:11px 14px;border-bottom:1px solid #e0e9e5}
.verification th:first-child{text-align:left}.verification th{font-weight:550}
.verification thead th{font-size:13px;color:#516a64;background:#f0f6f3}
.verification summary{cursor:pointer;color:var(--green);font-weight:600;margin-top:16px;font-size:14px}
.verification article>p.risk{color:#864607;background:#fff3df;border-radius:7px;padding:8px 10px;font-size:13px}
.verification .legend{padding:0;border:0;min-height:0}
@media print{.verification button,.mast,.v2banner{display:none}.verification article{break-inside:avoid}.verification .scroll{overflow:visible}.verification table{white-space:normal}}
.verification details p{font-size:13px;margin-top:9px;line-height:1.65;color:var(--muted)}.foot{font-size:12px}
@media(max-width:900px){.two{display:block}.verification article{padding:18px}.verification .top small{font-size:12px}}
@media(max-width:530px){.verification article{padding:15px}.choice button{font-size:13px;padding:9px 10px}.big{font-size:27px;gap:12px}.group{grid-template-columns:93px 1fr}.verification th,.verification td{padding:9px;font-size:13px}.verification h2{font-size:16px}.verification small,.verification article>p{font-size:13px}.verification .delta{padding:5px 6px;font-size:12px}}
</style>
