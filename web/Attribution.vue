<script setup>
import {computed,ref} from 'vue'
import {ArrowRight,Download,RotateCcw} from 'lucide-vue-next'
import {asPP,explain,isPrimary,validateStudy} from './attribution.mjs'

const props=defineProps({record:{type:Object,required:true},supplement:Object})
const split=ref('held'), parser=ref('full'), round=ref('R3'), arm=ref('C')
const data=ref(null), error=ref('')
try{ data.value=validateStudy(props.record) }catch(e){ error.value=e.message }
const sets={held:'内部留出 · 24 款',validation:'开发验证 · 30 款'}
const methods={A:'分层随机',B:'错误优先',C:'训练相关错误优先'}
const stages={R1:'R1 · 50 张',R2:'R2 · 70 张',R3:'R3 · 90 张',fixed:'90 张 · 固定步数'}
const codes={T:'整表漏检',H:'基准',M:'名称缺失',R:'含量或配行',V:'数值',S:'数量级',U:'单位',O:'比较符'}
const current=computed(()=>data.value.sets[split.value][parser.value])
const metrics=computed(()=>current.value.metrics)
const primary=computed(()=>isPrimary(split.value,parser.value,round.value,arm.value))
const key=computed(()=>round.value+arm.value)
const effect=computed(()=>current.value.paired[key.value].vs_random)
const changes=computed(()=>current.value.paired[key.value].difference)
const span=computed(()=>Math.max(1,...effect.value.per_seed_pp.map(Math.abs)))
const pct=x=>(x*100).toFixed(2)+'%'
const ci=range=>range.map(asPP).join(' 至 ')
const count=group=>Object.values(group).reduce((x,y)=>x+y,0)
const useful=counts=>(counts.det||0)+(counts.ocr||0)+(counts.both||0)
const reset=()=>{split.value='held';parser.value='full';arm.value='C';round.value='R3'}
function download(){
  const url=URL.createObjectURL(new Blob([JSON.stringify(data.value,null,2)],{type:'application/json'}))
  const a=document.createElement('a')
  a.href=url;a.download='NutriLoop-M9-summary.json';a.click()
  setTimeout(()=>URL.revokeObjectURL(url),1000)
}
</script>

<template>
<section class="study9">
  <p v-if="error" role="alert">{{error}}</p>
  <template v-else>
    <div class="titleRow">
      <div><h1>相同标注预算下，选样能多提高多少？</h1>
        <p>三组都从 30 款起步，每轮增加 20 款。每次配对同时匹配图数、分层、标注框数、可读文字数与更新步数。</p>
      </div>
      <button class="aux" @click="download"><Download/>导出汇总</button>
    </div>
    <div class="filters">
      <div class="switch" role="group" aria-label="评估分区">
        <button v-for="(title,k) in sets" :key="k" :aria-pressed="split===k" @click="split=k">{{title}}</button>
      </div>
      <div class="switch" role="group" aria-label="解析方式">
        <button v-for="(title,k) in {full:'完整解析',baseline:'原解析'}" :key="k" :aria-pressed="parser===k" @click="parser=k">{{title}}</button>
      </div>
      <button class="reset" :disabled="primary" @click="reset"><RotateCcw/>回到主对照</button>
    </div>
    <div class="comparison">
      <article class="panel main">
        <div class="row top"><strong>{{primary?'预定主对照':'补充诊断'}}</strong><span>{{sets[split]}}</span></div>
        <div class="switch small" role="group" aria-label="比较策略">
          <button v-for="a in ['C','B']" :key="a" :aria-pressed="arm===a" @click="arm=a">{{a}} 组对 A 组</button>
        </div>
        <div class="effect" data-test="delta">{{asPP(effect.mean_pp)}}<small>个百分点</small></div>
        <p class="purpose">{{arm}} {{methods[arm]}} 减去 A 分层随机，按五个种子配对平均。</p>
        <div class="pair">
          <span>A　{{pct(metrics[round+'A'].f1)}}</span><ArrowRight/><span>{{arm}}　{{pct(metrics[key].f1)}}</span>
        </div>
        <p>商品配对 95% 区间为 {{ci(effect.ci95)}} 个百分点。{{explain(effect,arm)}}</p>
        <div class="switch stage" role="group" aria-label="评估轮次">
          <button v-for="(title,k) in stages" :key="k" :aria-pressed="round===k" @click="round=k">{{title}}</button>
        </div>
      </article>
      <article class="panel">
        <h2>各随机种子的字段 F1 差值</h2>
        <p>左侧为随机组领先，右侧为 {{arm}} 组领先。单位为百分点。</p>
        <div class="seed" v-for="(seed,i) in data.seeds" :key="seed">
          <code>{{seed}}</code>
          <div class="track"><span :class="{left:effect.per_seed_pp[i]<0}"
            :style="{width:Math.abs(effect.per_seed_pp[i])/span*49+'%'}"></span></div>
          <b>{{asPP(effect.per_seed_pp[i])}}</b>
        </div>
        <p>同时对商品和种子重抽，95% 区间为 {{ci(effect.seed_product_ci95)}} 个百分点。只有五个种子，这项结果用于检查结论对种子的敏感性。</p>
      </article>
    </div>
    <p class="boundary" role="note">{{split==='held'?'留出的 24 款不参与本轮选样或训练，来自旧实验已核准的候选池。':'30 款开发验证商品曾用于优化解析器，成绩只作诊断。'}} 两个分区均独立于原 40 款锁定测试。训练信号来自历史人工复核回放，无法推断真实用户回流的长期效果。</p>
    <article class="panel block">
      <h2>把新增数据的变化与同轮策略差异分开</h2>
      <p>共享 R0 字段 F1 为 {{pct(metrics.R0.f1)}}。表内分别列出各组的 F1、{{arm}} 组相对 R0 的累计变化和相对 A 组的同轮差值。</p>
      <div class="scroller stageTable" tabindex="0">
        <table><thead><tr><th>训练条件</th><th>A 分层随机</th><th>B 错误优先</th><th>C 训练相关</th><th>{{arm}} − R0</th><th>{{arm}} − A</th></tr></thead>
          <tbody><tr v-for="(title,k) in stages" :class="{active:k===round}" :key="k">
            <th><button @click="round=k">{{title}}</button></th>
            <td v-for="a in ['A','B','C']" :key="a" :data-label="a+' 组 F1'">{{pct(metrics[k+a].f1)}}</td>
            <td :data-label="arm+' − R0'">{{asPP(current.paired[k+arm].vs_start.mean_pp)}}</td>
            <td :data-label="arm+' − A'">{{asPP(current.paired[k+arm].vs_random.mean_pp)}}</td>
          </tr></tbody>
        </table>
      </div>
      <p>R1 至 R3 保持接近冷启动的单图及单裁剪平均曝光。固定步数行复用 R3 完整名单，检测 540 步、识别 120 步。切换解析方式时使用相同的预测框和文字。</p>
    </article>
    <div class="comparison lower">
      <article class="panel">
        <h2>哪些错误改善了，哪些又出现了？</h2>
        <p>{{stages[round]}}，从 A 组换到 {{arm}} 组。五个种子共 {{data.products[split]*25}} 次字段判断，同一商品会重复计入。</p>
        <div class="cause totals"><strong>错误类型</strong><span>修复 {{count(changes.fixed)}} 项</span><span>退化 {{count(changes.lost)}} 项</span></div>
        <div v-for="(text,code) in codes" :key="code" class="cause">
          <span>{{text}}</span><span>{{changes.fixed[code]||0}}</span><span>{{changes.lost[code]||0}}</span>
        </div>
        <p>两组都正确 {{changes.kept}} 项，两组都未命中 {{changes.still_wrong}} 项。错项数与 F1 的分母不同。</p>
      </article>
      <article class="panel">
        <h2>三组使用的标注量是否相当？</h2>
        <p>每组累计 15 份名单、300 次商品引用。下表按名单分摊历史成本，同一商品跨种子可重复出现。</p>
        <div class="scroller" tabindex="0"><table><thead><tr><th>分组</th><th>标注框</th><th>文字</th><th>复核分钟</th><th>与 A 重合</th></tr></thead>
          <tbody><tr v-for="(v,k) in data.budgets" :key="k">
            <th>{{k}}</th><td>{{v.boxes}}</td><td>{{v.texts}}</td><td>{{(v.ms/60000).toFixed(2)}}</td><td>{{k==='A'?'—':v.shared_with_a}}</td>
          </tr></tbody></table></div>
        <p>{{arm}} 与 A 每次配对的复核时间相对差最大为 {{data.budgets[arm].max_cost_gap_pct.toFixed(2)}}%。按 {{arm}} 组上轮模型的同一批预测，{{arm}} 组入选图有 {{useful(data.budgets[arm].evidence)}} 项含量错误伴随检测或文字差异，随机名单有 {{useful(data.budgets[arm].random_evidence)}} 项。</p>
        <p>每轮合并五个种子的入选商品并去重，A 组分别覆盖 {{data.budgets.A.products.join('、')}} 款，{{arm}} 组覆盖 {{data.budgets[arm].products.join('、')}} 款。</p>
        <p>C 组每轮保留 4 个随机名额。仅参考值错误，以及换成人工框和原文仍未解决的配行问题，不提高训练优先级。</p>
      </article>
    </div>
    <article v-if="supplement" class="panel extra9">
      <div class="titleRow">
        <h2>另看 {{supplement.included}} 款未入组的公开商品</h2>
        <span>补充核验 · AI 目视参考</span>
      </div>
      <p>按预定顺序查看 {{supplement.positions}} 款，符合条件的 {{supplement.included}} 款没有用于本项目训练。数字与公开 OCR 不完全一致的 {{supplement.repeat}} 款再次目视核对，尚无独立人工复核。这批商品与旧数据来自同一图库，不能代表真实用户反馈。</p>
      <div class="extraRows">
        <section v-for="(label,k) in {full:'完整解析',baseline:'原解析'}" :key="k">
          <strong>{{label}} · 等曝光 R3</strong>
          <div class="extraF1">
            <div v-for="group in ['R0','R3A','R3B','R3C']" :key="group">
              <small>{{group==='R0'?'起点':group.slice(-1)+' 组'}}</small>
              <b>{{pct(supplement.summary[k].metrics[group].f1)}}</b>
            </div>
          </div>
          <p>C 减 A 为 {{asPP(supplement.summary[k]['C-A'].mean_pp)}} 个百分点，商品配对 95% 区间为 {{ci(supplement.summary[k]['C-A'].ci95)}} 个百分点。</p>
        </section>
      </div>
    </article>
    <footer>主对照固定为内部留出、完整解析、R3 等曝光的 C 减 A。其余结果只作诊断。按商品配对重抽 10,000 次，模型共 {{data.models}} 套，其中复用 {{data.reused}} 套。未据此切换部署。</footer>
  </template>
</section>
</template>

<style scoped>
.study9{--ink:#103c33;--tone:#116750;--line:#d8e4df;--muted:#4d635e;--mint:#e6f3eb;color:var(--ink);font-variant-numeric:tabular-nums;line-height:1.55;padding:18px 0 30px;text-align:left}
.study9 *{box-sizing:border-box}.study9 h1,.study9 h2{margin:0;color:var(--ink);letter-spacing:-.02em}
.study9 h1{font-size:clamp(23px,2.3vw,30px)}.study9 h2{font-size:18px;font-weight:650}
.study9 p,.study9 footer{margin:9px 0 0;color:var(--muted);font-size:14px;line-height:1.75}
.study9 footer{font-size:13px;margin-top:20px;padding-top:16px;border-top:1px solid var(--line)}
.row,.titleRow,.filters,.switch,.pair,.study9 button{display:flex;align-items:center;gap:9px;flex-wrap:wrap}
.row,.titleRow{justify-content:space-between}.filters{margin:22px 0 15px}.filters .reset{margin-left:auto}
.study9 button{color:var(--ink);font:inherit;cursor:pointer;font-size:14px;padding:8px 13px;background:transparent;border:none;line-height:1.4;border-radius:7px}
.study9 button:hover{background:#d6ece3}.study9 button:disabled{opacity:.55;cursor:default}.study9 .aux{background:white;border:1px solid var(--line)}
.study9 button:focus-visible{outline:3px solid #eaa652;outline-offset:2px}.study9 svg{height:16px;width:16px}
.switch{gap:3px;border:1px solid var(--line);background:#fff;border-radius:10px;padding:3px;width:fit-content}
.switch button[aria-pressed=true]{background:var(--tone);color:white}.switch.stage{margin-top:16px}.stage button{font-size:13px;padding:7px}
.comparison{display:grid;grid-template-columns:1.07fr 1fr;gap:16px}.panel{min-width:0;background:white;border:1px solid var(--line);border-radius:16px;padding:22px}
.main{background:#103e35;color:#fff;border-color:#103e35}.main p,.main .top span{color:#d5ebe2}
.main .top{font-size:13px}.main .top strong{color:#b8efd0}.small{margin-top:16px;background:#235447;border-color:#42766a}
.small button,.stage button{color:#e8fff0}.small button[aria-pressed=true],.stage button[aria-pressed=true]{background:#d0f4dd;color:#103e35}
.small button:hover,.stage button:hover{background:#387863}.stage{background:#235447;border-color:#42766a}
.effect{font-size:clamp(42px,5vw,58px);font-weight:680;letter-spacing:-1px;line-height:1.14;margin-top:12px}
.effect small{font-weight:500;font-size:15px;margin-left:9px;letter-spacing:0}.pair{margin-top:12px;font-weight:600;gap:14px}
.purpose{font-size:13px!important}.seed{display:grid;grid-template-columns:36px auto 64px;align-items:center;font-size:15px;gap:12px;height:38px}
.seed:nth-of-type(1){margin-top:16px}.seed b{text-align:right}.track{position:relative;height:14px;border-radius:4px;background:#f1f5f2}
.track:after{content:"";position:absolute;left:50%;top:-5px;bottom:-5px;width:1px;background:#90a79e}
.track span{position:absolute;left:50%;inset-block:0;background:#16866b;border-radius:0 4px 4px 0}
.track span.left{left:auto;right:50%;background:#bc6633;border-radius:4px 0 0 4px}
.study9 .boundary{background:#e9f1ed;color:#34594d;padding:13px 17px;margin:16px 0;border-radius:10px;font-size:13px}
.scroller{overflow-x:auto;margin-top:13px}.study9 table{width:100%;white-space:nowrap;border-collapse:collapse;font-size:14px}
.study9 th,.study9 td{text-align:right;padding:10px 8px;border-bottom:1px solid var(--line)}
.study9 th:first-child{text-align:left}.study9 th button{padding:2px 0;color:var(--tone)}.study9 thead th{font-size:13px;background:#f3f7f5}
.study9 tr.active{background:var(--mint)}.lower{margin-top:16px}.cause.totals{margin:16px 0 7px;background:#eef5f0;padding:10px;border-radius:8px;font-weight:650}
.cause{display:grid;grid-template-columns:1.3fr 1fr 1fr;gap:8px;padding:6px 10px;font-size:13px;border-bottom:1px solid #ebf0ee}
.cause span:not(:first-child){text-align:right}
.extra9{margin-top:16px}.extra9 .titleRow span{font-size:13px;padding:4px 10px;color:#80410a;background:#fcf1da;border-radius:6px}
.extraRows{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin-top:15px}
.extraRows section{padding:15px;border-radius:10px;background:#f4f8f6}
.extraF1{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));margin-top:10px}
.extraF1 b,.extraF1 small{display:block}.extraF1 small{color:var(--muted)}
@media(max-width:780px){.extraRows{grid-template-columns:1fr}.extraRows section{padding:12px}.extraF1{font-size:14px}}
@media(max-width:370px){.extraF1{font-size:12px}}
@media(max-width:730px){
  .stageTable table,.stageTable tbody{display:block}
  .stageTable thead{display:none}
  .stageTable tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));margin:10px 0;border:1px solid var(--line);border-radius:10px}
  .stageTable th{grid-column:1/-1}
  .stageTable th,.stageTable td{padding:7px 10px;text-align:left;border:0}
  .stageTable td:before{display:block;content:attr(data-label);color:var(--muted);font-size:12px}
  .stageTable td:nth-child(n+5){font-weight:600}
}
@media(max-width:450px){
  .lower .scroller table,.lower .scroller table th{font-size:12px}
  .lower .scroller table th,.lower .scroller table td{padding:9px 3px}
  .cause{padding-inline:4px;grid-template-columns:1.2fr 1fr 1fr}
}
@media(max-width:900px){.comparison{grid-template-columns:1fr}.study9 .filters .reset{margin-left:0}.panel{padding:18px}}
@media(max-width:530px){.panel{padding:16px 14px}.study9 button{padding:8px 9px}.stage{display:grid;grid-template-columns:1fr 1fr;width:100%}.stage button{justify-content:center;padding:8px 2px}.study9 .filters button{font-size:13px}.seed{gap:6px}.study9 p{font-size:13px}.filters{margin-top:14px}.study9 h1{font-size:21px}.study9 h2{font-size:17px}}
</style>
