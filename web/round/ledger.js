"use strict";
const $=id=>document.getElementById(id);
const {report,models,rounds,note,replays}=JSON.parse($("bundle").textContent);
const p=x=>(x*100).toFixed(2)+"%";
const signed=(x,d=2)=>(x>0?"+":"")+x.toFixed(d);
const pp=x=>signed(x*100);
const mean=xs=>xs.reduce((s,n)=>s+n,0)/xs.length;
const sub=(n)=>n===0?"R0":"R"+n;
const seeds=["17","43","89"];
const metrics={field_f1:"字段 F1",map50:"mAP@0.5",text_accuracy:"文本准确率",automatic_coverage:"自动覆盖率",nrv_accuracy:"NRV% 准确率",table_accuracy:"整表全对率",cer:"字符错误率",p50_ms:"P50 时延",p95_ms:"P95 时延"};
const errors={table_missing:"未检出整表",basis:"计量基准",unit:"单位",name_missing:"缺营养素名",amount_or_row:"缺量或行匹配",decimal_scale:"小数点量级",value:"数值",operator:"比较符",nrv_only:"仅 NRV% 错"};
const strata={clear:"清晰",dim:"暗光",geometry:"弯曲及倾斜",glare:"反光",small:"小字"};
const color={R0:"#52645e",A:"#486ab0",B:"#00765a"};
const maybe=(x,f)=>x==null?"—":f(x);
const esc=s=>String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const trend=(x,txt=pp(x))=>`<b class="${x>0?"up":x<0?"down":""}">${txt}</b>`;
const short=h=>esc(h).slice(0,12);
const sum=o=>Object.values(o).reduce((n,k)=>n+k,0);
let n=rounds.length,mode="B",metric="field_f1",seed="all";
const chosen=()=>seed==="all"?seeds:[seed];
const avg=fn=>mean(chosen().map(fn));
const group=(k,a)=>models.filter(c=>c.round===k&&(!k||c.strategy===a)&&chosen().includes(String(c.seed)));
const score=(k,a,m="field_f1")=>mean(group(k,a).map(c=>c.metrics[m]));
const ratio=(x)=>seed==="all"?x.toFixed(1):String(x);
const range2=(lo,hi)=>"["+pp(lo)+", "+pp(hi)+"]";
const names=c=>c.round?`R${c.round} · ${c.strategy} · ${c.seed}`:"R0 · "+c.seed;
function table(id,head,body){
  $(id).innerHTML="<thead><tr>"+head.map(x=>"<th scope='col'>"+x+"</th>").join("")+"</tr></thead><tbody>"+
  body.map(row=>"<tr>"+row.map(v=>"<td>"+v+"</td>").join("")+"</tr>").join("")+"</tbody>";
}
function metricFmt(m,v){return m.endsWith("_ms")?v.toFixed(0)+" ms":p(v);}
function point(x,y,a,title,r=5){
  const detail="<title>"+esc(title)+"</title>";
  return a==="A"?`<rect x="${x-r}" y="${y-r}" width="${2*r}" height="${2*r}" fill="${color[a]}" stroke="white" stroke-width="1.4">${detail}</rect>`:
    `<circle cx="${x}" cy="${y}" r="${r}" fill="${color[a]}" stroke="white" stroke-width="1.4">${detail}</circle>`;
}
function svg(target,w,h,label,content){
  $(target).innerHTML=`<svg class="chart" role="img" viewBox="0 0 ${w} ${h}" aria-label="${esc(label)}">${content}</svg>`;
}
function curve(){
  const ms=metric.endsWith("_ms"), narrow=window.innerWidth<650;
  const w=narrow?345:690,h=narrow?214:258,left=ms?65:54,right=w-28,bot=h-43,top=21;
  const pts=Array.from({length:rounds.length+1},(_,k)=>[score(k,"A",metric),score(k,"B",metric)]);
  const number=ms?1:100;
  const vals=pts.flat().map(v=>v*number);
  const step=Math.max(ms?10:1,Math.ceil((Math.max(...vals)-Math.min(...vals))/(ms?30:3))*(ms?10:1));
  const lo=Math.max(0,Math.floor(Math.min(...vals)/step)*step-step);
  const hi=ms?Math.ceil(Math.max(...vals)/step)*step+step:Math.min(100,Math.ceil(Math.max(...vals)/step)*step+step);
  const x=k=>left+(right-left)*k/3,y=v=>bot-(bot-top)*(v-lo)/(hi-lo);
  let elements="";
  for(let tick=lo;tick<=hi;tick+=step){
    elements+=`<path class="grid" d="M${left} ${y(tick)}H${right}"/><text class="axis" text-anchor="end" x="${left-8}" y="${y(tick)+4}">${tick}${ms?"":"%"}</text>`;
  }
  for(let k=0;k<=3;k++){
    elements+=`<text x="${x(k)}" y="${bot+19}" text-anchor="middle" fill="${k>rounds.length?"#9aaca2":"#263e37"}">R${k}</text><text x="${x(k)}" y="${bot+36}" text-anchor="middle" class="axis">${30+20*k} 张</text>`;
  }
  for(const [i,a] of ["A","B"].entries()){
    const path=pts.map((v,k)=>[x(k),y(number*v[i])].join(",")).join(" ");
    elements+=`<polyline points="${path}" fill="none" stroke="${color[a]}" stroke-width="2.7" stroke-linejoin="round" ${i===0?'stroke-dasharray="7 4"':""}/>`;
  }
  pts.forEach((v,k)=>{
    const series=k?["A","B"]:["R0"];
    series.forEach((a,i)=>{
      const label=metricFmt(metric,v[i]),high=!k||v[i]>v[1-i]||(v[0]===v[1]&&i===0);
      const py=y(number*v[i]), dy=high?-11:18;
      elements+=point(x(k),py,a,"R"+k+" "+a+"  "+label,k?5:5.6);
      // Keep the baseline label entirely on the chart side of the y-axis.
      const anchor=k===0?"start":"middle";
      elements+=`<text text-anchor="${anchor}" x="${x(k)}" y="${py+dy}" font-weight="600" fill="${color[a]}">${label}</text>`;
    });
  });
  svg("curve",w,h,metrics[metric]+" 随训练集规模的变化，数值见下表",elements);
}

function trendTable(){
  const r=[["R0 共享","30",metricFmt(metric,score(0,"A",metric)),"—","—","—","—"]];
  const ms=metric.endsWith("_ms"),good=ms||metric==="cer"?-1:1;
  const gain=(x)=>trend(good*x,ms?signed(x,1)+" ms":pp(x));
  for(const t of rounds){
    const a=score(t.round,"A",metric),b=score(t.round,"B",metric);
    r.push(["R"+t.round,t.images,metricFmt(metric,a),metricFmt(metric,b),gain(b-a),
          gain(a-score(t.round-1,"A",metric)),gain(b-score(t.round-1,"B",metric))]);
  }
  const unit=ms?"ms":"百分点";
  table("history",["轮次","每组图片","A 随机或基线","B 反馈","B − A（"+unit+"）","A 环比","B 环比"],r);
  if(!n){
    $("paired").innerHTML="<h3>基线字段 F1</h3><strong>"+p(score(0,"A"))+"</strong><p>正在等待首轮完整验证。</p>";
  }else{
    const t=rounds[n-1],v=t.comparison;
    $("paired").innerHTML=`<h3>R${n} · 字段 F1 配对差</h3>
      <strong>${trend(v.delta)} <small style="font-size:13px">个百分点</small></strong>
      <p>三种子平均 B − A<br>95% 区间 ${range2(...v.interval)}<br>按 30 款商品配对重抽 5,000 次</p>
      <div class="steps">${seeds.map(k=>`<div><span>种子 ${k}</span>${trend(t.paired_delta[k])}</div>`).join("")}</div>`;
  }
}
function bar(text,cls,value,display,detail){
  return `<div class="metric-pair"><div class="barHeader"><span class="${cls}">${text}</span><span><b class="${cls}">${display}</b> <span class="muted">${detail}</span></span></div>
        <div class="bar ${cls}"><i style="width:${Math.min(100,value)}%"></i></div></div>`;
}
function scatter(){
  const pts=["A","B"].flatMap(a=>group(n,a));
  const lo=Math.floor(Math.min(...pts.map(r=>r.metrics.p95_ms))/20)*20-20,hi=Math.ceil(Math.max(...pts.map(r=>r.metrics.p95_ms))/20)*20+20;
  const bottom=Math.floor(Math.min(...pts.map(r=>r.metrics.field_f1*100)))-2,top=Math.min(100,Math.ceil(Math.max(...pts.map(r=>r.metrics.field_f1*100)))+2);
  const x=v=>52+(v-lo)*352/(hi-lo),y=v=>193-(v-bottom)*162/(top-bottom);
  let items="";
  for(let i=0;i<=4;i++){
    const t=lo+(hi-lo)*i/4,z=bottom+(top-bottom)*i/4;
    items+=`<path class="grid" d="M52 ${y(z)}H404"/><text class="axis" x="45" y="${y(z)+4}" text-anchor="end">${z.toFixed(1)}%</text>
        <text class="axis" x="${x(t)}" y="213" text-anchor="middle">${t.toFixed(0)}</text>`;
  }
  items+='<text class="axis" x="410" y="234" text-anchor="end">P95 · ms</text>';
  const used=[];
  pts.forEach(c=>{
    const px=x(c.metrics.p95_ms),py=y(100*c.metrics.field_f1);
    items+=point(px,py,c.strategy,names(c)+"  "+p(c.metrics.field_f1)+" / "+c.metrics.p95_ms.toFixed(1)+" ms",5.2);
    const delta=[-11,20,-27,35].find(v=>py+v>10&&py+v<199&&!used.some(([xx,yy])=>Math.abs(px-xx)<32&&Math.abs(py+v-yy)<14));
    if(delta!=null){
      used.push([px,py+delta]);
      items+=`<text x="${px}" y="${py+delta}" fill="${color[c.strategy]}" text-anchor="middle">${c.strategy}${c.seed}</text>`;
    }
  });
  svg("scatter",435,238,"字段 F1 和 P95 时延的对照，单模型数值在版本表",items);
}
function samples(t){
  const s=t.selection,info=t.review;
  $("sampleTitle").textContent="R"+n+" 入选样本 · 累计每组 "+t.images+" 张";
  $("sampleCaption").textContent=`40 张候选，120 份预测。六份名单合并为 ${info.approved} 张，01 改动 ${info.revised} 张。`;
  $("quotas").innerHTML=Object.entries(s.quotas).map(([k,v])=>`<span>${strata[k]} <b>${v} 张</b></span>`).join("");
  const rows=chosen().map(k=>{
    const a=t.by_seed[k].A,b=t.by_seed[k].B,d=s.seeds[k];
    return [k,d.overlap+" / 20",d.random_fills,a.affected+" / "+b.affected,
      a.boxes_added+" / "+b.boxes_added,a.readable_added+" / "+b.readable_added,
      (a.corrected_seconds/60).toFixed(1)+" / "+(b.corrected_seconds/60).toFixed(1),trend(t.paired_delta[k])];
  });
  table("pairTable",["种子","两组重合","B 随机补位","估计错项 A / B","新增框 A / B","可读文字 A / B","复核分钟 A / B","F1 差（百分点）"],rows);
  $("cost").textContent=`本轮 01 实际复核 ${(info.review_seconds/60).toFixed(1)} 分钟。组内按入选图分摊，同一张图可用于多份名单，实际总工时只计算一次。复核时间不包含 AI 粗审。`;
  const groups={basis:"计量基准",unit:"单位",row:"错行",missing:"漏项",text:"误读",none:"未发现异常"};
  $("frequency").textContent=(seed==="all"?"三种子平均入选张数，显示到一位小数。":"种子 "+seed+" 的入选张数。")+"每张图只计优先级最高的一类粗审问题。色条表示占 20 张的比例。";
  table("category",["策略",...Object.values(groups)],["A","B"].map(a=>[
    a==="A"?"A 分层随机":"B 反馈优先",
    ...Object.keys(groups).map(type=>{
      const count=avg(k=>t.by_seed[k][a].sample_errors[type]||0);
      return `<span class="meter ${a.toLowerCase()}" style="--portion:${count*5}%">${ratio(count)}</span>`;
    })]));
  $("difficulty").innerHTML=["A","B"].map(a=>{
    let d=f=>avg(k=>t.difficulty[k][a][f]);
    return bar(a==="A"?"A 分层随机":"B 反馈优先",a.toLowerCase(),d("confirmed_affected"),ratio(d("confirmed_affected"))+" / 100","估计 "+ratio(d("estimated_affected")));
  }).join("")+`<p>${seed==="all"?"三种子均值":"种子 "+seed}，B 相对 A 每 20 张多出的实际错项为 <b>${signed(avg(k=>t.difficulty[k].B.confirmed_affected-t.difficulty[k].A.confirmed_affected),1)}</b> 项。</p>`;
  scatter();
}
function explain(t){
  const pair=mode==="AB",arm=mode==="A"?"A":"B";
  const before=pair?"同轮 A 组":sub(n-1)+(n===1?" 基线":" "+arm+" 组");
  $("errorTitle").textContent=`R${n} ${arm} 组对比${before}，每个种子同图匹配 150 个字段。${seed==="all"?"统计为三种子均值。":"当前为种子 "+seed+"。"}`;
  const event=(s,v)=>pair?t.direct[s][v?"resolved":"regressed"]:t.by_seed[s][arm][v?"resolved":"regressions"];
  const counts=Object.keys(errors).map(e=>[errors[e],avg(s=>event(s,true)[e]||0),avg(s=>event(s,false)[e]||0)]).filter(([_,a,b])=>a||b);
  const limit=Math.max(1,...counts.flatMap(x=>x.slice(1)));
  const bars=(value,cls)=>`<div class="bar ${cls}"><i style="width:${100*value/limit}%"></i></div><b class="${cls}">${ratio(value)}</b>`;
  $("errorBars").innerHTML='<div class="errRow alt"><span>错误类型</span><span>由错变对</span><span>由对变错</span></div>'+
    (counts.map(([label,x,y])=>`<div class="errRow"><span>${label}</span>${bars(x,"up")}${bars(y,"down")}</div>`).join("")||"<p>未观察到正确状态的变化。</p>");
  const pos=avg(s=>sum(event(s,true))),neg=avg(s=>sum(event(s,false)));
  const delta=score(n,arm)-score(pair?n:n-1,pair?"A":arm);
  const eff=avg(s=>t.by_seed[s][arm].f1_pp_per_review_hour);
  $("errorNote").innerHTML=`<h3>正确字段数的净变化</h3><strong>${trend(pos-neg,signed(pos-neg,1))} <small style="font-size:14px">项</small></strong>
    <p>${ratio(pos)} 项改善，${ratio(neg)} 项退化。<br>字段 F1 变化 ${pp(delta)} 个百分点。</p>
    ${pair?"<p>两组数据量相同，图片构成与复核成本可能不同。</p>":`<p>每新增一图 ${signed(delta*5,3)} 个百分点，按各种子计算后平均每复核小时 ${signed(eff)} 个百分点。</p>`}`;
  const diagnostic=["A","B"].map(a=>{
    const val=f=>mean(group(n,a).map(f));
    return [a==="A"?"A 分层随机":"B 反馈优先",p(val(c=>c.manual_text_f1)),p(val(c=>c.manual_box_ocr_f1)),p(val(c=>c.full_path_f1)),
      p(val(c=>c.metrics.nrv_accuracy)),p(val(c=>c.metrics.automatic_coverage)),ratio(val(c=>c.serious))];
  });
  table("diagnose",["策略","人工框与原文 F1","人工框与 OCR F1","全自动 F1","NRV% 准确率","自动覆盖率","基准及单位错误"],diagnostic);
}

function showCard(id){
  const c=models.find(row=>row.model===id);
  if(!c){$("details").hidden=true;return;}
  $("details").hidden=false;
  const fields=[["模型版本",c.model],["数据集版本",c.dataset],["父数据集版本",c.parent],
    ["训练配置 SHA-256",c.config],["代码提交",c.source.commit],["代码归档 SHA-256",c.source.sha256],
    ["检测权重",c.weights.det.sha256],["识别权重",c.weights.rec.sha256],["字典 SHA-256",c.dictionary],
    ["验证版本",c.validation],["验证预测摘要",c.predictions_sha256]];
  $("details").innerHTML=`<b>${names(c)}</b> · YOLO11n ${c.weights.det.steps} 步 + PP-OCRv5 mobile ${c.weights.rec.steps} 步
    <p>公开图 ${c.training.images} 张，检测框 ${c.training.boxes} 个，可读文字 ${c.training.readable_texts} 个。模型体积为两份推理权重之和。</p>`+
  fields.map(([key,x])=>`<div class="detailsRow"><span>${key}</span><code>${esc(x||"—")}</code></div>`).join("");
  for(const b of $("models").querySelectorAll("[data-id]")){
    b.closest("tr").classList.toggle("current",b.dataset.id===id);
    b.setAttribute("aria-pressed",String(b.dataset.id===id));
  }
}
function cards(){
  const scope=$("scope").value;
  const view=models.filter(c=>(scope==="all"||c.strategy===scope)&&chosen().includes(String(c.seed)));
  const columns=replays?["重放 P50 / P95 (ms)"]:[];
  $("replayNote").hidden=!replays;
  table("models",["模型","样本","字段 F1","mAP@0.5","文本准确率","P50 / P95 (ms)",...columns,"体积 (MiB)","数据版本","模型版本"],
    view.map(c=>[names(c),c.training.images,p(c.metrics.field_f1),p(c.metrics.map50),p(c.metrics.text_accuracy),
       c.metrics.p50_ms.toFixed(0)+" / "+c.metrics.p95_ms.toFixed(0),
       ...(replays?[replays[c.model].p50_ms.toFixed(0)+" / "+replays[c.model].p95_ms.toFixed(0)]:[]),
       (c.metrics.weights_bytes/1048576).toFixed(2),
       "<code>"+short(c.dataset)+"</code>",`<button type="button" class="link" data-id="${esc(c.model)}" aria-label="查看 ${names(c)} 版本">${short(c.model)}</button>`]));
  for(const b of $("models").querySelectorAll("button"))b.onclick=()=>showCard(b.dataset.id);
  showCard(view.at(-1)?.model);
}
function render(){
  $("pending").hidden=n>0;
  $("roundInfo").hidden=!n;
  $("rounds").innerHTML=rounds.map(t=>`<button data-n="${t.round}" aria-pressed="${t.round===n}" class="${n===t.round?"on":""}">R${t.round} · ${t.images} 张</button>`).join("");
  for(const b of $("rounds").querySelectorAll("button"))b.onclick=()=>{n=+b.dataset.n;render();};
  for(const b of $("contrast").querySelectorAll("button")){
    b.classList.toggle("on",mode===b.dataset.d);
    b.setAttribute("aria-pressed",String(mode===b.dataset.d));
    b.onclick=()=>{mode=b.dataset.d;render();};
  }
  curve();trendTable();cards();
  if(n){samples(rounds[n-1]);explain(rounds[n-1]);}
}
$("metric").innerHTML=Object.entries(metrics).map(([key,label])=>`<option value="${key}">${label}</option>`).join("");
$("status").textContent=report.completed?"三轮已核验":"进度预览 · "+report.rounds+" / 3 轮";
$("conclusion").textContent=note;
$("metric").onchange=e=>{metric=e.target.value;curve();trendTable();};
$("seed").onchange=e=>{seed=e.target.value;render();};
$("scope").onchange=cards;
$("print").onclick=()=>window.print();
const stats=[
  ["已核验配对",report.pairs+" / 9","组","种子 17、43、89"],
  ["双模型版本",report.models,"套","包含 3 套共享基线"],
  ["已核验并集",report.approved_unique,"张","已验收轮次内去重"],
  ["实际人工复核",(report.review_seconds/60).toFixed(1),"分钟","按并集计算，排除 AI 粗审"]];
$("facts").innerHTML=stats.map(([title,v,u,label])=>`<div><div class="factlabel">${title}</div><div class="stat">${v}<i>${u}</i></div><p>${label}</p></div>`).join("");
$("scopeNote").textContent="分区 "+report.split.slice(0,12)+"　·　验证集 "+report.validation.slice(0,12)+"　·　训练代码 "+report.training_code.slice(0,12);
window.addEventListener("resize",curve);
render();
