// Shared by the Vue workbench and the network-free evidence viewer. All numbers come from one record.
export function mountLedger(root, data, service=null) {
  const {summary:s, diagnostics:diag, reproduction:rep, decision, review}=data
  const P=s.profiles, G=s.groups, primary=s.primary
  const all=Object.values(P)
  const workers=all.filter(r=>r.device==="gpu")
  const devices=["native","fp32","int8","w16"].map(k=>P["M-CPU-"+k])
  const fmt=(x,n=2)=>Number.isFinite(x)?x.toFixed(n):"—"
  const pct=x=>fmt(x*100)+"%"
  const delta=(x,n=2)=>(x>0?"+":"")+fmt(x,n)
  const ms=x=>fmt(x,1)+" ms"
  const size=x=>fmt(x/1048576)+" MiB"
  const sum=m=>Object.values(m||{}).reduce((a,b)=>a+b,0)
  const number=n=>n.toLocaleString("zh-CN")
  const esc=v=>String(v).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]))
  const badge=(t,c="")=>`<span class="m6-badge ${c}">${esc(t)}</span>`
  const heading=(title,note)=>`<div><h2>${title}</h2><p class="m6-note">${note}</p></div>`
  const tone=x=>x<0?"loss":x>0?"gain":""
  const mark=x=>`<b class="${tone(x)}">${delta(x)}</b>`
  const table=(columns,items,code="")=>`<div class="m6-scroll" tabindex="0"><table class="${code}"><thead><tr>${columns.map(col=>`<th>${col}</th>`).join("")}</tr></thead><tbody>${items.map(([c,...vals])=>`<tr class="${c}">${vals.map((v,i)=>`<td data-col="${esc(columns[i])}">${v}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`
  const modeNames={native:"原生 CPU",fp32:"ONNX FP32",int8:"静态 INT8",w16:"ONNX W16"}
  const errNames={basis:"计量基准",amount_or_row:"含量或行匹配",name_missing:"名称缺失",table_missing:"整表漏检",unit:"单位",decimal_scale:"小数点量级",value:"其他数值",operator:"比较符"}
  const coarseNames={basis:"基准",unit:"单位",decimal:"小数点",missing_table:"整表",missing:"漏项",row:"行列",text:"转写",box:"框",other:"其他",none:"未发现错误"}
  const fieldNames={energy:"能量",protein:"蛋白质",fat:"脂肪",carbohydrate:"碳水化合物",sodium:"钠"}
  const regionNames={table:"整表",basis:"计量基准",name:"名称",amount:"含量",reference_pct:"NRV%"}
  const paired=s.paired
  const models=(n,a)=>G[n?"R"+n+"-"+a:"R0"]
  const groupTag=r=>r.round?"R"+r.round+" · "+(r.arm==="A"?"随机":"反馈"):"R0 · 共享"
  const display=r=>r.device==="gpu"?r.label:modeNames[r.mode]
  const attr=r=>r.device==="gpu"?"GPU · "+r.label:"CPU · "+r.mode.toUpperCase()
  const tabs=[["evolution","等预算对照"],["errors","误差归因"],["cost","精度与时延"],["replay","历史重放"]]
  const footerLinks=[["ledger.csv","全部模型"],["paired.csv","九组配对"],["groups.csv","轮次均值"],["errors.csv","错误明细"],["field-counts.csv","逐图计数"],["timings.csv","逐图时延"]]
  const selected=new Map([["seed","avg"],["round","3"],["metric","field_f1"]])
  const group=(name,items)=>`<div class="m6-choice" data-control="${name}">${items.map(([k,t])=>`<button type="button" data-value="${k}" aria-pressed="${selected.get(name)===k}">${t}</button>`).join("")}</div>`
  const headingBtn=`<svg width="17" height="17" viewBox="0 0 20 20" aria-hidden="true"><path d="M10 2v10m-4-4 4 4 4-4M3 12v4a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-4" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" fill="none"/></svg>`
  const labelChart=[[0,"R0","30 张"],[1,"R1","50 张"],[2,"R2","70 张"],[3,"R3","90 张"]]
  const verdict=({feedback:"本次对照支持反馈优先选样",random:"本次对照支持分层随机补样",uncertain:"两种选样策略的差异尚不确定"})[primary.interpretation]
  const range=stat=>`[${delta(stat.interval[0]*100)}, ${delta(stat.interval[1]*100)}]`
  const favorable=primary.by_seed.filter(x=>x>1e-12).length
  const unfavorable=primary.by_seed.filter(x=>x< -1e-12).length
  const statusText=primary.interval[0]<=0&&primary.interval[1]>=0?"配对区间包含零":"配对区间未跨零"
  const sub=`第三轮每组均用 90 张训练图。反馈组在 ${favorable} 个种子上领先，${unfavorable} 个种子上落后。${statusText}。`
  const kpi=(title,v,info="",c="")=>`<div class="m6-kpi ${c}"><span>${title}</span><strong>${v}</strong><small>${info}</small></div>`
  const lead=`<div class="m6-lead">
      <div class="m6-decision"><span>R3 主对照　/　端到端字段 F1</span><h2>${verdict}</h2><p>${sub}</p></div>
      <div class="m6-kpis">
      ${kpi("A · 分层随机",pct(G["R3-A"].field_f1),"三种子均值","m6-a")}
      ${kpi("B · 反馈优先",pct(G["R3-B"].field_f1),"三种子均值","m6-b")}
      ${kpi("B − A · 百分点",delta(primary.delta*100)+' <em>pp</em>',"95% 区间 "+range(primary),"m6-diff")}</div>
    </div>`
  root.innerHTML=`<div class="m6-root">
    <div class="m6-top"><div><div class="m6-title"><h1>进化账本</h1>${badge("已封存 · 锁定测试")}</div>
    <p>40 款商品 · 200 个核心字段 · 21 套历史模型 · 9 组同种子配对</p></div>
    <div class="m6-actions"><details class="m6-files"><summary>${headingBtn}数据表</summary><div>${footerLinks.map(([f,l])=>`<a download="${f}" href="${service?service.download(f):f}">${l}<small>CSV</small></a>`).join("")}</div></details>
    <button type="button" class="m6-cta" data-jump="replay">${service?"重放历史模型":"核对历史版本"} <span>↗</span></button></div></div>
    ${lead}
    <div class="m6-tabs" role="group" aria-label="进化账本视图">${tabs.map(([id,v])=>`<button type="button" data-view="${id}">${v}</button>`).join("")}</div>
    ${tabs.map(([k])=>`<section class="m6-view" data-panel="${k}" hidden></section>`).join("")}
    <div class="m6-end"><span>训练、调参与发布选择均在封存前完成。统计单位为独立商品。</span><span>封存编号 <code title="${s.seal}">${s.seal.slice(0,16)}…</code></span></div>
  </div>`
  const $=selector=>root.querySelector(selector)
  const $$=selector=>Array.from(root.querySelectorAll(selector))
  const panel=id=>$('[data-panel="'+id+'"]')
  const selectView=id=>{
    $$("[data-panel]").forEach(el=>el.hidden=el.dataset.panel!==id)
    $$("[data-view]").forEach(el=>el.setAttribute("aria-pressed",el.dataset.view===id))
  }
  const seriesColors={A:"#486dbe",B:"#008165"}
  const legend=`<div class="m6-legend"><span><i class="m6-dot a"></i>A 分层随机</span><span><i class="m6-dot b"></i>B 反馈优先</span></div>`
  panel("evolution").innerHTML=`<div class="m6-grid">
    <div class="m6-box"><div class="m6-cap">${heading("三轮迭代走势","纵轴为精度，横轴为每套模型的累计训练图数")}
    ${group("seed",[["avg","均值"],["17","17"],["43","43"],["89","89"]])}</div>
    <div class="m6-cap m6-subhead">${legend}${group("metric",[["field_f1","字段 F1"],["map50","mAP@0.5"],["text_accuracy","文本准确率"]])}</div>
    <div id="m6-line" aria-live="polite"></div></div>
    <div class="m6-box"><div class="m6-cap">${heading("反馈选样和随机补样相差多少","同轮 B − A，单位为字段 F1 百分点")}</div>
    <div id="m6-ci"></div><p class="m6-note">横线为 5,000 次商品配对重抽得到的 95% 区间，圆点为三种子平均差。区间跨零时，现有样本不能确定差异方向。</p></div></div>
    <div class="m6-box"><div class="m6-cap">${heading("同预算逐轮对照","两组共享 R0。每轮新增 20 款，分别从统一初始权重微调 540 个检测步与 120 个识别步。")}</div>
    <div id="m6-trend-table"></div>
    <p class="m6-note">反馈来自 AI 逐图粗审，入选并集由 01 人工确认。单位工时只统计实际复核时间，AI 粗审用时缺失。重叠图片在两组分别计入，不能把组间时长相加当作实际总人时。</p></div>
    <div class="m6-box"><div class="m6-cap">${heading("九组配对原始差值","按轮次和种子配对。每行的两组从同一批 40 款候选里分别选 20 款。")}</div>
    ${table(["轮次","种子","A 字段 F1","B 字段 F1","差值 pp","B 多命中","B 少命中","选图重合","复核分钟 A / B"],
        paired.map(q=>[q.round===3?"m6-tint":"","R"+q.round,q.seed,pct(P[q.a].field_f1),pct(P[q.b].field_f1),mark(q.delta_pp),
        sum(q.resolved),sum(q.regressed),q.overlap+" / 20",fmt(q.a_review_s/60,1)+" / "+fmt(q.b_review_s/60,1)]))}
    <p class="m6-note">B 多命中和少命中按相同商品、相同营养素比较。F1 也受错误输出数影响，所以命中数之差不能直接等同于 F1 差值。</p></div>`

  function renderLine(){
    const choice=selected.get("seed"), metric=selected.get("metric")
    const entry=(n,a)=>choice==="avg"?models(n,a):P[models(n,a).names.find(k=>P[k].seed===Number(choice))]
    const series=["A","B"].map(a=>labelChart.map(([n])=>100*entry(n,a)[metric]))
    const all=series.flat()
    const extent=Math.max(...all)-Math.min(...all)
    const unit=extent<1?.5:extent<3?1:extent<6?2:extent<12?4:5
    const low=Math.max(0,Math.floor((Math.min(...all)-unit*.4)/unit)*unit)
    const high=Math.min(100,Math.max(low+unit*3,Math.ceil((Math.max(...all)+unit*.4)/unit)*unit))
    const x=i=>65+174*i
    const y=v=>22+(high-v)/(high-low)*186
    const grid=Array.from({length:Math.round((high-low)/unit)+1},(_,i)=>{
      const v=low+i*unit
      return `<line x1="64" x2="604" y1="${y(v)}" y2="${y(v)}" stroke="#dee7e4" stroke-dasharray="${i?"4 4":"0"}"/>
      <text x="51" y="${y(v)+5}" text-anchor="end">${v}%</text>`
    }).join("")
    const lines=series.map((values,i)=>{
      const arm=i?"B":"A", color=seriesColors[arm]
      return `<polyline points="${values.map((v,j)=>x(j)+","+y(v)).join(" ")}" stroke="${color}" stroke-width="3.3" stroke-linecap="round" stroke-linejoin="round" fill="none"/>
        ${values.map((v,j)=>{
          const info=arm+" · R"+j+" · "+fmt(v)+"%"
          return `<g><title>${info}</title>${i?`<circle cx="${x(j)}" cy="${y(v)}" r="5.5" fill="${color}" stroke="white" stroke-width="2"/>`:`<rect x="${x(j)-5}" y="${y(v)-5}" width="10" height="10" rx="2" fill="white" stroke="${color}" stroke-width="2.6"/>`}</g>`
        }).join("")}`
    }).join("")
    const ticks=labelChart.map(([i,t,l])=>`<text text-anchor="middle" x="${x(i)}" y="233">${t}</text><text class="m6-small" text-anchor="middle" x="${x(i)}" y="251">${l}</text>`).join("")
    $("#m6-line").innerHTML=`<svg class="m6-plot" viewBox="0 0 636 266" role="img" aria-label="三轮精度折线图，详细数值见表格">${grid}${lines}${ticks}</svg>
    <div class="m6-values">${series.map((a,i)=>`<div><b style="color:${i?seriesColors.B:seriesColors.A}">${i?"B":"A"}</b>${a.map(v=>`<span>${fmt(v)}%</span>`).join("")}</div>`).join("")}</div>`
    const rows=[]
    for(let n=0;n<=3;n++)for(const a of n?["A","B"]:["A"]){
      const g=models(n,a),r=entry(n,a)
      const time=n?choice==="avg"?g.mean_review_seconds:r.increment.review_seconds:0
      rows.push([n===3?"m6-tint":"",groupTag(g),g.images,pct(r.field_f1),n?mark(r.delta_f1_pp):"—",pct(r.map50),pct(r.text_accuracy),
          pct(r.table_accuracy),pct(r.coverage),n?fmt(time/60,2):"—",n?delta(r.gain_pp_per_image,3):"—",n?delta(r.gain_pp_per_review_hour,1):"—"])
    }
    $("#m6-trend-table").innerHTML=table(["轮次","训练图","字段 F1","环比 pp","mAP@0.5","文本准确率","整表全对","覆盖率","复核分钟","pp / 张","pp / 小时"],rows)
  }
  function forest(){
    const all=Object.entries(s.comparisons)
    const cap=Math.max(1,Math.ceil(Math.max(...all.flatMap(([,c])=>c.interval.map(x=>100*Math.abs(x))))))
    const x=v=>50+v*5000/cap
    $("#m6-ci").innerHTML=`<div class="m6-ci">${all.map(([key,c])=>`<div>
      <div class="m6-cap"><b>${key} ${key==="R3"?badge("主对照"):""}</b><span>${mark(100*c.delta)} &nbsp; <small>${range(c)}</small></span></div>
      <div class="m6-interval"><i style="left:${x(c.interval[0])}%;width:${x(c.interval[1])-x(c.interval[0])}%"></i><b style="left:${x(c.delta)}%"></b></div>
      </div>`).join("")}</div>
      <div class="m6-ends"><span>−${cap}　随机组较高</span><span>0</span><span>反馈组较高　+${cap}</span></div>`
  }
  renderLine()
  forest()

  panel("errors").innerHTML=`<div class="m6-caption"><div><h2>每轮改对了哪些字段</h2>
      <p class="m6-note">同组相邻轮次，逐商品核对五项核心字段。每组三个种子共 600 次字段判断。</p></div>
      ${group("round",[["1","R1"],["2","R2"],["3","R3"]])}</div><div id="m6-error-detail"></div>`

  function renderErrors(){
    const n=Number(selected.get("round")),a=models(n,"A"),b=models(n,"B")
    const arms=[a,b],before=n===1?"共享 R0":"同组 R"+(n-1)
    const transition=(g,i)=>{
      const fixes=sum(g.resolved),losses=sum(g.regressed)
      const source=Object.entries(g.added_error_images).sort((a,b)=>b[1]-a[1]).map(([k,v])=>
        `<span>${coarseNames[k]||esc(k)} <b>${fmt(v/3,1)}</b></span>`).join("")
      return `<div class="m6-box"><div class="m6-cap"><h2 class="${i?"m6-b":"m6-a"}">${groupTag(g)}</h2>${badge("相对 "+before)}</div>
        <div class="m6-shifts">${kpi("由错转对",fixes,"个字段","gain") + kpi("由对转错",losses,"个字段","loss") + kpi("F1 环比",delta(g.delta_f1_pp),"个百分点",tone(g.delta_f1_pp))}</div>
        <p>本轮每个种子新增 20 张图，复核后确认平均有 <b>${fmt((300-(g.confirmed_fields.correct||0))/3,1)} / 100</b> 项预测出错，包含仅 NRV% 错误的字段。</p>
        <h3>新增图片的主要问题 · 平均张数</h3>
        <div class="m6-tags">${source}</div></div>`
    }
    const types=Object.keys(errNames).filter(k=>arms.some(g=>g.errors[k]||g.resolved[k]||g.regressed[k]))
      .sort((x,y)=>(a.errors[y]||0)+(b.errors[y]||0)-(a.errors[x]||0)-(b.errors[x]||0))
    const largest=Math.max(...types.flatMap(k=>arms.map(g=>g.errors[k]||0)),1)
    const mini=(v,i)=>`<span class="m6-mini"><i style="--length:${100*v/largest}%;--bar:${i?seriesColors.B:seriesColors.A}"></i><b>${v}</b></span>`
    const top=(g,field)=>Object.entries(g[field]).filter(([,v])=>v>0).sort((a,b)=>b[1]-a[1]).slice(0,2).map(([k,v])=>errNames[k]+" "+v+" 项").join("、")||"无"
    const movement=arms.map((g,i)=>`<div><strong>${i?"B 反馈":"A 随机"}</strong><p>主要修复为${top(g,"resolved")}。主要退化为${top(g,"regressed")}。</p></div>`).join("")
    const nutrientRows=Object.entries(fieldNames).map(([k,v])=>{
      const hits=arms.map(g=>g.names.reduce((a,t)=>a+diag[t].nutrient_hits[k],0))
      return ["",v,...hits.map(h=>h+" / 120"),delta(hits[1]-hits[0],0)]
    })
    const title=`<h2>R${n} · 锁定测试错误分布</h2>`
    $("#m6-error-detail").innerHTML=`<div class="m6-grid balanced">${arms.map(transition).join("")}</div>
      <div class="m6-box"><div class="m6-cap">${title}${legend}</div>
      ${table(["错误类型","A 错项","B 错项","A 修复 / 退化","B 修复 / 退化","错项 B − A"],types.map(k=>["",errNames[k],
            ...arms.map((g,i)=>mini(g.errors[k]||0,i)),...arms.map(g=>(g.resolved[k]||0)+" / "+(g.regressed[k]||0)),
            (b.errors[k]||0)-(a.errors[k]||0)]))}
      <div class="m6-explain">${movement}</div>
      <p class="m6-note">各错项按主要原因互斥计数。只计算正确与错误之间的转换，错误类型互换仍算未修复。含量未匹配归入“含量或行匹配”，保留原分类器计数供核对。</p></div>
      <div class="m6-grid balanced"><div class="m6-box">${heading("五项字段命中数","每个营养素的分母是 40 款商品 × 3 个种子。")}
      ${table(["营养素","A 命中","B 命中","净差 B − A"],nutrientRows)}</div>
      <div class="m6-box">${heading("三条解析路径","保持同一个解析器，观察定位与 OCR 误差。")}
      ${table(["输入来源","A 字段 F1","B 字段 F1"],[["人工框、人工文字","manual_text_f1"],["人工框、模型文字","manual_ocr_f1"],["模型框、模型文字","field_f1"]].map(([l,k])=>["",l,pct(a[k]),pct(b[k])]))}
      <p>反馈组使用人工框时，字段 F1 比全自动路径高 ${fmt((b.manual_ocr_f1-b.field_f1)*100)} 个百分点。框定位、裁剪和行匹配都会影响此差值。</p></div></div>
      <div class="m6-box">${heading("本轮复核与选样成本","按每个种子的入选名单计时。跨种子或跨策略复用一张图时只实际复核一次。")}
      ${table(["种子","重合图","A 新框","B 新框","A 新文字","B 新文字","A 复核分钟","B 复核分钟"],paired.filter(q=>q.round===n).map(q=>{
        const x=P[q.a].increment,y=P[q.b].increment
        return ["",q.seed,q.overlap,x.boxes,y.boxes,x.readable,y.readable,fmt(q.a_review_s/60),fmt(q.b_review_s/60)]
      }))}
      <p class="m6-note">本轮六份选样名单并集 ${review.union_sizes[n-1]} 张。三轮实际复核 ${review.approved} 张，用时 ${fmt(review.review_seconds/60,1)} 分钟。选中的训练图全部来自公开数据，没有加入自检图或线上回流。</p></div>`
  }
  renderErrors()

  // The scatter is a descriptive display of the sealed series, never a selector for deployment.
  function scatter(){
    const minF=Math.floor(Math.min(...workers.map(r=>r.field_f1))*100)-1
    const maxF=Math.ceil(Math.max(...workers.map(r=>r.field_f1))*100)+1
    const minT=Math.max(0,Math.floor(Math.min(...workers.map(r=>r.p95_ms))/50)*50-20)
    const maxT=Math.ceil(Math.max(...workers.map(r=>r.p95_ms))/50)*50+20
    const x=v=>65+(v-minT)/(maxT-minT)*526
    const y=v=>25+(maxF-v)/(maxF-minF)*206
    const grid=Array.from({length:5},(_,i)=>{
      const v=minF+(maxF-minF)*i/4,u=minT+(maxT-minT)*i/4
      return `<line x1="65" x2="591" y1="${y(v)}" y2="${y(v)}" stroke="#e0e8e4"/><text x="53" y="${y(v)+5}" text-anchor="end">${fmt(v,1)}%</text><text x="${x(u)}" y="254" text-anchor="middle">${fmt(u,0)}</text>`
    }).join("")
    return `<svg class="m6-plot" viewBox="0 0 635 288" role="img" aria-label="每个点代表一个原生 GPU 版本，横轴为 P95，纵轴为字段 F1">
      ${grid}${workers.map(r=>`<circle data-run-point="${r.name}" tabindex="0" role="button" aria-label="${r.label}，字段 F1 ${pct(r.field_f1)}，P95 ${ms(r.p95_ms)}" stroke="${r.model===decision.active_model?"#0f3936":"white"}" stroke-width="${r.model===decision.active_model?3:1.4}" r="6.8" cx="${x(r.p95_ms)}" cy="${y(r.field_f1*100)}" fill="${seriesColors[r.strategy]||"#77858f"}" fill-opacity=".88">
      <title>${r.label} · ${ms(r.p95_ms)} · ${pct(r.field_f1)}</title></circle>`).join("")}
      <text x="325" y="282" text-anchor="middle">GPU P95（ms）</text></svg>`
  }
  const live=workers.find(r=>r.model===decision.active_model)
  const measure=diag[live.name].metrics
  const diffBox=`<div class="m6-box">${heading("已选发布版 · "+display(live),"上线决定在 M5 仅依据开发验证集作出。")}
     <div class="m6-shifts">${kpi("字段 F1",pct(live.field_f1),"锁定测试") + kpi("mAP@0.5",pct(live.map50),"五类均值") + kpi("文字准确率",pct(live.text_accuracy),"人工框")}</div>
     ${table(["类别","参考框","AP@0.5"],Object.entries(regionNames).map(([k,l])=>["",l,diag[live.name].targets[k],pct(measure.ap50[k])]))}
     <p class="m6-note">可读文字 ${measure.text.correct} / ${measure.text.cells} 个整串匹配，CER 为 ${pct(live.cer)}。整表全对 ${measure.tables_exact} / 40，自动输出覆盖率 ${pct(live.coverage)}。</p></div>`
  panel("cost").innerHTML=`<div class="m6-grid"><div class="m6-box">
     <div class="m6-cap">${heading("原生版本 · 精度与时延","一个点代表一套双模型。左上角对应较高字段 F1、较短 P95。")}</div>
     <div class="m6-cap m6-subhead">${legend}<small>灰点为共享基线，描边为发布版本</small></div>
     ${scatter()}<p class="m6-note">点选散点可核对模型版本、时延和指标。描边标记 M5 的发布决定。</p><div id="m6-dot-info" aria-live="polite"></div></div>${diffBox}</div>
     <div class="m6-box"><div class="m6-cap">${heading("同一父版本的 CPU 对照","固定 4 线程、批量 1。每次预热 5 张，正逆序合计测时 80 次。对照起点为原生 CPU。")}</div>
     ${table(["方案","字段 F1","mAP@0.5","文本准确率","体积","体积变化","P50","P95","P95 变化","M5 决策"],devices.map((r,i)=>[
        r.mode==="w16"?"m6-tint":"",display(r),pct(r.field_f1),pct(r.map50),pct(r.text_accuracy),size(r.weights_bytes),
        i?delta((r.weights_bytes/devices[0].weights_bytes-1)*100)+"%":"—",ms(r.p50_ms),ms(r.p95_ms),i?delta((r.p95_ms/devices[0].p95_ms-1)*100)+"%":"—",
        i?badge(r.eligible_at_m5?"通过":"拒绝",r.eligible_at_m5?"":"warn"):badge("基准","neutral")]))}
     <p class="m6-note">${esc(data.cpu)}。INT8 仅用父训练集的 16 款商品校准。W16 为补测，权重半精度保存、计算时还原为单精度。体积只计检测和识别权重，未含字典与依赖。</p></div>
     <div class="m6-box">${heading("分段耗时与读数风险","同一 CPU 口径，计时单位为 ms。P95 分位数不能相加，冷启动单列。")}
     ${table(["方案","检测 P95","识别 P95","解析 P95","请求 P95","冷启动均值","小数点错误","单位错误","基准错误"],devices.map(r=>{
       const t=diag[r.name].metrics.latency
       return ["",display(r),...["det_ms","rec_ms","parse_ms","request_ms"].map(k=>fmt(t[k].p95_ms,1)),fmt(diag[r.name].cold_ms,1),r.errors.decimal_scale||0,r.errors.unit||0,r.errors.basis||0]
     }))}
     <p class="m6-note">CPU 主时延从输入准备结束到字段解析结束。请求时延包含读盘和共享缓冲区写入。GPU 与 CPU 使用各自固定的计时管线，不跨设备计算加速比。</p></div>`

  let inspect=live.name
  function pickPoint(key){
    inspect=key
    const r=P[key]
    $$("[data-run-point]").forEach(dot=>dot.setAttribute("aria-pressed",dot.dataset.runPoint===key))
    $("#m6-dot-info").innerHTML=`<div><strong>${r.label}</strong><small>字段 F1 ${pct(r.field_f1)}　P95 ${ms(r.p95_ms)}</small></div><button type="button" data-check-run>查看版本 ↗</button>`
  }
  $$("[data-run-point]").forEach(dot=>{
    dot.onclick=()=>pickPoint(dot.dataset.runPoint)
    dot.onkeydown=e=>{if(["Enter"," "].includes(e.key)){e.preventDefault();pickPoint(dot.dataset.runPoint)}}
  })
  pickPoint(inspect)
  const allowed=data.delivery?.replayable
  let active=allowed?.[0]||"M0-s17",busy=null,latest=null,warning="",timer=null,disposed=false
  let manualSelection=false,queryId=0
  const codes=items=>`<dl class="m6-codes">${items.map(([label,value])=>`<div><dt>${esc(label)}</dt><dd><code>${esc(value)}</code></dd></div>`).join("")}</dl>`
  const replayTab=panel("replay")
  replayTab.innerHTML=`<div class="m6-grid balanced">
      <div class="m6-box"><div class="m6-cap">${heading("选择封存版本","重放使用归档的双模型和字典。它不会替换用户正在使用的模型。")}</div>
        <label class="m6-select">模型版本<select id="m6-pick" aria-label="待重放模型">${all.slice().sort((a,b)=>a.device===b.device?a.round-b.round||a.seed-b.seed||a.strategy.localeCompare(b.strategy):a.device==="gpu"?-1:1).map(r=>`<option value="${r.name}" ${r.name===active?"selected":""}>${attr(r)}　 /　${r.name}</option>`).join("")}</select></label>
        <div id="m6-picked"></div></div>
      <div class="m6-box"><div class="m6-cap"><h2>${service?"本机重新推理":"已保存的重放核对"}</h2>${badge(service?"现场执行":"离线记录",service?"":"neutral")}</div>
        <div id="m6-run" aria-live="polite"></div></div>
    </div>
    <div class="m6-box"><div class="m6-cap">${heading("独立复训 · R0 种子 17","只使用原 30 张训练图与统一初始权重。训练完成后，在 30 张验证图上核对历史结果。")}
        ${badge(rep.all_parameters_equal&&rep.validation.scores_equal?"一致":"待核查")}</div>
      ${table(["组件","更新步数","状态张量","数值个数","不同数值","最大绝对差","权重文件摘要"],["det","rec"].map((k,i)=>{
        const c=rep.components[k],p=c.parameters
        return ["",i?"PaddleOCR":"YOLO11n",c.steps,number(p.tensors),number(p.values),p.different_values,p.max_abs,c.file_equal?"相同":"不同"]
      }))}
      <p class="m6-note">复训沿用原训练算法、配方与初始权重。启动器只替换旧的限时监督检查，改用已授权的前台设备锁。副本单独存档，未进入锁定测试。验证集字段 F1 为 ${pct(rep.validation.original.e2e.f1)} → ${pct(rep.validation.repeat.e2e.f1)}。</p>
    </div>
    <div class="m6-box">${heading("封存信息","模型和评分规则在正式测试前固定。开发验证与锁定测试分别记账。")}
      ${codes([["封存编号",s.seal],["测试版本",s.version],["评分代码",data.evaluation_source.commit],["原始结果",data.formal_signature],["发布决定",decision.active_id+" · "+live.label+" GPU"]])}</div>`

  function selectModel(){
    const r=P[active],m=diag[active].metrics
    $("#m6-picked").innerHTML=`<div class="m6-shifts">${kpi("字段 F1",pct(r.field_f1),"锁定测试")+kpi("命中 / 参考",r.tp+" / 200","TP / GT")+kpi("P95",ms(r.p95_ms),r.device.toUpperCase())}</div>
    <p class="m6-note">训练图 ${r.training.images} 张 · ${r.training.boxes} 个框 · ${r.training.readable_texts} 个可读文字目标。测试时使用 ${m.text.cells} 个可读真值框核对文字。</p>
    ${codes([["数据集版本",r.dataset],["训练配置",r.config],["训练源码",r.training_commit],["双模型编号",r.model]])}
    <details class="m6-more"><summary>查看权重和字典摘要</summary>${codes([["检测权重",r.weights.det],["识别权重",r.weights.rec],["字典",r.dictionary]])}</details>`
    resultBox()
  }
  function resultBox(){
    const proof=busy?null:(latest&&latest.name===active)?latest:(active===data.replay.name?data.replay:null)
    const unavailable=allowed&&!allowed.includes(active)
    const controls=unavailable ? `<p class="m6-warning" role="status">${allowed.length?"当前使用 CPU 兼容模式。可以重放 W16、FP32 和 INT8 的封存评估，INT8 不可上线。":"未接入完整授权评估档案。下方只提供归档凭据，本机尚未执行重放。"}</p>`:service?`<p>重新运行 ${esc(attr(P[active]))}。封存校验通过后读取 40 张图。重放期间本机识别可能短暂不可用。</p>
        <button type="button" class="m6-cta m6-launch" id="m6-launch" ${busy?"disabled":""}>${busy?"正在重放 "+esc(busy.name)+"…":"开始重放 · "+esc(active)}</button>`:
      `<p>离线包可核对 M0-s17 的已保存结果。要重新推理，请在开发机打开工作台的“进化账本”。</p>`
    let report=proof?`<div class="m6-compare"><div class="m6-cap"><h3>${proof===data.replay?"封存后的独立重放":"本机最新重放"} · ${esc(proof.name)}</h3>${badge(proof.passed?"核对一致":"存在差异",proof.passed?"":"warn")}</div>
      ${table(["指标","原记录","重放","变化"],[["field_f1","字段 F1"],["map50","mAP@0.5"],["text_accuracy","文本准确率"],["tp","命中 TP"],["fp","错报 FP"],["fn","漏项 FN"],["p95_ms","时延 P95"]].map(([k,l],i)=>{
        const show=i<3?pct:i===6?ms:v=>v
        return ["",l,show(proof.original[k]),show(proof.replayed[k]),i<3?delta(proof.delta[k]*100)+" pp":i===6?delta(proof.delta[k],1)+" ms":delta(proof.delta[k],0)]
      }))}
      <p class="m6-note">逐图计数${proof.checks.counts_equal?"相同":"不同"}，原始预测${proof.checks.output_equal?"相同":"不同"}。时延会随设备负载波动，单独列出。</p>
      ${codes([["运行编号",proof.request],["完成时间",proof.when.slice(0,19).replace("T"," ")]])}</div>`:
        `<div class="m6-pending">${busy?"正在重新推理 "+esc(busy.name)+"，完成后显示该版本的差值。":service?"核对完成后在这里显示指标差值。":"本地可查看该版本的模型资料。当前离线包仅附 M0-s17 的复核凭据。"}</div>`
    $("#m6-run").innerHTML=controls+(warning?`<p class="m6-warning" role="alert">${esc(warning)}</p>`:"")+report
    $("#m6-pick").disabled=!!busy
  }
  $("#m6-pick").onchange=e=>{manualSelection=true;active=e.target.value;warning="";selectModel()}
  selectModel()

  let posting=false
  async function poll(){
    if(!service||disposed||posting)return
    const query=++queryId
    try{
      const state=await service.status()
      if(disposed||posting||query!==queryId)return
      busy=state.current
      if(state.last&&state.last.seal===s.seal)latest=state.last
      warning=state.error||""
      // Reattach to the in-flight or latest run after a refresh. Never overwrite a
      // user's explicit selection, including one made before the query completed.
      const restored=busy?.name||latest?.name
      if(!manualSelection&&restored&&Object.hasOwn(P,restored)){
        active=restored
        $("#m6-pick").value=active
        selectModel()
      }else resultBox()
    }catch(e){if(!disposed&&!posting&&query===queryId){warning="暂时无法查询重放进度，请稍后刷新。";resultBox()}}
    if(busy&&!disposed&&!posting)timer=setTimeout(poll,3000)
  }
  async function launch(){
    if(busy||!service||posting||(allowed&&!allowed.includes(active)))return
    queryId++
    clearTimeout(timer)
    posting=true;busy={name:active};warning="";resultBox()
    try{latest=await service.replay(active)}
    catch(e){warning=e.message||"未收到结果，请刷新后检查历史记录。"}
    finally{
      posting=false
      busy=null
      if(!disposed)resultBox()
    }
  }
  function onClick(event){
    const button=event.target.closest("button")
    if(!event.target.closest(".m6-files"))$(".m6-files").open=false
    if(!button)return
    const {view,jump,value}=button.dataset
    if(button.hasAttribute("data-check-run")){
      if(!busy){
        manualSelection=true
        active=inspect
        $("#m6-pick").value=active
        selectModel()
      }
      selectView("replay")
      clearTimeout(timer)
      poll()
      $("#m6-picked").scrollIntoView({block:"nearest"})
    }else if(view||jump){
      selectView(view||jump)
      if((view||jump)==="replay"){clearTimeout(timer);poll()}
    }else if(value){
      const control=button.closest("[data-control]")
      selected.set(control.dataset.control,value)
      control.querySelectorAll("button").forEach(e=>e.setAttribute("aria-pressed",e===button))
      if(control.dataset.control==="round")renderErrors()
      else renderLine()
    }else if(button.id==="m6-launch")launch()
  }
  root.addEventListener("click",onClick)
  const view=new URLSearchParams(location.search).get("view")
  selectView(tabs.find(t=>t[0]===view)?.[0]||"evolution")
  if(service&&view==="replay")poll()
  return {destroy(){disposed=true;clearTimeout(timer);root.removeEventListener("click",onClick)}}
}
