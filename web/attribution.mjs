export const isPrimary=(split,parser,round,arm)=>
  split==='held'&&parser==='full'&&round==='R3'&&arm==='C'

export function asPP(x){
  if(!Number.isFinite(x))return '—'
  const digits=Math.abs(x).toFixed(2)
  return digits==='0.00'?digits:(x>0?'+':'−')+digits
}

export function explain(delta,arm){
  if(delta.verdict==='positive')return '五个种子均由 '+arm+' 组领先，商品配对区间高于零。'
  if(delta.verdict==='negative')return '五个种子均由随机组领先，商品配对区间低于零。'
  return delta.ci95[0]<=0&&delta.ci95[1]>=0
    ?'区间包含零，尚不能判断哪组稳定领先。'
    :'五个种子的差异方向不完全一致，不能确认稳定优势。'
}

export function validateStudy(data){
  const check=ok=>{if(!ok)throw Error('选样实验分组、计数或主对照不完整，请先运行离线核查。')}
  check(data?.primary==='held/exposure/R3/full/C-A' && data.models===65 && data.reused===3 &&
    data.nboot===10000 && data.products?.held===24 && data.products?.validation===30 &&
    JSON.stringify(data.seeds)==='[17,43,89,131,197]')
  const validMetric=m=>Number.isFinite(m?.f1)&&m.f1>=0&&m.f1<=1
  for(const scope of ['held','validation'])for(const parser of ['full','baseline']){
    const group=data.sets?.[scope]?.[parser]
    check(validMetric(group?.metrics?.R0))
    for(const stage of ['R1','R2','R3','fixed'])for(const arm of ['A','B','C']){
      const code=stage+arm, stats=group.metrics[code], pair=group.paired?.[code]
      check(validMetric(stats)&&pair?.vs_start)
      if(arm==='A')continue
      const d=pair.vs_random,values=d?.per_seed_pp
      check(values?.length===5 && values.every(Number.isFinite) && d.ci95?.length===2 &&
        d.ci95.every(Number.isFinite) && d.ci95[0]<=d.ci95[1] &&
        d.seed_product_ci95?.length===2 && d.seed_product_ci95.every(Number.isFinite) &&
        Math.abs(d.mean_pp-100*(stats.f1-group.metrics[stage+'A'].f1))<1e-8 &&
        Math.abs(values.reduce((a,b)=>a+b,0)/5-d.mean_pp)<1e-8)
      const verdict=d.ci95[0]>0&&Math.min(...values)>0?'positive':
        d.ci95[1]<0&&Math.max(...values)<0?'negative':'uncertain'
      check(verdict===d.verdict)
      if(isPrimary(scope,parser,stage,arm))check(JSON.stringify(d)===JSON.stringify(data.result))
    }
  }
  return data
}

export function supplementFor(main,packet){
  if(!packet)return null
  const {data:d,summary}=packet
  if(d?.scope!=='unused_public_ai_reading'||d.human_verified!==false||d.plan!==main.plan||
     !Number.isInteger(d.included)||d.included<1||d.included>80||d.positions>d.candidates||
     (d.included<80&&d.positions!==d.candidates)||d.repeat>d.included)
    throw Error('未入组商品的参考类型、版本或数量不符。')
  for(const parser of ['full','baseline']){
    const m=summary?.[parser]?.metrics,effect=summary?.[parser]?.['C-A']
    if(!['R0','R3A','R3B','R3C'].every(k=>Number.isFinite(m?.[k]?.f1)&&m[k].f1>=0&&m[k].f1<=1)||
      !Number.isFinite(effect?.mean_pp)||effect.ci95?.length!==2||!effect.ci95.every(Number.isFinite)||
      Math.abs(100*(m.R3C.f1-m.R3A.f1)-effect.mean_pp)>1e-8)throw Error('补充核验的得分或配对差值不符。')
  }
  return {included:d.included,positions:d.positions,repeat:d.repeat,summary}
}
