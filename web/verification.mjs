// Summary-only views. Refuse to combine receipts with different model or dataset identities.
export const pct=x=>Number.isFinite(x)?(x*100).toFixed(2)+'%':'—'
export const pp=x=>Number.isFinite(x)?(x>0?'+':'')+x.toFixed(2):'—'
function ensure(ok){
  if(!ok)throw Error('核验材料不完整或版本不同。请重新检查 M8 本机汇总。')
}
export function verifiedStudy(data){
  const {validation:v,groups:g,independent:i,controls:c,fallback:b,trace:t}=data
  ensure(v?.scope==='validation'&&v.locked_data_used===false&&g?.scope==='validation'
    &&v.model===g.model&&v.version===g.version&&v.parser===g.parser)
  for(const mode of ['baseline','full']){
    const score=v.ablation[mode],rows=Object.values(g.diagnostic[mode])
    ensure(score.images===30&&score.reference_fields===150&&rows.length)
    for(const key of ['images','tp','fp','fn','nrv_correct','tables_exact'])
      ensure(rows.reduce((s,r)=>s+r[key],0)===score[key])
  }
  if(i){
    ensure(i.protocol.scope==='independent_pilot_only'&&i.protocol.model===v.model&&i.protocol.parser===v.parser
      &&i.protocol.excludes_training===true&&i.protocol.locked_set_accessed===false
      &&i.protocol.inputs.join(',')==='P01,P03,P05,P06'
      &&i.human.receipts===24&&i.human.timing.paired_images===4)
    for(const key of ['baseline','full'])ensure(i.external[key].images===4&&i.external[key].reference_fields===20)
  }
  if(c)ensure(c.scope==='retrospective_validation_only'&&c.no_test_inference&&c.no_release_decision
     &&Object.keys(c.records).length===18&&Object.values(c.records).every(x=>x.validation===v.version))
  if(b)ensure(b.parent===v.model&&b.parser===v.parser&&b.version===v.version&&b.locked_inference===false)
  if(t)ensure(t.validation===v.version&&t.parent_model===v.model&&t.source==='local_human_feedback')
  const fit=data.fit
  if(fit)ensure(t&&fit.scope==='training_image_only'&&fit.job===t.job&&fit.model===t.trained_model&&fit.parent===t.parent_model
     &&fit.sample==='P07'&&fit.used_for_admission===false&&fit.published===false&&fit.new_test_observations===0)
  const e=data.exploration
  if(e)ensure(e.scope==='retrospective_validation_only'&&e.validation===v.version
    &&e.per_draw===20&&e.exploration===4&&e.no_test_inference&&e.no_release_decision&&e.strata_preserved
    &&e.sizes.length===3&&e.sizes.every(s=>s.D>=s.C&&Object.values(s).every(n=>n>=20&&n<=40))
    &&['A','B','C','D'].every(a=>[17,43,89].every(seed=>Number.isFinite(e.records[a+seed]?.field_f1))))
  return data
}
export function scopeRows(data,scope){
  ensure(['external','validation'].includes(scope))
  const external=scope==='external'
  const g=external?data.independent?.external:data.groups.diagnostic
  ensure(g)
  const pair=external?g:data.validation.ablation
  const groups=external?Object.entries(g.by_condition).map(([tag,r])=>({tag,...r})):
    Object.keys(g.full).map(tag=>({tag,baseline:g.baseline[tag],full:g.full[tag]}))
  return {baseline:pair.baseline,full:pair.full,changes:g.changes,extras:g.extra_rows,groups}
}
