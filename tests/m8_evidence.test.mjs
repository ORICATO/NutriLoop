import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {verifiedStudy,scopeRows,pp,pct} from '../web/verification.mjs'
const data=name=>JSON.parse(readFileSync(new URL('../evidence/m8/'+name+'.json',import.meta.url),'utf8'))
const validation=data('validation'),groups=data('groups')
test('preview page pairs only selected model and development sample',()=>{
  const row=scopeRows(verifiedStudy({validation,groups}),'validation')
  assert.equal(row.baseline.tp,105)
  assert.equal(row.full.tp,132)
  assert.equal(row.groups.length,5)
  assert.equal(row.groups.reduce((s,g)=>s+g.full.images,0),30)
  assert.equal(row.changes.amount.repaired,27)
  assert.equal(pp(0), '0.00')
  assert.equal(pp(.4), '+0.40')
  assert.equal(pct(0),'0.00%')
  assert.equal(pct(null),'—')
  assert.throws(()=>scopeRows({validation,groups},'external'))
  for(const change of [{scope:'test'},{version:'unknown'},{model:'unknown'},{parser:'foreign'}]){
    assert.throws(()=>verifiedStudy({validation,groups:{...groups,...change}}))
  }
})
test('an incomplete or out-of-scope batch is never counted as independent evidence',()=>{
  const independent={protocol:{scope:'independent_pilot_only',model:validation.model,parser:validation.parser,excludes_training:true,
        inputs:['P01','P03','P05','P06'],locked_set_accessed:false},human:{receipts:24,timing:{paired_images:4}},
      external:{baseline:{images:4,reference_fields:20},full:{images:4,reference_fields:20},
        changes:{},extra_rows:{},by_condition:{tilt:{baseline:{images:1},full:{images:1}}}}}
  const study=verifiedStudy({validation,groups,independent})
  assert.equal(scopeRows(study,'external').groups[0].tag,'tilt')
  for(const change of [{human:{receipts:23}},{protocol:{...independent.protocol,inputs:['P07']}},
                      {protocol:{...independent.protocol,model:'other'}}])
    assert.throws(()=>verifiedStudy({validation,groups,independent:{...independent,...change}}))
  assert.throws(()=>verifiedStudy({validation,groups,controls:{scope:'test'}}))
})


test('do not credit unknown promotion or attach an exploration run to a different cohort',()=>{
  const exploration={validation:validation.version,scope:'retrospective_validation_only',
    per_draw:20,exploration:4,no_test_inference:true,no_release_decision:true,strata_preserved:true,
    sizes:[1,2,3].map(()=>({A:36,B:24,C:26,D:31})),records:Object.fromEntries('ABCD'.split('').flatMap(a=>[17,43,89].map(s=>[a+s,{full_f1:.85,field_f1:.7}])) )}
  verifiedStudy({validation,groups,exploration})
  assert.throws(()=>verifiedStudy({validation,groups,exploration:{...exploration,validation:'different'}}))
  assert.throws(()=>verifiedStudy({validation,groups,exploration:{...exploration,per_draw:24}}))
  assert.throws(()=>verifiedStudy({validation,groups,exploration:{...exploration,no_release_decision:false}}))
  assert.throws(()=>verifiedStudy({validation,groups,exploration:{...exploration,sizes:[{D:2,C:30}]}}))
})
test('all packaged summaries share the same validation contract',()=>{
  const data={validation,groups,independent:nameWhenPresent('independent'),trace:nameWhenPresent('trace'),
      controls:nameWhenPresent('controls'),fallback:nameWhenPresent('fallback'),exploration:nameWhenPresent('exploration')}
  function nameWhenPresent(name){
    try{return readFileSync(new URL('../evidence/m8/'+name+'.json',import.meta.url),'utf8')}
    catch(e){if(e.code==='ENOENT')return undefined;throw e}
  }
  for(const k of Object.keys(data))if(typeof data[k]==='string')data[k]=JSON.parse(data[k])
  verifiedStudy(data)
})
