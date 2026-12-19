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
