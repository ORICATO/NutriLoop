import test from 'node:test'
import assert from 'node:assert/strict'
import { explainRow, fieldForBox, suggestTypes, preview } from '../web/decisions.mjs'

const energy={nutrient:"energy",status:"ok",reference_status:"review",raw_text:{amount:"0千焦"},evidence:{name:"name1",amount:"amount1",basis:"b"},issues:["reference_review"]}
const salt={nutrient:"sodium",status:"review",reference_status:"ok",raw_text:{reference:"0%"},evidence:{name:"name2",basis:"b",reference:"ref2"},issues:["amount_review"]}

test("NRV alone flags the row without dropping a valid zero quantity",()=>{
  const row=explainRow(energy)
  assert.equal(row.amount,"0千焦")
  assert.equal(row.review,true)
  assert.equal(row.amountReview,false)
  assert.equal(row.referenceReview,true)
  assert.deepEqual(suggestTypes(energy),["reference"])
})
test("the preserved half of an ambiguous row stays readable",()=>{
  const row=explainRow(salt)
  assert.equal(row.reference,"0%")
  assert.equal(row.amountReview,true)
  assert.equal(row.referenceReview,false)
  assert.deepEqual(suggestTypes(salt),["row"])
  assert.deepEqual(suggestTypes({...salt,issues:["duplicate_name"]}),["duplicate_box"])
})
test("clicking a stray or shared region never inherits the previous field label",()=>{
  for(const box of ["b","unbound","invalid"])assert.equal(fieldForBox([energy,salt],box),"")
  assert.equal(fieldForBox([energy,salt],"ref2"),"sodium")
})
test("missing name, missing amount and an uncertain candidate have different labels",()=>{
  assert.equal(explainRow({...salt,status:"missing",issues:["missing_name"]}).amount,"未识别")
  assert.equal(explainRow({...salt,status:"missing",issues:["amount_missing"]}).amount,"缺含量")
  assert.equal(explainRow(salt).amount,"待核对")
})
test("default evidence focuses on the failed part or its candidate, not a valid neighbour",()=>{
  assert.equal(preview({...energy,candidates:[{id:"r",kind:"reference_pct"}]}),"r")
  assert.equal(preview({...salt,candidates:[{id:"other",kind:"amount"}]}),"other")
  assert.equal(preview({...salt,issues:["duplicate_name"],evidence:{},candidates:[{id:"n",kind:"name"}]}),"n")
})


import { confidenceIssues, confidencePct, suspiciousColumn, extraGroups, latestFor } from '../web/decisions.mjs'
test('rejected geometry shows its exact failed gate without rounding OCR up to certainty',()=>{
  const row={issues:['low_confidence'], confidence:{amount_detection:0.163,amount_ocr:0.999982,reference_detection:0.1}}
  assert.deepEqual(confidenceIssues(row,'geometry-v2.0'),['含量框检测 16.30%，低于 40%'])
  assert.deepEqual(confidenceIssues({...row,issues:['reference_confidence']},'geometry-v2.0'),['参考值框检测 10.00%，低于 30%'])
  assert.deepEqual(confidenceIssues(row,'v1'),[])
  assert.deepEqual(confidenceIssues({...row,issues:[]},'geometry-v2.0'),[])
  assert.equal(confidencePct(0.999982),'>99.99%')
  assert.equal(confidencePct(null),'—')
})
test('an untyped column of quantities is raw evidence only, never fills percentages or accepted values',()=>{
  const raw=(text,i)=>({kind:'reference_pct',region_id:'p'+i,text,box:[50,100-i*10,90,109-i*10]})
  const snap={layout:{no_reference_detected:true,layout:'single'},fields:[salt],regions:['0毫克','4.2 g','每100克','RE'].map(raw)}
  const saved=JSON.stringify(snap)
  assert.deepEqual(suspiciousColumn(snap).map(x=>x.text),['每100克','4.2 g','0毫克'])
  assert.equal(JSON.stringify(snap),saved)
  assert.deepEqual(suspiciousColumn({...snap,regions:[raw('0毫克',1)]}),[])
  assert.deepEqual(suspiciousColumn({...snap,regions:[...snap.regions,raw('0％',6)]}),[])
  assert.deepEqual(suspiciousColumn({...snap,layout:{no_reference_detected:true,layout:'ambiguous_table'}}),[])
})
test('a lone label does not imply a confirmed additional nutrient',()=>{
  const extra=[{label:'膳食纤维',status:'ok',raw_text:{amount:'0克'},evidence:{name:'a',amount:'b'}},
    {label:'疑似表头',status:'missing',evidence:{name:'c'}},
    {label:'钙',status:'review',evidence:{name:'d',amount:'e'}}]
  const groups=extraGroups(extra)
  assert.deepEqual(groups.valid,[extra[0]])
  assert.deepEqual(groups.unpaired,[extra[1],extra[2]])
  assert.deepEqual(extraGroups(),{valid:[],unpaired:[]})
})
test('the newest observation must belong to the original image and never stand in for a human answer',()=>{
  const item={request_id:'f',image_sha256:'uid',model:'m2',fields:[energy]}
  assert.equal(latestFor('uid','a',item),item)
  assert.equal(latestFor('other','a',item),null)
  assert.equal(latestFor('uid','f',item),null)
  assert.equal(latestFor('uid','a',undefined),null)
})


import { admissionText, taskAdvice } from '../web/decisions.mjs'

test('explain failures in the weakest stratum and preserve the original denial',()=>{
  assert.equal(admissionText('新解析未通过 serious@glare'),'反光组的基准或单位错误增加')
  assert.equal(admissionText('新解析未通过 worst_group_f1'),'最低分组的字段 F1 下降')
  assert.equal(admissionText('新解析未通过 nrv_wrong'),'NRV% 误报增加')
  assert.equal(admissionText('常规更新未提高字段 F1'),'常规更新未提高字段 F1')
  assert.equal(admissionText('新解析未通过 future'),'新解析未通过 future')
})
test('the next action reflects unsynced events, review, registration, scheduling and training',()=>{
  const data={settings:{threshold:10,auto_queue:false},available:[],jobs:[],platform_ready:true}
  assert.match(taskAdvice(data,[]),/暂无/)
  assert.match(taskAdvice({...data,platform_ready:false},[]),/平台/)
  assert.match(taskAdvice(data,[{source:'live_unverified',state:'pending'}]),/同步/)
  assert.match(taskAdvice(data,[{source:'live_unverified',state:'submitted'}]),/复核/)
  assert.match(taskAdvice(data,[{source:'live_unverified',state:'reviewed'}]),/登记/)
  assert.match(taskAdvice({...data,available:[{}]},[]),/手动/)
  assert.match(taskAdvice({...data,available:[{}],settings:{threshold:10,auto_queue:true}},[]),/还差 9/)
  assert.match(taskAdvice({...data,jobs:[{state:'paused'}]},[]),/中断/)
  assert.match(taskAdvice({...data,jobs:[{state:'rejected'}]},[]),/仍在使用/)
  assert.match(taskAdvice({...data,jobs:[{state:'candidate'}]},[]),/尚未发布/)
  assert.match(taskAdvice(data,[{source:'demo',state:'reviewed'}]),/暂无/)
})
