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
