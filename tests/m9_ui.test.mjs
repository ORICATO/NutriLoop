import test from 'node:test'
import assert from 'node:assert/strict'
import { signalText, selectionIsCurrent } from '../web/feedbackAdvice.mjs'

test('unrelated and stale predictions cannot look trainable', () => {
  assert.match(signalText({status:'other_model'}), /其他部署/)
  assert.match(signalText({counts:{nrv_only:1,correct:4},score:0}), /仅参考值/)
  assert.match(signalText({counts:{parser:2,correct:3},score:0}), /解析/)
  assert.match(signalText({counts:{ocr:1,det:1,correct:3},score:4}), /检测 1 项/)
  assert.match(signalText({counts:{ocr:1,det:1,correct:3},score:4}), /文字 1 项/)
})

test('never overwrite manual picks when a review or deployment changed', () => {
  const result={deployment:'d1',limit:2,selected:['a'],items:[{review_id:'a',score:2,status:'scored'}]}
  const available=[{review_id:'a'}]
  assert.equal(selectionIsCurrent(result,result,available),true)
  for (const change of [{deployment:'d2'},{selected:['b']},{selected:['a','a']},{limit:3},{selected:[]}]){
    assert.equal(selectionIsCurrent(result,{...result,...change},available),false)
  }
  assert.equal(selectionIsCurrent(result,result,[]),false)
})

test('the primary outcome does not silently move when filtering a diagnostic', async () => {
  const {isPrimary, explain, asPP}=await import('../web/attribution.mjs')
  assert.equal(isPrimary('held','full','R3','C'),true)
  for(const params of [['validation','full','R3','C'],['held','baseline','R3','C'],
    ['held','full','fixed','C'],['held','full','R3','B']]){
    assert.equal(isPrimary(...params),false)
  }
  assert.match(explain({verdict:'uncertain',ci95:[-1,3]},'C'),/包含零/)
  assert.match(explain({verdict:'uncertain',ci95:[1,3]},'B'),/种子/)
  assert.equal(asPP(-1.047),'−1.05')
  assert.equal(asPP(0.002),'0.00')
})

test('a wrong split, parser, missing seed or swapped primary cannot be displayed', async () => {
  const {validateStudy}=await import('../web/attribution.mjs')
  const primary={mean_pp:1,per_seed_pp:[1,1,1,1,1],ci95:[0,2],seed_product_ci95:[0,2],verdict:'uncertain'}
  const part={paired:{},metrics:{R0:{f1:0.85}}}
  for(const tag of ['R1','R2','R3','fixed'])for(const a of ['A','B','C']){
    part.metrics[tag+a]={f1:a==='A'?0.85:0.86}
    part.paired[tag+a]={vs_start:primary,vs_random:a!=='A'?primary:undefined}
  }
  const data={primary:'held/exposure/R3/full/C-A',result:primary,models:65,reused:3,
    nboot:10000,products:{held:24,validation:30},seeds:[17,43,89,131,197],
    sets:{held:{full:part,baseline:part},validation:{full:part,baseline:part}}}
  assert.equal(validateStudy(data),data)
  for(const bad of [{primary:'validation'},{products:{held:30,validation:24}},{seeds:[17,43,89]},
    {result:{...primary,mean_pp:0}},{sets:{held:{full:part}}}]){
    assert.throws(()=>validateStudy({...data,...bad}))
  }
})

test('an AI-read supplementary check stays separate from the human-reviewed study',async()=>{
  const {supplementFor}=await import('../web/attribution.mjs')
  const main={plan:'test'}
  const m={R0:{f1:0.8},R3A:{f1:0.8},R3B:{f1:0.81},R3C:{f1:0.82}}
  const summary={full:{metrics:m,'C-A':{mean_pp:2,ci95:[-0.5,4]}},baseline:{metrics:m,'C-A':{mean_pp:2,ci95:[-1,3]}}}
  const data={scope:'unused_public_ai_reading',human_verified:false,plan:'test',included:69,
              positions:267,candidates:267,repeat:20,records:{private:'never embedded'}}
  const display=supplementFor(main,{data,summary})
  assert.equal(display.included,69)
  assert.ok(!JSON.stringify(display).includes('private'))
  assert.equal(supplementFor(main,undefined),null)
  for(const diff of [{plan:'other'},{included:0},{human_verified:true},{scope:'held'}])
    assert.throws(()=>supplementFor(main,{data:{...data,...diff},summary}))
})
