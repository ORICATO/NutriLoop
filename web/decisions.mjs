// The quantity can be useful even when NRV failed. Never show rejected OCR as accepted.
export function explainRow(f){
  const amountReview=f.amount_needs_review??!['ok','absent'].includes(f.status)
  const referenceReview=f.reference_needs_review??!['ok','absent'].includes(f.reference_status)
  const missing=f.issues?.includes('missing_name')
  const amount=amountReview?(missing?'未识别':f.status==='missing'?'缺含量':f.status==='unreadable'?'难辨':'待核对'):(f.raw_text?.amount||'—')
  const reference=referenceReview?(f.reference_status==='missing'?'未匹配':f.reference_status==='unreadable'?'难辨':'待核对'):(f.raw_text?.reference??'—')
  return {amount,reference,amountReview,referenceReview,review:f.row_needs_review??(amountReview||referenceReview)}
}

export function fieldForBox(fields,id){
  const owners=fields.filter(f=>Object.values(f.evidence||{}).includes(id))
  return owners.length===1?owners[0].nutrient:''
}

export function preview(f){
  if(!f)return ''
  const regions=f.evidence||{}
  const candidate=kind=>f.candidates?.find(r=>r.kind===kind)?.id
  if(f.issues?.includes('duplicate_name'))return candidate('name')||''
  const row=explainRow(f)
  if(row.amountReview)return regions.amount||candidate('amount')||regions.name||''
  if(row.referenceReview)return regions.reference||candidate('reference_pct')||regions.name||''
  return regions.amount||regions.name||''
}

export const reasons={
  duplicate_box:'重复框',cross_row:'跨行误检',row:'行列错位',reference:'NRV% 异常',
  decimal:'小数点错误',unit:'单位有误',basis:'计量基准有误',text:'文字或数值错误',
  box:'框的位置有误',missing:'漏行或漏项',missing_table:'整表未识别',other:'其他问题'
}
export function suggestTypes(f){
  const selected=new Set()
  const types={duplicate_name:'duplicate_box',amount_review:'row',row_conflict:'row',
    amount_column:'row',invalid_basis:'basis',basis_conflict:'basis',wrong_unit:'unit',
    table_count:'missing_table',amount_missing:'missing',missing_name:'missing',
    uncertain_number:'decimal',ambiguous_layout:'row',ambiguous_table:'row',low_confidence:'text'}
  for(const k of f?.issues||[])selected.add(types[k]||(k.startsWith('reference_')?'reference':'text'))
  return [...selected]
}

export const issueNames={
  missing_name:'未找到名称',duplicate_name:'名称重复，需区分两个候选框',invalid_basis:'计量基准不明确',
  amount_missing:'缺少可匹配的含量',amount_review:'含量与多行或多个候选冲突',unknown_amount:'数值格式难辨',wrong_unit:'单位不符',
  amount_column:'含量列位置异常',table_count:'表格区域不唯一或未找到',reference_review:'NRV% 无法唯一确认',
  reference_missing:'未匹配 NRV%',reference_unreadable:'NRV% 难辨',amount_unreadable:'含量难辨',
  row_conflict:'行号冲突',basis_conflict:'基准冲突',unreadable_region:'原文区域不可读',
  low_confidence:'识别置信度偏低，需核对原文',uncertain_number:'数值读法不可靠，请核对小数点和比较符',
  ambiguous_layout:'疑似多列或多基准，请只保留目标列',ambiguous_table:'检测到多个表格，请裁剪目标表后重试',
  reference_confidence:'NRV% 识别置信度偏低'
}
export const labels={energy:'能量',protein:'蛋白质',fat:'脂肪',carbohydrate:'碳水化合物',sodium:'钠'}
export const kinds={table:'整表',basis:'基准',name:'名称',amount:'含量',reference_pct:'参考值'}


// These thresholds describe the recorded parser only. A newer observation
// needs its own versioned explanation and cannot inherit these figures.
const limitsV2={
  table:['整表',.12,0],basis:['基准',.25,.8],name:['名称',.28,.72],
  amount:['含量',.40,.90],reference:['参考值',.30,.84]
}
export function confidencePct(value){
  if(!Number.isFinite(value)||value<0||value>1)return '—'
  if(value<1&&value>=.99995)return '>99.99%'
  if(value>0&&value<.00005)return '<0.01%'
  return (100*value).toFixed(2)+'%'
}
export function confidenceIssues(field,version){
  if(version!=='geometry-v2.0'||!field)return []
  const messages=[]
  for(const [role,[label,det,ocr]] of Object.entries(limitsV2)){
    const key=role==='reference'?'reference_confidence':'low_confidence'
    if(!field.issues?.includes(key))continue
    for(const [suffix,cut,title] of [['detection',det,'检测'],['ocr',ocr,'文字识别']]){
      const x=field.confidence?.[role+'_'+suffix]
      if(Number.isFinite(x)&&x>=0&&x<cut)
        messages.push(label+'框'+title+' '+confidencePct(x)+'，低于 '+Math.round(100*cut)+'%')
    }
  }
  return messages
}

// Read-only inspection aid. Never infer a reference percentage from a quantity,
// attach a row, or silently rewrite the detector's actual category.
export function suspiciousColumn(snap){
  if(!snap?.layout?.no_reference_detected||snap.layout.layout!=='single')return []
  const raw=(snap.regions||[]).filter(x=>x.kind==='reference_pct'&&typeof x.text==='string')
  const value=x=>x.text.normalize('NFKC').trim()
  if(raw.some(x=>value(x).includes('%')))return []
  const numbers=raw.filter(x=>/^[≦≤≥<>]?\s*\d+(?:[.,]\d+)?\s*(?:千焦|毫克|微克|克|kcal|kJ|μg|ug|mg|g|毫升|ml)$/iu.test(value(x)))
  if(numbers.length<2)return []
  const headers=raw.filter(x=>/^每.{1,16}$/u.test(value(x)))
  return [...headers,...numbers].sort((a,b)=>a.box[1]-b.box[1])
}
export function extraGroups(rows=[]){
  const valid=[],unpaired=[]
  for(const r of rows||[]){
    if(r.status==='ok'&&r.evidence?.name&&r.evidence.amount&&r.raw_text?.amount)valid.push(r)
    else unpaired.push(r)
  }
  return {valid,unpaired}
}

export function latestFor(uid,firstRequest,item){
  return item?.request_id&&item.image_sha256===uid&&item.request_id!==firstRequest&&Array.isArray(item.fields)?item:null
}


export const conditionName={glare:'反光',dim:'暗光',curve:'曲面或褶皱',small:'小字',clear:'清晰',tilt:'斜拍',dense:'密集行'}
const checks={field_f1:'字段 F1 未提高',worst_group_f1:'最低分组的字段 F1 下降',
  serious:'基准或单位错误增加',fp:'含量误报增加',nrv_correct:'正确的 NRV% 数量减少',
  nrv_wrong:'NRV% 误报增加',amount_emitted:'能自动输出的含量减少',tables_exact:'五项整表全对张数减少',
  decimal:'小数点数量级错误增加',amount_mispaired:'含量跨行错配增加',nrv_mispaired:'NRV% 跨行错配增加',
  latency:'新版解析总时延超过门槛',invalid_latency:'未取得有效时延',denominator:'验证分母与原模型不同'}
export function admissionText(message){
  if(!message.startsWith('新解析未通过 '))return message
  const [key,group]=message.slice('新解析未通过 '.length).split('@')
  if(!checks[key]||(group&&!conditionName[group]))return message
  return (group?conditionName[group]+'组的':'')+checks[key]
}

export function taskAdvice(data,items){
  if(data.platform_ready===false)return '标注平台暂不可用。恢复后先同步，再登记或训练。'
  if(data.training_notice)return data.training_notice
  const work=items.filter(q=>q.source==='live_unverified')
  const jobs=data.jobs||[]
  if(jobs.some(j=>['building','training','validating'].includes(j.state)))return '正在执行增量任务。训练期间显卡可能暂时无法响应新识别请求。'
  if(jobs.some(j=>j.state==='paused'))return '存在中断任务。核验断点后可恢复，不必重新上报。'
  if(jobs.some(j=>j.state==='queued'))return '任务正在等待手动启动，排队本身不会消耗显卡。'
  if(data.can_queue===false)return '当前会话只支持复核和商品登记。'
  if(data.available.length){
    const gap=data.settings.threshold-data.available.length
    if(!data.settings.auto_queue)return '自动排队已关闭。选中已登记的商品即可手动建单，不必等到阈值。'
    return gap>0?'距自动排队还差 '+gap+' 款，可先手动创建。':'已达到阈值，下一次同步会检查排队条件。'
  }
  if(work.some(q=>q.state==='pending'))return '有反馈等待同步。先到反馈队列同步到标注平台。'
  if(work.some(q=>q.state==='submitted'))return '新图正在等待复核。先核对原图并保存，再登记商品。'
  if(work.some(q=>q.state==='reviewed'&&(!q.registration||q.registration.revision!==q.revision&&!q.registration.job)))return '复核已通过。核对商品和授权后可登记。'
  if(jobs[0]?.state==='rejected')return '最新候选未通过准入，仍在使用原部署。已核准数据和失败记录都会保留。'
  if(jobs[0]?.state==='candidate')return '新候选已通过准入，尚未发布。请到模型部署页核对版本。'
  return '暂无待处理的真实新商品。演示图和独立核验图不进入训练。'
}
