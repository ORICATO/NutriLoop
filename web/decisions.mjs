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
