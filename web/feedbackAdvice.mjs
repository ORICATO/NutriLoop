const causes={det:'检测',ocr:'文字',both:'检测与文字',parser:'解析',unresolved:'待定位',nrv_only:'仅参考值'}

export function signalText(row) {
  if(!row)return ''
  if(row.status==='other_model')return '来自其他部署，本次不推荐'
  const detail=Object.entries(causes)
    .filter(([key])=>row.counts?.[key]>0)
    .map(([key,name])=>name+' '+row.counts[key]+' 项')
  return detail.join(' · ')||'五项核心字段均匹配'
}

export function selectionIsCurrent(previous,current,available) {
  if(!previous || !current || !previous.selected?.length || !current.deployment ||
    current.deployment!==previous.deployment || current.limit!==previous.limit ||
    current.selected?.length!==previous.selected.length ||
    new Set(current.selected).size!==current.selected.length || current.selected.length>current.limit)return false
  const ready=new Set(available.map(r=>r.review_id))
  return current.selected.every((id,i)=>id===previous.selected[i] && ready.has(id) &&
    current.items.some(r=>r.review_id===id && r.status==='scored' && r.score>0))
}
