const descriptions={"01":"独立填写 4 张计时参考，再核准 4 张双人标注。核准图会随双方进度开放。","02":"独立标注 4 张补拍图，完成 4 张计时。无需等待 03。","03":"独立标注 4 张补拍图，完成 4 张计时。请勿参考 02 的结果。"}
async function refresh(){
  try{
    const res=await fetch('/progress',{cache:'no-store'})
    if(!res.ok)throw Error()
    const x=await res.json(),total=Object.values(x.counts).reduce((a,b)=>a+b,0)
    document.getElementById('progress').textContent='全组已保存 '+total+' / '+(3*x.total)+' 份'
    document.getElementById('version').textContent=x.batch.slice(0,12)
    const team=document.getElementById('team');team.replaceChildren()
    for(const a of ['02','03','01']){
      const card=document.createElement('article'),count=x.counts[a],ready=x.available[a]
      card.innerHTML='<div class="line"><h2>成员 '+a+'</h2><small>'+count+' / '+x.total+' 份</small></div><progress value="'+count+'" max="'+x.total+'"></progress><p>'+descriptions[a]+'</p><a aria-disabled="'+(!ready)+'" '+(ready?'href="/desk/'+a+'"':'')+'>'+(ready?'进入 · 可操作 '+ready+' 张 →':count===x.total?'已完成':'等待两份独立标注')+'</a>'
      team.append(card)
    }
    document.getElementById("message").textContent=""
  }catch{document.getElementById("message").textContent="未连接到本机标注服务，请检查启动窗口。"}
}
document.getElementById('refresh').addEventListener('click',e=>{e.preventDefault(); refresh()})
refresh();window.addEventListener('focus',refresh);setInterval(refresh,12000)
