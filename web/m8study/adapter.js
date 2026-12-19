// One browser, one active operator. Store drafts per operator and batch only on this machine.
const actor=location.pathname.split('/').pop()
let clockState=null, waiting=0, activeAt=0, pauseAt=0, key="", paused=false, changing=false
const terms={manual:'纯手工',assisted:'预标注校正',blind:'独立盲标',reference:'计时参考',adjudicate:'核对双人稿'}
const pauseBox=document.createElement("dialog")
pauseBox.innerHTML='<h2>计时已暂停</h2><p>此时图片与输入均已隐藏。返回后点继续即可。</p><button id="resume8" class="primary">继续操作</button>'
document.body.append(pauseBox);pauseBox.oncancel=e=>e.preventDefault()
const pauseButton=document.createElement("button");pauseButton.id="pause8";pauseButton.textContent="暂停"
$("switch").before(pauseButton);pauseButton.onclick=pauseWork
function counts(c){$("status").textContent="成员 "+actor+"　已保存 "+c.approved+" / "+c.total}
function runClock(){
  if(!clockState||paused)return
  const t=performance.now()
  clockState.active_ms+=Math.max(0,t-activeAt);activeAt=t
}
function saveDraft(){
  if(!clockState||!task||!key||changing||!loaded)return
  runClock()
  try{localStorage.setItem(key,JSON.stringify({entries,time:clockState,stamp:Date.now()}))}
  catch{message("本机暂存不可用，刷新前务必先提交当前图片",true)}
}
function pauseWork(){
  if(!clockState||!loaded||paused||changing)return
  runClock();paused=true;pauseAt=performance.now();clockState.pauses++
  saveDraft();if(!pauseBox.open)pauseBox.showModal()
}
$("resume8").onclick=()=>{
  if(!clockState)return
  clockState.pause_ms+=performance.now()-pauseAt;paused=false;activeAt=performance.now()
  pauseBox.close();saveDraft()
}
window.addEventListener('blur',pauseWork)
window.addEventListener('pagehide',saveDraft)
document.addEventListener('visibilitychange',()=>{if(document.hidden)pauseWork()})
function beginWork(){
  key='m8-'+task.batch+'-'+actor+'-'+task.uid
  let draft
  try{draft=JSON.parse(localStorage.getItem(key)||'null')}catch{}
  paused=false;changing=false;activeAt=performance.now()
  clockState={active_ms:0,wait_ms:activeAt-waiting,pause_ms:0,pauses:0,restores:0}
  if(draft?.entries?.length && draft.time){
    clockState={...draft.time,restores:draft.time.restores+1,wait_ms:draft.time.wait_ms+clockState.wait_ms}
    entries=draft.entries;history=[];layout();viewport();draw()
    message("已恢复本机草稿，请核对后再提交。")
  }
  $("submit").textContent=actor==="01"?"核准并保存":"确认并保存"
  $("title").textContent=terms[task.condition]+' · '+task.uid
  $("role").textContent="成员 "+actor+" / "+terms[task.condition]
  $("tip").textContent=task.condition==="assisted"&&!task.regions.length?"本图没有可用建议，请按原图手工标注。":"先框整表与基准。每格都要有原文与框，灰色提示不是已填文字。滚轮缩放、空格拖图。"
  $("numbers").checked=false;$("skip").hidden=true;pauseButton.disabled=false
  if(document.hidden||!document.hasFocus())pauseWork()
}
setInterval(()=>{
  if(!clockState||!loaded||changing)return
  runClock()
  const secs=Math.floor(clockState.active_ms/1000)
  pauseButton.textContent="暂停 "+Math.floor(secs/60)+":"+String(secs%60).padStart(2,"0")
},500)
setInterval(saveDraft,4000)
async function call(route,body){
  if(route==="next"){waiting=performance.now();clockState=null;pauseButton.disabled=true}
  if(route==="label"){
    if(!clockState||paused)throw Error("请恢复计时后提交")
    saveDraft()
    const t=clockState
    Object.assign(body,t,{total_ms:t.active_ms+t.pause_ms+t.wait_ms,batch:task.batch,numbers_confirmed:$("numbers").checked})
    changing=true
  }
  try{
    const res=await fetch("/work/"+actor+"/"+route,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)})
    const data=await res.json().catch(()=>({}))
    if(!res.ok)throw Error(data.detail||"保存失败，请保留本页重试")
    if(route==="label"){localStorage.removeItem(key);clockState=null;key=""}
    return data
  }finally{changing=false;activeAt=performance.now()}
}
function connectDesk(){
  op=actor;enter("label")
  $("switch").textContent="保存草稿并返回"
  $("switch").onclick=()=>{
    if(busy)return
    saveDraft()
    dirty=false;location.assign('/')
  }
  $("skip").hidden=true
  $("guide").querySelectorAll("li")[2].textContent="请逐格核对框与文字，名称占位符需要输入。附加行缺少百分比时保留空白。不要猜测或将未印的数值填作零。"
  $("guide").querySelectorAll("li")[4].textContent="原图载入后计时。窗口失焦或手动暂停不计入有效时间。保存后由平台回读，每人只能提交一次。"
  message("本机自动暂存，只有确认提交才计入正式记录。")
}
