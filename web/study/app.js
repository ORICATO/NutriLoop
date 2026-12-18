// Active time starts after image decode and the user's explicit start.
// Only committed trials enter the encrypted reply. No answer key is shipped.
let trial=null;
let cacheSerial=Promise.resolve();
const hidePicture=hidden=>document.body.classList.toggle("waiting",hidden);
const timeNow=()=>performance.now();
function formatTime(ms){
  return String(Math.floor(ms/60000)).padStart(2,"0")+":"+String(Math.floor(ms/1000)%60).padStart(2,"0");
}
function counts(){
  if(offline.meta)$("status").textContent="成员 "+op+"　已完成 "+offline.done.size+" / "+offline.meta.tasks.length;
}
function active(){
  return trial?trial.active+(trial.running?Math.max(0,timeNow()-trial.t):0):0;
}
function cachedKey(){return offline.cacheKey+"-open";}
function storeDraft(){
  if(!trial||!trial.begun||!loaded||busy||!task)return;
  const key=cachedKey();
  const doc=JSON.stringify({uid:task.uid,active:active(),wait:trial.wait,pause:trial.pause,pauses:trial.pauses,restores:trial.restores,when:Date.now(),entries});
  cacheSerial=cacheSerial.then(async()=>{localStorage.setItem(key,b64(await encrypt(encodeBytes(doc),key)));}).catch(()=>{message("当前浏览器无法保存草稿，请在本张交完后立即导出进度。",true);});
}
function promptTrial(paused){
  hidePicture(true);
  $("trialHdr").textContent="成员 "+op+"  ·  第 "+(offline.done.size+1)+" / 12 张";
  $("trialTitle").textContent=paused?"计时已暂停":task.condition==="manual"?"手工标注":"预标注校正";
  $("trialInfo").textContent=paused?"已记录有效时间 "+formatTime(active())+"。继续后会恢复图片和当前编辑。":
      (task.condition==="manual"?"从空白表格开始，逐格画框并录入原文。":
       "检查模型的框和文字，改错、补漏。若本图没有建议，请按原图完成标注。")+
       " 需要核对整表、计量基准、五项核心营养素及附加行。请独立完成，提交后不能重做。";
  $("beginTrial").textContent=paused?"继续计时":"开始计时";
  $("gateExport").hidden=!offline.done.size;
  if(!$("studyGate").open)$("studyGate").showModal();
}
function startTrial(){
  if(!task||!loaded||!trial||trial.running||document.hidden)return;
  if(trial.begun)trial.pause+=Math.max(0,timeNow()-trial.t);
  trial.begun=true;
  trial.t=timeNow();trial.running=true;
  $("studyGate").close();hidePicture(false);
  $("clock").textContent=formatTime(active());
  $("stopClock").disabled=false;
  $("switch").disabled=true;
  message("结束本张后可休息或导出。请核对框、文字、数量和单位。");
  storeDraft();
}
function pauseTrial(){
  if(!trial?.running||busy)return;
  trial.active=active();trial.t=timeNow();trial.running=false;trial.pauses++;
  if($("guide").open)$("guide").close();
  promptTrial(true);storeDraft();
}
async function setupStudy(meta){
  op=meta.actor;
  if(offline.done.size>12||meta.tasks.some((r,i)=>i<offline.done.size&&!offline.done.has(r.uid)))throw Error("无效的累计进度");
  hidePicture(true);
  enter("label");
  $("role").textContent="成员 "+op+" · 计时";
  $("switch").textContent="导出进度";$("skip").hidden=true;
  $("submit").textContent="保存本张并结束计时";
  $("submit").onclick=commitTrial;
  $("confirm").parentElement.lastChild.textContent=" 我已独立完成并逐项核对本张图片";
  $("title").textContent="对照原图标注";
  $("tip").textContent="点右侧格子，左图拖出对应框，输入原文。空格拖图、滚轮放大。附加行请向下滚动。";
  $("guide").querySelectorAll("li")[2].textContent="手工组从空白开始，校正组检查模型原始建议，漏框请补上。除五项外，糖、饱和脂肪等也需标注。双语名称优先中文。";
  $("guide").querySelectorAll("li")[4].textContent="提交后不可再次打开。可主动暂停，切到其他标签页将自动暂停。每张提交后可以导出进度，完成 12 张后将最后的文件发给组长。";
}
async function call(path,body){
  if(path!=="next")throw Error("仅支持本地计时");
  const remaining=offline.meta.tasks.slice(offline.done.size);
  if(offline.image)URL.revokeObjectURL(offline.image);
  if(!remaining.length){
    trial=null;hidePicture(false);$("stopClock").disabled=true;$("clock").textContent="完成";
    $("title").textContent="12 张已全部完成";
    $("tip").textContent="请导出最终进度文件交给组长。";
    $("decision").hidden=true;
    for(const el of document.querySelectorAll("aside > *"))if(!["title","tip"].includes(el.id))el.style.display="none";
    const end=document.createElement("button");
    end.className="primary";end.textContent="导出最终计时文件";end.onclick=downloadStudy;$("tip").after(end);
    return {task:null,available:0,counts:{total:12,approved:12}};
  }
  hidePicture(true);
  const raw=remaining[0],t=timeNow();
  if(raw.condition==="manual"&&raw.regions.length)throw Error("手工条件被污染");
  const start=offline.start+raw.offset;
  const encrypted=new Uint8Array(await offline.file.slice(start,start+raw.length).arrayBuffer());
  const pixels=await decrypt(encrypted,"NutriLoop/M2/photo-v2/"+offline.meta.id+"/"+raw.uid);
  const sig=[...new Uint8Array(await crypto.subtle.digest("SHA-256",pixels))].map(x=>x.toString(16).padStart(2,"0")).join("");
  if(sig!==raw.asset_sha256)throw Error("原图校验失败");
  offline.image=URL.createObjectURL(new Blob([pixels],{type:"image/png"}));
  trial={t,active:0,wait:0,pause:0,pauses:0,restores:0,begun:false,running:false};
  let stored;
  try{stored=localStorage.getItem(cachedKey());}catch{}
  if(stored){
    const old=JSON.parse(textDecoder.decode(await decrypt(un64(stored),cachedKey())));
    if(old.uid===raw.uid){
      trial.backup=old;
    }
  }
  return {task:{...raw,regions:trial.backup?.entries||raw.regions,image:offline.image},available:remaining.length,counts:{total:12,approved:offline.done.size}};
}
async function prepareTrial(){
  trial.wait=timeNow()-trial.t;
  trial.t=timeNow();
  const prior=trial.backup;
  if(prior){
    Object.assign(trial,{active:prior.active,pause:prior.pause+Math.max(0,Date.now()-prior.when),pauses:prior.pauses+1,
                         restores:prior.restores+1,wait:prior.wait,begun:true});
  }
  $("title").textContent=task.condition==="manual"?"手工标注":"预标注校正";
  $("role").textContent="成员 "+op+" · 第 "+(offline.done.size+1)+" / 12 张";
  $("clock").textContent=formatTime(active());
  $("stopClock").disabled=true;
  promptTrial(!!prior);
}
async function commitTrial(){
  if(!trial?.running||!task||!loaded||busy)return;
  if(!$("confirm").checked)return message("请勾选本张完成声明",true);
  const regions=entries.filter(r=>r.box);
  if(!regions.length)return message("请先标注图片，再提交本张",true);
  // Retain mistakes and omissions as measured. Do not use training-quality validation here.
  const active_ms=Math.max(1,Math.round(active())),pause_ms=Math.round(trial.pause),wait_ms=Math.round(trial.wait);
  const record={uid:task.uid,annotator:op,revision:0,condition:task.condition,regions:structuredClone(regions),confirmed:true,
                active_ms,pause_ms,wait_ms,total_ms:active_ms+pause_ms+wait_ms,pauses:trial.pauses,restores:trial.restores};
  busy=true;trial.running=false;enable();$("stopClock").disabled=true;
  offline.done.set(task.uid,record);offline.backedUp=false;
  await cacheSerial;
  try{localStorage.setItem(offline.cacheKey,b64(await resultFile()));localStorage.removeItem(cachedKey());}
  catch{alert("缓存不可用，请先导出进度备份。");}
  dirty=false;busy=false;counts();
  message("本张已保存，可导出累计进度。");
  await load(0);
}
async function downloadStudy(){
  if(!offline.done.size)return;
  const url=URL.createObjectURL(new Blob([await resultFile()],{type:"application/octet-stream"}));
  const a=document.createElement("a");a.href=url;
  a.download="NutriLoop-"+op+"-timing-"+offline.meta.id.slice(0,8)+"-"+offline.done.size+".nlreturn";
  document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),5000);
  offline.backedUp=true;
  message("已请求导出，离开前请在下载目录核对文件。");
}
function installStudy(){
  const gate=document.createElement("dialog");gate.id="studyGate";
  gate.innerHTML='<small id="trialHdr"></small><h2 id="trialTitle"></h2><p id="trialInfo"></p><button class="primary" id="beginTrial">开始计时</button><button id="gateExport">导出已完成的进度</button>';
  gate.oncancel=e=>e.preventDefault();document.body.append(gate);
  const timer=document.createElement("span");timer.id="clock";timer.textContent="00:00";
  const pause=document.createElement("button");pause.id="stopClock";pause.textContent="暂停";pause.disabled=true;pause.onclick=pauseTrial;
  $("skip").before(timer,pause);
  $("beginTrial").onclick=startTrial;$("gateExport").onclick=downloadStudy;$("switch").onclick=downloadStudy;
  document.addEventListener("visibilitychange",()=>{if(document.hidden)pauseTrial();});
  window.addEventListener("pagehide",pauseTrial);
  window.onbeforeunload=e=>{if(trial?.begun||!offline.backedUp){e.preventDefault();e.returnValue="";}};
  setInterval(()=>{if(trial?.running)$("clock").textContent=formatTime(active());},250);
  setInterval(()=>{if(trial?.running)storeDraft();},1500);
}
