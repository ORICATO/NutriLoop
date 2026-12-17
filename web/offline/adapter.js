// File-only transport. Authentication is required before reading texts or pixels.
const utf8=new TextEncoder(), textDecoder=new TextDecoder("utf-8",{fatal:true});
const offline={meta:null,key:null,file:null,start:0,done:new Map(),cacheKey:"",image:null,backedUp:true,edit:null};
const encodeBytes=s=>utf8.encode(s);
function concatBytes(...arrays){
  let at=0;const out=new Uint8Array(arrays.reduce((n,a)=>n+a.length,0));
  for(const a of arrays){out.set(a,at);at+=a.length;}
  return out;
}
function b64(bytes){
  let binary="";for(let i=0;i<bytes.length;i+=16000)binary+=String.fromCharCode(...bytes.slice(i,i+16000));
  return btoa(binary);
}
function un64(str){return Uint8Array.from(atob(str),ch=>ch.charCodeAt(0));}
async function decrypt(blob,aad,key=offline.key){
  const decoded=await crypto.subtle.decrypt({name:"AES-GCM",iv:blob.slice(0,12),additionalData:encodeBytes(aad)},key,blob.slice(12));
  return new Uint8Array(decoded);
}
async function encrypt(payload,aad){
  const iv=crypto.getRandomValues(new Uint8Array(12));
  const result=await crypto.subtle.encrypt({name:"AES-GCM",iv,additionalData:encodeBytes(aad)},offline.key,payload);
  return concatBytes(iv,new Uint8Array(result));
}
async function resultFile(){
  const {id,actor,mode,split}=offline.meta;
  const body={id,actor,mode,split,items:[...offline.done.values()]};
  return concatBytes(encodeBytes("NLRT02"+actor),await encrypt(encodeBytes(JSON.stringify(body)),"NutriLoop/M2/result-v2"));
}
async function readResult(bytes){
  const {id,actor,mode,split,tasks}=offline.meta;
  if(textDecoder.decode(bytes.slice(0,8))!=="NLRT02"+actor)throw Error("进度文件不属于这位成员");
  const parsed=JSON.parse(textDecoder.decode(await decrypt(bytes.slice(8),"NutriLoop/M2/result-v2")));
  if(parsed.actor!==actor||parsed.id!==id||parsed.mode!==mode||parsed.split!==split)throw Error("进度文件不属于这一批任务");
  const restored=new Map();
  for(const row of parsed.items){
    if(!tasks.some(t=>t.uid===row.uid&&t.revision===row.revision)||restored.has(row.uid))throw Error("进度内容与任务不一致");
    restored.set(row.uid,row);
  }
  return restored;
}
async function unlock(){
  const file=$("packet").files[0],resume=$("resume").files[0],pass=$("pin").value.trim();
  if(!file||!pass)throw Error("请先选择任务文件并输入自己的口令");
  if(!window.crypto?.subtle||!window.structuredClone)throw Error("请完整解压后用新版 Chrome 或 Edge 打开 START.html");
  if(!/^[A-Za-z0-9_-]{43}$/.test(pass))throw Error("口令应有 43 位字符，请复制完整口令");
  const raw=un64(pass.replace(/-/g,"+").replace(/_/g,"/")+"=");
  if(b64(raw).replace(/\+/g,"-").replace(/\//g,"_").replace(/=+$/g,"")!==pass)throw Error("口令格式不符");
  const key=await crypto.subtle.importKey("raw",raw,"AES-GCM",false,["encrypt","decrypt"]);
  const prefix=new Uint8Array(await file.slice(0,10).arrayBuffer());
  if(prefix.length!==10||textDecoder.decode(prefix.slice(0,6))!=="NLPK02")throw Error("请选择同一文件夹中的 tasks.nlpack");
  const n=new DataView(prefix.buffer).getUint32(6,true);
  if(n>8*1024*1024||n+10>file.size)throw Error("文件不完整，请重新解压");
  const head=new Uint8Array(await file.slice(10,10+n).arrayBuffer());
  const meta=JSON.parse(textDecoder.decode(await decrypt(head,"NutriLoop/M2/header-v2",key)));
  if(!["02","03"].includes(meta.actor)||!["label","review"].includes(meta.mode)||!meta.tasks.length)throw Error("任务批次不正确");
  if(10+n+meta.tasks.reduce((s,t)=>s+t.length,0)!==file.size)throw Error("任务文件有缺失，请重新解压");
  Object.assign(offline,{file,meta,key,start:10+n,cacheKey:"nlm2-"+meta.id,done:new Map()});
  let cache=null;
  try{cache=localStorage.getItem(offline.cacheKey);}catch{}
  if(resume){
    if(resume.size>12*1024*1024)throw Error("进度文件过大");
    offline.done=await readResult(new Uint8Array(await resume.arrayBuffer()));
  }else if(cache){offline.done=await readResult(un64(cache));}
  $("pin").value="";
  op=meta.actor;
  editReview=meta.mode==="review"&&meta.edit_review===true;
  if(editReview)installReview();
  enter(meta.mode);
  $("switch").textContent="导出进度";
  $("submit").textContent=meta.mode==="label"?"保存本张并继续":"确认通过并继续";
  $("role").textContent="成员 "+op+(meta.mode==="label"?" · 初标":" · 复核");
  if(editReview){
    $("title").textContent="核对并修正原稿";
    $("tip").textContent="点单元格修改文字，在左图重画或拖动角点。滚轮放大，按住空格拖图。";
    $("reason").placeholder="备注选填。读不清时写明图片中的具体问题后退回。";
    $("submit").textContent="确认通过并保存";
    $("return").textContent="存为退回";
  }
  $("message").textContent="当前为离线版，保存后还需导出回传文件。";
  $("resumePick").disabled=false;
  regenerateChoices();
}
function regenerateChoices(){
  const picker=$("resumePick");
  picker.replaceChildren(new Option("修改已保存",""));
  for(const [k,v] of offline.done)picker.add(new Option(k+(editReview?(v.accept?" · 通过":" · 退回"):""),k));
}
function counts(){
  if(!offline.meta)return;
  $("status").textContent="成员 "+op+"　已保存 "+offline.done.size+" / "+offline.meta.tasks.length;
  if(editReview){
    const yes=[...offline.done.values()].filter(r=>r.accept).length;
    $("status").textContent+="　通过 "+yes+" · 退回 "+(offline.done.size-yes);
  }
}
// Compare with the encrypted package's immutable source, never a later saved draft.
function originalRegions(){
  return offline.meta?.tasks.find(t=>t.uid===task?.uid)?.regions||[];
}
function changedRegions(){
  const raw=originalRegions();
  const before=new Map(raw.map(r=>[r.region_id,r]));
  const changed=new Set();
  for(const r of entries){
    const orig=before.get(r.region_id);
    if(orig){
      if(r.text!==orig.text||r.readability!==orig.readability||JSON.stringify(r.box)!==JSON.stringify(orig.box))changed.add(r.region_id);
    }else if(r.box||r.text||r.readability==="unreadable")changed.add(r.region_id);
    before.delete(r.region_id);
  }
  for(const k of before.keys())changed.add(k);
  return changed;
}
function refreshDiff(){
  const changed=changedRegions(),raw=originalRegions().find(r=>r.region_id===focus);
  $("changeCount").textContent="已改 "+changed.size+" 处";
  $("originText").textContent=!task?"":!raw?"新增区域":raw.kind==="table"?"原稿 · 整表范围":"原稿 · "+(raw.text||"不可读");
  $("originText").title=raw?.box?"原框（像素） "+raw.box.join("，"):"";
  $("resetSelected").disabled=busy||!loaded||!raw||!changed.has(focus);
  $("resetOriginal").disabled=busy||!loaded||!history.length&&!changed.size;
  for(const el of document.querySelectorAll("[data-region]"))el.classList.toggle("changed",changed.has(el.dataset.region));
}
function installReview(){
  const bar=document.createElement("div");
  bar.id="changes";
  bar.innerHTML='<strong id="changeCount"></strong><span id="originText"></span><button id="resetSelected">还原此格</button><button id="resetOriginal">还原整张</button>';
  $("edit").after(bar);
  $("resetSelected").onclick=()=>{
    const raw=originalRegions().find(r=>r.region_id===focus);
    if(!raw||!loaded||busy)return;
    checkpoint();entries=entries.map(r=>r.region_id===focus?structuredClone(raw):r);layout();draw();
  };
  $("resetOriginal").onclick=()=>{
    if(!loaded||busy||!confirm("还原到本张分发时的原稿？可点「撤销」撤回。"))return;
    checkpoint();entries=normalize({regions:originalRegions()});focus=entries[0].region_id;layout();viewport();
  };
  $("reason").oninput=()=>{dirty=true;};
  const rules=$("guide").querySelectorAll("li");
  rules[2].textContent="本包显示已提交的初标稿。核对五项和附加行。附加行缺百分比可留空。原图无法确认时请写明原因并存为退回。";
  rules[4].textContent="橙色标记指已修改的格。还原此格或整张可以找回原稿。确认通过会保存修改，退回只保存原因。右上角可重新打开已保存的图片，改完需要再次确认并重新导出。";
}
function resumeReview(){
  const saved=offline.done.get(task.uid);
  $("reason").value=saved?.message||"";
  if(saved)message("上次已存为"+(saved.accept?"通过":"退回")+"，修改后请重新保存并导出。");
  refreshDiff();
}
function checkLocal(rows){
  const compact=s=>s.normalize("NFKC").replace(/\s/g,"");
  const header=rows.find(r=>r.kind==="basis"),table=rows.find(r=>r.kind==="table");
  const basis=compact(header.text).replace(/^每(?:一)?百/,"每100").replace(/^每份:/,"每份");
  if(basis!=="每份"){
    const m=basis.match(/^每(份)?\(?(\d+(?:\.\d+)?)(克|公克|g|毫升|ml)(?:\((克|公克|g|毫升|ml)\))?\)?$/i);
    const unit=s=>/^(毫升|ml)$/i.test(s)?"ml":"g";
    if(!m||(basis.match(/\(/g)||[]).length!==(basis.match(/\)/g)||[]).length||
      Number(m[2])<=0||(!m[1]&&Number(m[2])!==100)||(m[4]&&unit(m[3])!==unit(m[4])))
      throw Error("基准应为每100克、每100毫升或每份。请核实原图上的份量和单位。");
  }
  const cy=r=>(r.box[1]+r.box[3])/2, cx=r=>(r.box[0]+r.box[2])/2;
  for(const r of rows){
    if(!r.box||r.box[0]<0||r.box[1]<0||r.box[2]>task.width||r.box[3]>task.height||r.box[2]<=r.box[0]||r.box[3]<=r.box[1])throw Error("存在空框或越界区域");
    if(cx(r)<table.box[0]||cx(r)>table.box[2]||cy(r)<table.box[1]||cy(r)>table.box[3])throw Error("文字区域超出整表，请先调整整表范围");
    if(["basis","amount","reference_pct"].includes(r.kind)&&/\d\s+\d/.test(r.text.normalize("NFKC")))throw Error("数字中间存在空格，请确认是否漏掉小数点");
  }
  const lines=rows.filter(r=>r.kind==="name").sort((a,b)=>cy(a)-cy(b));
  for(const kind of ["amount","reference_pct"]){
    const column=lines.map(r=>rows.find(c=>c.row_id===r.row_id&&c.kind===kind)).filter(Boolean);
    if(column.some((r,i)=>i>0&&cy(r)<=cy(column[i-1])))throw Error("同行标记与上下顺序冲突");
  }
  const aliases={"熱量":"能量","热量":"能量","蛋白質":"蛋白质","鈉":"钠"};
  const seen=new Set();
  for(const n of lines){
    const raw=compact(n.text),name=aliases[raw]||raw;
    if(!names.includes(name))continue;
    if(seen.has(name))throw Error("重复营养素名称："+name);
    seen.add(name);
    const group=rows.filter(r=>r.row_id===n.row_id);
    const q=group.find(r=>r.kind==="amount"),p=group.find(r=>r.kind==="reference_pct");
    if(!q||!p||group.some(r=>r.readability!=="readable"))throw Error(name+" 必须有完整的三格");
    if(!(cx(n)<cx(q)&&cx(q)<cx(p)))throw Error("请核对 "+name+" 的三列位置");
    const units={"千焦":"kj","千焦耳":"kj","千卡":"kcal","大卡":"kcal","毫克":"mg","克":"g","公克":"g"};
    const m=compact(q.text).toLowerCase().match(/^[=<>≤≥]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?([^()\d.,%<>≤≥]+)(?:\(([^()]+)\))?$/);
    const u=m&&(units[m[1]]||m[1]),allowed=name==="钠"?["mg"]:name==="能量"?["kj","kcal"]:["g"];
    if(!m||!allowed.includes(u)||(m[2]&&(units[m[2]]||m[2])!==u))throw Error(name+" 的数值或单位需要确认");
    if(!/^\d+(?:\.\d+)?%$/.test(compact(p.text)))throw Error(name+" 的参考值须保留 %");
  }
  if(seen.size!==5)throw Error("请核实能量、蛋白质、脂肪、碳水化合物和钠五行的名称");
}
async function call(path,body){
  const list=offline.meta.tasks;
  if(body.operator!==offline.meta.actor||mode!==offline.meta.mode)throw Error("当前编号或工作类型不符");
  if(path==="next"){
    if(offline.image)URL.revokeObjectURL(offline.image);
    const remaining=list.filter(t=>!offline.done.has(t.uid));
    const i=remaining.length?body.index%remaining.length:0;
    const raw=offline.edit?list.find(t=>t.uid===offline.edit):remaining[i];
    offline.edit=null;
    if(!raw)return {task:null,available:0,counts:{total:list.length,approved:list.length}};
    const bytes=new Uint8Array(await offline.file.slice(offline.start+raw.offset,offline.start+raw.offset+raw.length).arrayBuffer());
    const pixels=await decrypt(bytes,"NutriLoop/M2/photo-v2/"+offline.meta.id+"/"+raw.uid);
    const digest=[...new Uint8Array(await crypto.subtle.digest("SHA-256",pixels))].map(x=>x.toString(16).padStart(2,"0")).join("");
    if(digest!==raw.asset_sha256)throw Error("图片校验失败，请重新解压原始包");
    offline.image=URL.createObjectURL(new Blob([pixels],{type:"image/png"}));
    const previous=offline.done.get(raw.uid);
    return {task:{...raw,regions:previous?.regions||raw.regions,image:offline.image},index:i,
           available:remaining.length,counts:{total:list.length,approved:offline.done.size}};
  }
  if(!list.some(t=>t.uid===body.uid&&t.revision===body.revision)||path!==mode)throw Error("任务不属于此批次");
  if(mode==="label"||(editReview&&body.accept))checkLocal(body.regions);
  if(mode==="review"&&!body.accept&&!body.message.trim())throw Error("退回时请注明原因");
  offline.done.set(body.uid,structuredClone(body));
  offline.backedUp=false;regenerateChoices();counts();
  try{localStorage.setItem(offline.cacheKey,b64(await resultFile()));}
  catch{alert("浏览器不支持本地缓存，请立即点「导出进度」，离开前保存回传文件。");}
  return {counts:{total:list.length,approved:offline.done.size}};
}
async function downloadProgress(){
  if(!offline.done.size){message("还没有已保存的图片",true);return;}
  if(dirty&&!confirm("当前这一张的未保存修改不会导出。要只导出已保存的部分吗？"))return;
  const bytes=await resultFile(),a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([bytes],{type:"application/octet-stream"}));
  a.download="NutriLoop-"+op+"-"+mode+"-"+offline.meta.id.slice(0,8)+"-"+offline.done.size+".nlreturn";
  document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(a.href),3000);
  offline.backedUp=true;
  message(offline.done.size===offline.meta.tasks.length?
    "已触发下载，请核实 .nlreturn 文件，只将最后一份发给组长。":"请检查下载目录里的 .nlreturn 备份。完成全部图片后再导出最终稿发给组长。");
}
function connectDesk(){
  const dialog=$("who");
  dialog.innerHTML='<small>NutriLoop / 离线协作</small><h2>打开你的专属任务包</h2><p>无需联网。选择解压后的任务文件，粘贴组长单独发给你的口令。不要在聊天中发出图片或口令。</p><label>任务文件<input id="packet" type="file" accept=".nlpack"></label><label>专属口令<input id="pin" type="password" maxlength="60" autocomplete="off" placeholder="粘贴组长给你的完整口令"></label><details><summary>换电脑或恢复备份（可选）</summary><label>最近一次导出的 .nlreturn 文件<input id="resume" type="file" accept=".nlreturn"></label></details><p id="offlineError"></p><button class="primary" id="unlock">解锁任务</button>';
  $("unlock").onclick=async()=>{
    $("offlineError").textContent="正在校验…";$("unlock").disabled=true;
    try{await unlock();}catch(e){$("offlineError").textContent=e.name==="OperationError"?"口令不符或文件已改变，请使用本人的原包和口令。":e.message;}
    finally{$("unlock").disabled=false;}
  };
  const chooser=document.createElement("select");
  chooser.id="resumePick";chooser.disabled=true;chooser.ariaLabel="修改已保存任务";
  chooser.onchange=()=>{const uid=chooser.value;chooser.value="";if(uid&&!busy&&canLeave()){offline.edit=uid;load(0);}};
  $("switch").before(chooser);
  $("switch").onclick=()=>downloadProgress().catch(e=>message(e.message,true));
  window.onbeforeunload=e=>{if(dirty||!offline.backedUp){e.preventDefault();e.returnValue="";}};
}
