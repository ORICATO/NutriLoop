"use strict";
const $=id=>document.getElementById(id);
const main=$("canvas"),ctx=main.getContext("2d"),crop=$("crop"),detail=crop.getContext("2d");
const names=["能量","蛋白质","脂肪","碳水化合物","钠"];
const tags={table:"整表范围",basis:"计量基准",name:"名称",amount:"含量与单位",reference_pct:"NRV%"};
const colors={table:"#087965",basis:"#744dcc",name:"#1968b7",amount:"#c65e10",reference_pct:"#b03678"};
let mode="",op="",task=null,pic=null,idx=0,available=0,loaded=false,busy=false,dirty=false;
let entries=[],focus="table",history=[],pan=false,pressSpace=false,drag=null,single=false,seq=5;
let w=0,h=0,scale=1,tx=0,ty=0;
let editReview=false;
function editable(){return mode==="label"||(mode==="review"&&editReview);}
function message(s,bad=false){$("message").textContent=s;$("message").classList.toggle("error",bad);}
// BEGIN ONLINE TRANSPORT
function counts(c){$("status").textContent=`待标 ${c.new}　　退回 ${c.returned}　　待复核 ${c.submitted}　　已通过 ${c.approved} / ${c.total}`;}
async function call(path,data){
  const res=await fetch("/work/"+path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});
  const body=await res.json().catch(()=>({}));
  if(!res.ok)throw Error(body.detail||"本机服务未能保存，请保留页面再重试");
  return body;
}
function connectDesk(){
  fetch("/work/counts").then(r=>r.json()).then(data=>{
    counts(data);
    if(data.local_actor){
      for(const b of document.querySelectorAll("[data-op]"))b.hidden=b.dataset.op!==data.local_actor;
      $("who").querySelector("p").textContent="本机处理 01 的初标和交叉复核。02、03 使用各自的离线包。上方为全组进度，进入后只显示分配给你的任务。";
    }
  }).catch(()=>message("服务未就绪",true));
}
// END ONLINE TRANSPORT
function current(){return entries.find(r=>r.region_id===focus);}
function enable(){
  const blocked=busy||!loaded;
  for(const id of ["submit","return","confirm","reason","add","clearBox","unreadable","table","fit","tableView","focus","more","less","draw","hand","boxes"])$(id).disabled=blocked;
  $("undo").disabled=blocked||!history.length;
  $("skip").disabled=busy||available<2;$("switch").disabled=busy;
  $("unreadable").disabled=blocked||!current()?.row_id||!current()?.row_id.startsWith("extra");
  $("draw").disabled=!editable()||blocked;
  if(editReview)refreshDiff();
  for(const el of document.querySelectorAll(".cell input,.remove"))el.disabled=blocked;
}
function checkpoint(){
  history.push(structuredClone(entries));if(history.length>60)history.shift();
  dirty=true;$("confirm").checked=false;$("undo").disabled=false;
}
function blank(id,kind,row=null){return {region_id:id,kind,row_id:row,basis_id:row?"basis":null,box:null,text:"",readability:"readable"};}
function defaultRow(no){
  const extra=no>5,row=(extra?"extra":"r")+no;
  const ref=task?.regions.find(r=>r.kind==="basis")?.region_id||"basis";
  return [blank("n"+no,"name",row),blank("a"+no,"amount",row),blank("p"+no,"reference_pct",row)].map(r=>({...r,basis_id:ref}));
}
function normalize(record){
  // Label Studio's region IDs are independent of their semantic classes.
  const raw=["table","basis"].map(kind=>blank(record.regions.find(r=>r.kind===kind)?.region_id||kind,kind));
  for(let i=1;i<=5;i++)raw.push(...defaultRow(i));
  for(const r of record.regions){
    const i=raw.findIndex(x=>x.region_id===r.region_id);
    if(i>=0)raw[i]=structuredClone(r);
    else raw.push(structuredClone(r));
  }
  seq=Math.max(5,...raw.map(r=>parseInt(r.region_id.slice(1),10)||0));
  for(const r of raw.filter(r=>r.row_id&&r.row_id.startsWith("extra"))){
    for(const n of defaultRow(Number(r.row_id.slice(5))))if(!raw.some(x=>x.region_id===n.region_id))raw.push(n);
  }
  return raw;
}
function cell(r,placeholder){
  const wrap=document.createElement("div");
  wrap.className="cell";wrap.dataset.region=r.region_id;wrap.style.setProperty("--color",colors[r.kind]);
  const input=document.createElement("input");input.type="text";input.maxLength=130;
  input.autocomplete="off";input.readOnly=!editable();
  input.value=r.text;input.placeholder=r.readability==="unreadable"?"不可读":placeholder;
  input.ariaLabel=(r.row_id||"")+" "+tags[r.kind];
  input.onfocus=()=>select(r.region_id);
  input.onbeforeinput=()=>checkpoint();
  input.oninput=()=>{r.text=input.value;r.readability="readable";dirty=true;$("confirm").checked=false;decorations();};
  input.onkeydown=e=>{
    if(e.key==="Enter"&&!e.isComposing){
      e.preventDefault();const inputs=[...document.querySelectorAll(".cell input")];
      inputs[inputs.indexOf(input)+1]?.focus();
    }
  };
  wrap.onclick=()=>{input.focus();select(r.region_id);};
  wrap.append(input);return wrap;
}
function layout(){
  $("table").dataset.region=entries.find(r=>r.kind==="table")?.region_id||"table";
  const basis=entries.find(x=>x.kind==="basis");
  $("header").replaceChildren(...(basis?[cell(basis,"每100克 / 每份（重量）")]:[]));
  $("rows").replaceChildren();
  for(const n of entries.filter(r=>r.kind==="name")){
    const row=document.createElement("div");row.className="gridRow";
    const i=Number(n.region_id.slice(1))-1;
    const cols=["name","amount","reference_pct"].map(kind=>entries.find(r=>r.row_id===n.row_id&&r.kind===kind));
    if(!cols.every(Boolean))continue;
    row.append(cell(n,names[i]||"其他营养素"),cell(cols[1],"含量和单位"),cell(cols[2],"百分比"));
    if(i>=5 && editable()){
      const b=document.createElement("button");b.className="remove";b.title="移除附加行";b.textContent="×";
      b.onclick=()=>{checkpoint();entries=entries.filter(t=>t.row_id!==n.row_id);focus=entries[0].region_id;layout();draw();};
      row.append(b);
    }
    $("rows").append(row);
  }
  decorations();enable();
}
function decorations(){
  let count=0;
  for(const el of document.querySelectorAll("[data-region]")){
    const r=entries.find(x=>x.region_id===el.dataset.region);
    el.classList.toggle("filled",!!r?.box);
    el.classList.toggle("on",el.dataset.region===focus);
    el.classList.toggle("bad",r?.readability==="unreadable");
    if(r?.box)count++;
  }
  $("pos").textContent=count+" 个框";
  if(editReview)refreshDiff();
}
function select(id){
  focus=id;
  if(editable())setPan(false);
  decorations();draw();enable();
  $("unreadable").textContent=current()?.readability==="unreadable"?"恢复可读":"不可读";
}
function setPan(on){
  pan=on;$("hand").classList.toggle("selected",pan);$("draw").classList.toggle("selected",!pan);
  main.classList.toggle("pan",pan||pressSpace);
}
function fit(box){
  if(!pic)return;
  w=main.clientWidth;h=main.clientHeight;
  const [a,b,c,d]=box||[0,0,pic.naturalWidth,pic.naturalHeight];
  scale=Math.min(10,(w-54)/(c-a),(h-94)/(d-b));
  tx=w/2-(a+c)*scale/2;ty=(h-46)/2-(b+d)*scale/2;draw();
}
function viewport(){
  const t=entries.find(r=>r.kind==="table");
  fit(t?.box);
}
function canvasSize(canvas,c){
  const d=window.devicePixelRatio||1;
  canvas.width=Math.round(canvas.clientWidth*d);canvas.height=Math.round(canvas.clientHeight*d);
  c.setTransform(d,0,0,d,0,0);
}
function draw(){
  canvasSize(main,ctx);canvasSize(crop,detail);
  const selected=current();
  $("cropInfo").textContent=pic&&!selected?.box?"在原图上拖动，框住「"+(tags[selected?.kind]||"目标")+"」":"";
  if(!pic)return;
  w=main.clientWidth;h=main.clientHeight;
  ctx.translate(tx,ty);ctx.scale(scale,scale);ctx.drawImage(pic,0,0);
  for(const r of [...entries.filter(r=>r!==selected),selected]){
    if(!r?.box||(single&&r!==selected))continue;
    const [a,b,c,d]=r.box;
    ctx.strokeStyle=colors[r.kind];ctx.lineWidth=(r===selected?3:1.55)/scale;
    if(r===selected){ctx.fillStyle=colors[r.kind]+"21";ctx.fillRect(a,b,c-a,d-b);}
    ctx.strokeRect(a,b,c-a,d-b);
    if(r===selected&&editable()){
      ctx.fillStyle=colors[r.kind];
      for(const [x,y] of [[a,b],[a,d],[c,d],[c,b]])ctx.fillRect(x-4/scale,y-4/scale,8/scale,8/scale);
    }
  }
  if(drag?.box){const [x,y,a,b]=drag.box;ctx.strokeStyle="#fff";ctx.setLineDash([5/scale,3/scale]);ctx.lineWidth=2/scale;ctx.strokeRect(x,y,a-x,b-y);}
  if(selected?.box){
    const [a,b,c,d]=selected.box;
    const sw=c-a,sh=d-b,ratio=Math.min((crop.clientWidth-12)/sw,(crop.clientHeight-12)/sh);
    detail.drawImage(pic,a,b,sw,sh,(crop.clientWidth-sw*ratio)/2,(crop.clientHeight-sh*ratio)/2,sw*ratio,sh*ratio);
  }
  $("scale").textContent=Math.round(scale*100)+"%";
}
function magnify(mult,x=w/2,y=h/2){
  if(!pic)return;
  const ns=Math.min(24,Math.max(.02,scale*mult));
  tx=x-(x-tx)*ns/scale;ty=y-(y-ty)*ns/scale;scale=ns;draw();
}
function point(e){
  const rect=main.getBoundingClientRect();
  return [Math.max(0,Math.min(task.width,Math.round((e.clientX-rect.left-tx)/scale))),
          Math.max(0,Math.min(task.height,Math.round((e.clientY-rect.top-ty)/scale)))];
}
main.onwheel=e=>{e.preventDefault();const r=main.getBoundingClientRect();magnify(e.deltaY<0?1.2:1/1.2,e.clientX-r.left,e.clientY-r.top);};
main.onpointerdown=e=>{
  if(!loaded||busy||drag)return;
  const [x,y]=point(e);let base=[x,y];
  if(current()?.box){
    const [a,b,c,d]=current().box;
    for(const [p,q,u,v] of [[a,b,c,d],[a,d,c,b],[c,b,a,d],[c,d,a,b]])
      if(Math.hypot(x-p,y-q)*scale<10)base=[u,v];
  }
  main.setPointerCapture(e.pointerId);
  drag={id:e.pointerId,x:e.clientX,y:e.clientY,tx,ty,base,pan:!editable()||pan||pressSpace||e.button!==0};
};
main.onpointermove=e=>{
  if(e.pointerId!==drag?.id)return;
  if(drag.pan){tx=drag.tx+e.clientX-drag.x;ty=drag.ty+e.clientY-drag.y;}
  else drag.box=[...drag.base,...point(e)];
  draw();
};
main.onpointerup=e=>{
  if(e.pointerId!==drag?.id)return;
  if(Math.hypot(e.clientX-drag.x,e.clientY-drag.y)<4){
    const [x,y]=point(e);
    const target=entries.filter(r=>r.box&&x>=r.box[0]&&x<=r.box[2]&&y>=r.box[1]&&y<=r.box[3])
       .sort((a,b)=>area(a.box)-area(b.box))[0];
    if(target)select(target.region_id);
  } else if(drag.box&&current()){
    const [a,b,c,d]=drag.box;
    if(Math.abs(c-a)>=3&&Math.abs(d-b)>=3){
      checkpoint();current().box=[Math.min(a,c),Math.min(b,d),Math.max(a,c),Math.max(b,d)];
    }
  }
  drag=null;decorations();draw();
};
function area(r){return (r[2]-r[0])*(r[3]-r[1]);}
main.onpointercancel=()=>{drag=null;draw();};
function canLeave(){return !dirty||confirm("这一张还未提交，确定放弃本张修改吗？");}
async function load(index=0){
  if(!op||busy)return;
  busy=true;pic=null;loaded=false;dirty=false;drag=null;history=[];entries=[];focus="table";enable();draw();
  $("empty").textContent="正在加载…";$("empty").hidden=false;$("ret").hidden=true;$("confirm").checked=false;$("reason").value="";
  try{
    const data=await call("next",{operator:op,mode,index});
    counts(data.counts);task=data.task;available=data.available;idx=data.index||0;
    $("queue").textContent=`可处理 ${available} 张`;
    $("ident").textContent=task?task.uid+" · "+task.width+" × "+task.height:"当前无图";
    if(!task){
      $("empty").textContent=data.counts.approved===data.counts.total?"全部已通过，请通知负责人核验封存":"当前编号没有可处理的任务，换人或切换工作类型后继续。";
      layout();return;
    }
    entries=normalize(task);focus=entries[0].region_id;layout();
    if(task.message){$("ret").hidden=false;$("ret").textContent="复核意见　"+task.message;}
    const newPic=new Image();newPic.src=task.image;
    await newPic.decode();
    if(newPic.naturalWidth!==task.width||newPic.naturalHeight!==task.height)throw Error("图像尺寸与任务不符");
    pic=newPic;loaded=true;$("empty").hidden=true;setPan(!editable());viewport();draw();
    if(editReview)resumeReview();
  }catch(e){message(e.message,true);$("empty").textContent="加载失败，请切换成员或刷新重试";}finally{busy=false;enable();}
}
// A crossed pair can be caused by a misplaced name even when the API flags
// the amount column. Compare all three orders before recommending a box.
// This only highlights a possible cause. It never changes submitted geometry.
function rowHint(){
  const kinds=["name","amount","reference_pct"];
  const complete=entries.filter(r=>r.kind==="name"&&r.box).map(name=>
    kinds.map(k=>entries.find(r=>r.kind===k&&r.row_id===name.row_id&&r.box))
  ).filter(row=>row.every(Boolean));
  if(complete.length<2)return null;
  const ranks=kinds.map((_,k)=>{
    const cy=i=>complete[i][k].box[1]+complete[i][k].box[3];
    const order=complete.map((_,i)=>i).sort((a,b)=>cy(a)-cy(b));
    if(order.some((idx,i)=>i>0&&cy(idx)===cy(order[i-1])))return null;
    return complete.map((_,i)=>order.indexOf(i));
  });
  if(ranks.some(x=>x===null))return null;
  const suspect=kinds.findIndex((_,i)=>ranks[(i+1)%3].join()===ranks[(i+2)%3].join()
    &&ranks[i].join()!==ranks[(i+1)%3].join());
  if(suspect<0)return null;
  const dist=ranks[suspect].map((v,i)=>Math.abs(v-ranks[(suspect+1)%3][i]));
  const peak=Math.max(...dist);
  const rows=complete.filter((_,i)=>dist[i]===peak);
  const label=rows.map(row=>"「"+row[0].text+"」").join("、");
  return {id:rows[0][suspect].region_id,
    text:label+["蓝色名称框","橙色含量框","粉色百分比框"][suspect]+"与另两列顺序不符，请看放大图后核对或重画。"};
}
async function send(accept){
  if(busy||!task||!loaded)return;
  if(accept&&!$("confirm").checked)return message("请先对图核对每一行，确认后再提交",true);
  const body={operator:op,uid:task.uid,revision:task.revision};
  if(mode==="review"){
    body.accept=accept;body.message=$("reason").value.trim();
    if(!accept&&!body.message)return message("请写明具体的退回原因",true);
    if(editReview&&!accept&&changedRegions().size&&!confirm("退回仅保存原因，不采用当前框和文字修改。确认退回吗？"))return;
  }
  if(editable()&&accept){
    body.confirmed=true;body.regions=[];
    for(const r of entries){
      if(!r.box&&!r.text&&r.row_id?.startsWith("extra")&&r.kind==="reference_pct")continue;
      if(!r.box||(!r.text.trim()&&r.readability==="readable"&&r.kind!=="table")){
        select(r.region_id);return message((r.row_id||"")+" "+tags[r.kind]+" 缺框或缺文字，请补全",true);
      }
      body.regions.push(r);
    }
  }
  busy=true;enable();
  try{
    const old=task.uid;
    const data=await call(mode,body);
    counts(data.counts);dirty=false;busy=false;
    message(editReview?old+(accept?" 通过已保存":" 退回原因已保存")+"，请记得导出进度":old+(mode==="label"?" 已提交，等待另一成员复核":accept?" 已通过独立复核":" 已退回原标注者"));
    await load(0);
  }catch(e){
    if(editable()&&e.message.includes("上下顺序冲突")){
      const hint=rowHint();
      if(hint){
        select(hint.id);
        document.querySelector("[data-region].on")?.scrollIntoView({block:"nearest"});
        message(hint.text,true);
      }else message("行顺序有冲突，请比较蓝色名称框、橙色含量框、粉色百分比框的上下顺序。",true);
    }else message(e.message,true);
  }
  finally{busy=false;enable();}
}
function enter(m){
  mode=m;$("who").close();const label=mode==="label";
  $("role").textContent=label?"初标 / 修订":"独立复核";
  $("title").textContent=label?"核对框和表内原文":"对照原图，逐行检查";
  $("tip").textContent=label?"点单元格选择区域，在左图重画或拖动角点。空格拖图，滚轮放大。":"复核时不能改动他人的结果。发现任一错误请填写具体原因并退回。";
  $("switch").textContent="成员 "+op+" · 切换";
  $("edit").hidden=!editable();$("reason").hidden=label;$("return").hidden=label;
  $("submit").textContent=label?"提交标注":"复核通过";
  message(label?"仅提交成功后保存。切换成员前请提交。":"请核对图片、文字、单位和行号。");
  load();
}
$("switch").onclick=()=>{
  if(!canLeave())return;
  op="";task=null;entries=[];history=[];pic=null;loaded=false;dirty=false;layout();draw();
  $("doLabel").disabled=$("doReview").disabled=true;
  document.querySelectorAll("[data-op]").forEach(b=>b.classList.remove("selected"));
  $("who").showModal();
};
$("who").oncancel=e=>e.preventDefault();
document.querySelectorAll("[data-op]").forEach(b=>b.onclick=()=>{
  op=b.dataset.op;document.querySelectorAll("[data-op]").forEach(t=>t.classList.toggle("selected",b===t));
  $("doLabel").disabled=$("doReview").disabled=false;
});
$("doLabel").onclick=()=>enter("label");$("doReview").onclick=()=>enter("review");
$("submit").onclick=()=>send(true);$("return").onclick=()=>send(false);
$("fit").onclick=()=>fit();$("tableView").onclick=viewport;$("focus").onclick=()=>fit(current()?.box);
$("less").onclick=()=>magnify(1/1.5);$("more").onclick=()=>magnify(1.5);
$("draw").onclick=()=>setPan(false);$("hand").onclick=()=>setPan(true);
$("table").onclick=()=>select($("table").dataset.region);
$("skip").onclick=()=>{if(canLeave())load((idx+1)%available);};
$("help").onclick=()=>$("guide").showModal();$("close").onclick=()=>$("guide").close();
$("boxes").onclick=()=>{single=!single;$("boxes").textContent=single?"显示所有框":"隐藏其他框";draw();};
$("add").onclick=()=>{
  if(!editable()||!loaded)return;
  checkpoint();
  // Undo can restore rows created after the last reset. Never reuse their IDs.
  do{seq++;}while(entries.some(r=>r.row_id==="extra"+seq||r.region_id==="n"+seq));
  entries.push(...defaultRow(seq));layout();
  $("rows").lastElementChild.querySelector("input").focus();
};
$("unreadable").onclick=()=>{
  const r=current();if(!editable()||!r||!r.row_id?.startsWith("extra"))return;
  checkpoint();r.readability=r.readability==="readable"?"unreadable":"readable";r.text="";layout();select(r.region_id);
};
$("clearBox").onclick=()=>{if(editable()&&current()){checkpoint();current().box=null;decorations();draw();}};
$("undo").onclick=()=>{if(history.length){entries=history.pop();if(!current())focus=entries[0].region_id;dirty=true;$("confirm").checked=false;layout();draw();}};
window.onkeydown=e=>{if(e.code==="Space"&&!["INPUT","TEXTAREA","BUTTON"].includes(e.target.tagName)){e.preventDefault();pressSpace=true;main.classList.add("pan");}};
window.onkeyup=e=>{if(e.code==="Space"){pressSpace=false;setPan(pan);}};
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue="";}};
new ResizeObserver(draw).observe($("stage"));
new ResizeObserver(draw).observe($("crop"));
enable();$("who").showModal();connectDesk();
