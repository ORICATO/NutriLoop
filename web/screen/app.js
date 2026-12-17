"use strict";
const $=id=>document.getElementById(id);
const canvas=$("canvas"), ctx=canvas.getContext("2d");
const conditions={clear:"清晰",small:"小字",glare:"反光",curve:"曲面 / 褶皱",tilt:"斜拍",dim:"暗光",other:"其他"};
const reasons={crop:"仅表格",foreign:"非中文表",multiple:"多表 / 多列",missing:"缺项",blur:"看不清",duplicate:"同款",private:"隐私",other:"其他"};
let items=[], current=0, person="", active=null, picture=null, edits=null, undoRecord=null;
let loading=0,busy=false,locked=false,zoom=1,tx=0,ty=0,drag=null,masking=false;
let visibleWidth=0,visibleHeight=0,scale=1;
const api=async(url,params={})=>{
  const resp=await fetch(url,params);
  if(!resp.ok)throw Error((await resp.json().catch(()=>({}))).detail || "请求未成功，请检查本机服务");
  return resp.json();
};
function notify(message,error=false){
  $("saved").textContent=message;
  $("saved").classList.toggle("bad",error);
}
function chips(id,labels,value,fn){
  const buttons=Object.entries(labels).map(([k,v])=>{
    const button=document.createElement("button");
    button.textContent=v;
    if(k===value)button.className="selected";
    button.onclick=()=>{if(edits&&!busy)fn(k);};
    return button;
  });
  $(id).replaceChildren(...buttons);
}
function options(){
  chips("conditions",conditions,edits?.condition,k=>{edits.condition=k;options();});
  chips("reasons",reasons,edits?.reason,k=>{edits.reason=k===edits.reason?"":k;options();});
  $("unmask").disabled=!edits?.masks.length;
}
function summary(s){
  $("kept").textContent=s.kept;$("target").textContent=" / "+s.target;
  $("progress").style.width=Math.min(100,s.kept*100/s.target)+"%";
  $("summary").textContent=`待筛 ${s.remaining}　·　待商量 ${s.later}　·　不合格 ${s.rejected}　·　共 ${s.total} 张`;
  locked=s.frozen;
  $("foot").textContent=locked?"已冻结，筛图结束":s.kept>=s.target?"已达到目标，可以停止筛图并核对分区":"仅记录筛图，不生成训练标签";
}
function disable(){
  for(const id of ["accept","reject","later","rotate","mask","more","less","fit","note"])
    $(id).disabled=busy||!picture||locked||!person;
  $("prev").disabled=busy||current<=0;
  $("next").disabled=busy||current>=items.length-1;
  $("undo").disabled=busy||!undoRecord||locked;
  for(const id of ["mode","find","person","switch"])$(id).disabled=busy;
}
async function refresh(focus){
  const n=++loading;
  try{
    const search=$("find").value.trim();
    const mode=search?"all":$("mode").value;
    const data=await api("/api/queue?mode="+mode+"&search="+encodeURIComponent(search));
    if(n!==loading)return;
    items=data.items;summary(data.summary);
    const idx=items.findIndex(i=>i.uid===focus);
    show(idx!==-1?idx:Math.min(current,items.length-1));
  }catch(e){notify(e.message,true);}
}
function show(idx){
  if(busy)return;
  current=Math.max(0,Math.min(idx,items.length-1));
  active=items[current]||null;picture=null;drag=null;masking=false;
  $("mask").classList.remove("selected");canvas.classList.remove("mask");
  $("load").hidden=false;
  $("load").textContent=locked?"分区已冻结，筛图入口关闭":active?"正在载入…":"队列为空，试试切换筛选条件";
  $("idTag").textContent=active?active.uid+"  ·  "+active.width+" × "+active.height:"";
  $("level").textContent=active?(active.revision?"上次处理 · 成员 "+active.operator:(active.priority?"优先复核":"补充候选")):"";
  $("pos").textContent=items.length?(current+1)+" / "+items.length:"0 / 0";
  $("note").value=active?.note||"";
  edits=active?payload(active):null;
  disable();options();draw();
  $("film").replaceChildren();
  if(!active||locked)return;
  const start=Math.max(0,Math.min(current-3,items.length-7));
  for(let i=start;i<Math.min(start+7,items.length);i++){
    const btn=document.createElement("button"),img=new Image();
    btn.title=items[i].uid;btn.ariaLabel="查看 "+items[i].uid;
    img.src="/api/img/"+items[i].uid+"?small=true";img.alt=items[i].uid;
    btn.append(img);btn.classList.toggle("selected",i===current);
    btn.onclick=()=>show(i);$("film").append(btn);
  }
  const wanted=active,img=new Image();
  img.onload=()=>{
    if(active!==wanted)return;
    if(img.naturalWidth!==wanted.width||img.naturalHeight!==wanted.height){$("load").textContent="图片尺寸不符，请勿提交";return;}
    picture=img;$("load").hidden=true;reset();disable();
  };
  img.onerror=()=>{if(active===wanted)$("load").textContent="读图失败，请刷新页面。当前记录未修改";};
  img.src="/api/img/"+wanted.uid;
}
function payload(row){
  return {operator:person,revision:row.revision,decision:row.decision,condition:row.condition,
          reason:row.reason,turns:row.turns,masks:structuredClone(row.masks),note:row.note};
}
function draw(){
  const ratio=window.devicePixelRatio || 1;
  visibleWidth=canvas.clientWidth;visibleHeight=canvas.clientHeight;
  canvas.width=Math.round(visibleWidth*ratio);canvas.height=Math.round(visibleHeight*ratio);
  ctx.setTransform(ratio,0,0,ratio,0,0);
  if(!picture)return;
  const swapped=edits.turns%2;
  const w=picture.naturalWidth,h=picture.naturalHeight;
  scale=Math.min((visibleWidth-18)/(swapped?h:w),(visibleHeight-78)/(swapped?w:h))*zoom;
  ctx.translate(visibleWidth/2+tx,(visibleHeight-53)/2+ty);
  ctx.rotate(edits.turns*Math.PI/2);ctx.scale(scale,scale);ctx.translate(-w/2,-h/2);
  ctx.drawImage(picture,0,0);
  ctx.fillStyle="#10171c";
  for(const [a,b,c,d] of edits.masks)ctx.fillRect(a,b,c-a,d-b);
  if(drag?.box){const [a,b,c,d]=drag.box;ctx.fillStyle="#172f3dbb";ctx.fillRect(a,b,c-a,d-b);}
  $("fit").textContent=zoom===1?"适应":Math.round(zoom*100)+"%";
}
function imageXY(evt){
  const r=canvas.getBoundingClientRect();
  const point=new DOMPoint((evt.clientX-r.left)*canvas.width/r.width,(evt.clientY-r.top)*canvas.height/r.height).matrixTransform(ctx.getTransform().inverse());
  return [Math.round(Math.max(0,Math.min(active.width,point.x))),Math.round(Math.max(0,Math.min(active.height,point.y)))];
}
function reset(){zoom=1;tx=0;ty=0;draw();}
function magnify(mult,x=0,y=0){
  if(!picture)return;
  const nz=Math.min(15,Math.max(1,zoom*mult));
  tx=x-(x-tx)*nz/zoom;ty=y-(y-ty)*nz/zoom;zoom=nz;
  if(zoom===1)reset();else draw();
}
canvas.onwheel=e=>{
  e.preventDefault();const r=canvas.getBoundingClientRect();
  magnify(e.deltaY<0?1.18:1/1.18,e.clientX-r.left-r.width/2,e.clientY-r.top-(r.height-53)/2);
};
canvas.onpointerdown=e=>{
  if(!picture||busy||drag)return;
  canvas.setPointerCapture(e.pointerId);
  drag={x:e.clientX,y:e.clientY,tx,ty,origin:imageXY(e),pid:e.pointerId};
};
canvas.onpointermove=e=>{
  if(!drag||e.pointerId!==drag.pid)return;
  if(masking){drag.box=[...drag.origin,...imageXY(e)];}
  else {tx=drag.tx+e.clientX-drag.x;ty=drag.ty+e.clientY-drag.y;}
  draw();
};
canvas.onpointerup=e=>{
  if(!drag||e.pointerId!==drag.pid)return;
  if(drag.box){
    const [x,y,a,b]=drag.box;
    if(x!==a&&y!==b&&edits.masks.length<12)edits.masks.push([Math.min(x,a),Math.min(y,b),Math.max(x,a),Math.max(y,b)]);
    options();
  }
  drag=null;draw();
};
canvas.onpointercancel=()=>{drag=null;draw();};
canvas.ondblclick=reset;
$("mask").onclick=()=>{masking=!masking;canvas.classList.toggle("mask",masking);$("mask").classList.toggle("selected",masking);};
$("unmask").onclick=()=>{if(edits){edits.masks.pop();draw();options();}};
$("rotate").onclick=()=>{edits.turns=(edits.turns+1)%4;reset();};
$("more").onclick=()=>magnify(1.5);$("less").onclick=()=>magnify(1/1.5);$("fit").onclick=reset;
new ResizeObserver(draw).observe($("stage"));
$("next").onclick=()=>show(current+1);$("prev").onclick=()=>show(current-1);
$("mode").onchange=()=>{current=0;$("find").value="";refresh();};
$("find").oninput=()=>{current=0;refresh();};
function pause(){
  if(busy)return;
  person="";$("person").textContent="选择成员";undoRecord=null;disable();
  notify("已保存已提交的判断，换人后继续");
  $("who").showModal();
}
$("who").oncancel=e=>e.preventDefault();
$("person").onclick=pause;$("switch").onclick=pause;
$("help").onclick=()=>$("guide").showModal();$("closeHelp").onclick=()=>$("guide").close();
document.querySelectorAll("[data-op]").forEach(b=>b.onclick=()=>{
  person=b.dataset.op;$("who").close();$("person").textContent="成员 "+person;
  $("mode").value="pending";$("find").value="";current=0;
  notify("成员 "+person+" · 提交后自动保存");refresh();
});
async function submit(uid,body){
  return api("/api/screen/"+uid,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
}
async function mark(action){
  if(!picture||!person||busy||locked||drag)return;
  if(action==="reject"&&!edits.reason)return notify("请选择不合格原因，再点不合格",true);
  if(action==="keep"&&edits.reason)return notify("已选不合格原因，请先取消或改选不合格",true);
  const old=active,next=items[current+1]?.uid;
  busy=true;disable();
  try{
    const r=await submit(old.uid,{...edits,decision:action,note:$("note").value.trim(),operator:person});
    undoRecord={old,revision:r.revision};busy=false;summary(r.summary);
    notify(old.uid+" 已保存 · "+({keep:"合格",reject:"不合格",later:"待商量"})[action]);
    await refresh(next);
    if(r.summary.kept===r.summary.target&&action==="keep")alert("已达到 240 款，请先停止筛图并通知负责人核对分区。");
  }catch(e){notify(e.message,true);}
  finally{busy=false;disable();}
}
$("accept").onclick=()=>mark("keep");$("reject").onclick=()=>mark("reject");$("later").onclick=()=>mark("later");
$("undo").onclick=async()=>{
  if(!undoRecord||busy)return;
  busy=true;disable();
  try{
    const {old,revision}=undoRecord;
    await submit(old.uid,{...payload(old),revision,operator:person});
    undoRecord=null;busy=false;
    $("mode").value=({pending:"pending",keep:"kept",reject:"rejected",later:"later"})[old.decision];
    $("find").value="";notify("已撤销 "+old.uid+"，保留修改历史");await refresh(old.uid);
  }catch(e){notify(e.message,true);}finally{busy=false;disable();}
};
window.onkeydown=e=>{
  if(!person||e.repeat||e.ctrlKey||e.altKey||e.metaKey||$("guide").open||["INPUT","TEXTAREA","SELECT"].includes(document.activeElement.tagName))return;
  const cmd={"1":"accept","2":"reject","3":"later",ArrowRight:"next",ArrowLeft:"prev",r:"rotate"};
  if(cmd[e.key]){e.preventDefault();$(cmd[e.key]).click();}
};
disable();refresh();$("who").showModal();
