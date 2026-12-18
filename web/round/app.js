"use strict";
const $=id=>document.getElementById(id),canvas=$("canvas"),c=canvas.getContext("2d");
const choices={none:"无误",basis:"基准有误",unit:"单位有误",row:"行列错位",missing:"整表或字段漏识",text:"数字或文字误读"};
const names=["能量","蛋白质","脂肪","碳水化合物","钠"];
let current=null,pic=null,busy=false,x=0,y=0,factor=1,pointer=null,idx=0,total=0,started=0,elapsed=0;
function draw(){
  const d=devicePixelRatio||1;
  canvas.width=canvas.clientWidth*d;canvas.height=canvas.clientHeight*d;
  c.setTransform(d*factor,0,0,d*factor,x*d,y*d);
  if(pic)c.drawImage(pic,0,0);
  $("scale").textContent=Math.round(factor*100)+"%";
}
function fit(full=false){
  if(!pic)return;
  let box=[0,0,pic.naturalWidth,pic.naturalHeight];
  if(!full){
    const tabs=current.cards.flatMap(v=>v.regions.filter(q=>q.kind==="table").map(q=>q.box));
    if(tabs.length)box=[0,1,2,3].map(i=>i<2?Math.min(...tabs.map(r=>r[i])):Math.max(...tabs.map(r=>r[i])));
  }
  const [a,b,t,z]=box;
  factor=Math.min(12,(canvas.clientWidth-52)/(t-a),(canvas.clientHeight-96)/(z-b));
  x=(canvas.clientWidth-(a+t)*factor)/2;y=(canvas.clientHeight-45-(b+z)*factor)/2;
  draw()
}
function zoom(r,u=canvas.clientWidth/2,v=canvas.clientHeight/2){
  let f=Math.min(22,Math.max(.025,factor*r));x=u-(u-x)*f/factor;y=v-(v-y)*f/factor;factor=f;draw()
}
$("out").onclick=()=>zoom(.75);$("in").onclick=()=>zoom(1.4);$("fit").onclick=()=>fit(false);$("full").onclick=()=>fit(true);
canvas.onwheel=e=>{e.preventDefault();zoom(e.deltaY<0?1.2:1/1.2,e.offsetX,e.offsetY)}
canvas.onpointerdown=e=>{pointer=[e.clientX-x,e.clientY-y];canvas.setPointerCapture(e.pointerId)}
canvas.onpointermove=e=>{if(pointer){x=e.clientX-pointer[0];y=e.clientY-pointer[1];draw()}}
canvas.onpointerup=canvas.onpointercancel=()=>pointer=null;
new ResizeObserver(()=>fit()).observe(canvas);
function pause(){if(started){elapsed+=performance.now()-started;started=0}}
function resume(){if(current&&!busy&&!started&&!document.hidden)started=performance.now()}
document.addEventListener("visibilitychange",()=>document.hidden?pause():resume())
window.addEventListener('blur',pause);window.addEventListener('focus',resume);
$("help").onclick=()=>{$("guide").showModal()};$("close").onclick=()=>$("guide").close()
function cell(text,style=""){const d=document.createElement("div");d.className=style;d.textContent=text;$("grid").append(d);return d}
function menu(card,type){
  const el=document.createElement("select");
  const status=type==="error";
  if(status)for(const [k,t] of Object.entries(choices))el.add(new Option(t,k));
  else for(let n=0;n<=5;n++)el.add(new Option(n+" 项",n));
  el.id=type+card.seed;
  el.setAttribute("aria-label",(status?"错误类型":"影响项数")+" "+card.seed);
  el.value=String(card.proposal[type]);
  el.classList.toggle("issue",card.proposal.error!=="none");
  el.onchange=()=>{
    $("checked").checked=false;
    const n=$("affected"+card.seed),k=$("error"+card.seed);
    if(status){
      if(k.value==="none")n.value="0";else if(k.value==="basis")n.value="5";else if(n.value==="0")n.value="1";
    }else if(n.value==="0")k.value="none";else if(k.value==="none")k.value="missing";
    n.classList.toggle("issue",n.value!=="0");k.classList.toggle("issue",n.value!=="0");
  }
  cell("","choices").append(el);
}
function render(){
  $("grid").replaceChildren();cell("项目","cap");
  current.cards.forEach((card,i)=>cell("预测 "+(i+1),"cap"));
  cell("计量基准","name");
  for(const card of current.cards)cell(card.basis||"未识别",card.proposal.error==="basis"?"bad":"");
  for(let i=0;i<5;i++){
    cell(names[i],"name");
    for(const card of current.cards){
      const f=card.fields[i],ok=f.status==="ok";
      const d=cell(ok?f.raw_text.amount:(f.status==="missing"?"漏识":"待核对"),ok&&f.reference_status==="ok"?"":"bad");
      const p=document.createElement("span");p.className="pct";p.textContent=f.reference_status==="ok"?f.raw_text.reference:"—";d.append(p);
    }
  }
  cell("主要问题","name");current.cards.forEach(x=>menu(x,"error"));
  cell("影响项数","name");current.cards.forEach(x=>menu(x,"affected"));
}
function showCounts(data){$("count").textContent=data.done+" / "+data.total;$("bar").value=data.done;$("bar").max=data.total;$("stage").textContent="R"+data.round+" · 预测粗审";total=data.total-data.done}
async function load(index=0){
  if(busy)return;
  busy=true;pause();elapsed=0;current=null;pic=null;draw();$("grid").replaceChildren();$("msg").textContent="加载原图…";
  $("checked").checked=false;$("checked").disabled=$("send").disabled=$("skip").disabled=true;
  try{
    const res=await fetch("/next?index="+index);
    if(!res.ok)throw Error("任务读取失败");
    const data=await res.json();showCounts(data);
    if(!data.uid){$("uid").textContent="本轮粗审已完成";$("msg").textContent="已全部保存，系统正在固定本轮名单。可以关闭页面。";return}
    const im=new Image();im.src=data.image;await im.decode();
    current=data;idx=index;pic=im;$("uid").textContent=data.uid+" · "+im.naturalWidth+" × "+im.naturalHeight;
    render();fit(false);$("msg").textContent="";$("send").disabled=$("checked").disabled=false;$("skip").disabled=total<2;
  }catch(e){$("msg").textContent=e.message+"，请刷新页面。"}
  finally{busy=false;resume()}
}
$("skip").onclick=()=>load((idx+1)%total);
$("send").onclick=async()=>{
  if(busy||!current)return;
  if(!$("checked").checked){$("msg").textContent="请先勾选核对声明。";return}
  pause();busy=true;$("send").disabled=true;
  try{
    const signals={};
    for(const k of current.cards)signals[k.seed]={error:$("error"+k.seed).value,affected:Number($("affected"+k.seed).value)};
    const r=await fetch("/submit",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({uid:current.uid,confirmed:true,prediction_digest:current.prediction_digest,active_ms:Math.max(1,Math.round(elapsed)),signals})});
    if(!r.ok)throw Error((await r.json()).detail||"未保存");
    busy=false;await load()
  }catch(e){busy=false;resume();$("send").disabled=false;$("msg").textContent=e.message}
};
load()
