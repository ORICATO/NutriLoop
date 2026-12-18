// The initial draft stays immutable until the owner confirms a separate revision.
const offline={meta:{tasks:[]},done:new Map()};
let stageTitle="";
function counts(c){
  stageTitle=c.title;
  $("status").textContent=c.title+"　已通过 "+c.approved+" / "+c.total+"　退回 "+c.returned;
}
async function call(route,body){
  const res=await fetch("/work/"+route,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
  const data=await res.json().catch(()=>({}));
  if(!res.ok)throw Error(data.detail||"暂时无法提交，请保留当前页面。");
  if(route==="next")offline.meta.tasks=data.task?[structuredClone(data.task)]:[];
  if(route==="next"&&data.task?.suggestion){
    data.task.regions=structuredClone(data.task.suggestion);
    $("tip").textContent="已载入 AI 修订建议，橙色标记处与原预测不同。请核对后确认，或点「还原整张」查看原预测。";
  }
  return data;
}
function connectDesk(){
  op="01";editReview=true;
  installReview();enter("review");
  document.title="NutriLoop · 独立复核";
  $("switch").textContent="刷新队列";
  $("switch").onclick=()=>{if(!busy&&canLeave())load(0);};
  $("title").textContent="核对并修正初稿";
  $("role").textContent="成员 01 · 独立复核";
  $("tip").textContent="点单元格改文字，在左图重画或拖角调整框。按住空格拖图，滚轮放大。";
  $("reason").placeholder="备注选填。若无法确认，请注明具体问题后退回。";
  $("submit").textContent="确认通过并保存";
  $("return").textContent="退回修改";
  $("guide").querySelectorAll("li")[2].textContent="本批由 AI 完成初标，请逐张核对。另列的糖、饱和脂肪等也要检查。附加行缺少百分比时保持空白。双语名称以中文部分为准。";
  $("guide").querySelectorAll("li")[4].textContent="改过的格有橙色标记。可撤销、还原此格或还原整张。勾选确认后保存到本机，退回只保留意见。";
  message("逐张保存到本机，原稿和修改记录会保留，无需导出。");
}
