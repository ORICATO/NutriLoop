// Record time for the visible image, not image loading, the API call or background tabs.
let reviewStarted=0,reviewKey="",reviewAccumulated=0;
function stopTime(){
  if(!reviewStarted)return;
  reviewAccumulated+=Math.max(0,performance.now()-reviewStarted);
  reviewStarted=0;
  try{sessionStorage.setItem(reviewKey,String(reviewAccumulated));}catch{}
}
function recordTime(){
  stopTime();
  const ms=Math.max(1,Math.round(reviewAccumulated));
  reviewStarted=performance.now();
  return ms;
}
function beginTime(){
  stopTime();
  reviewKey="nutriloop-review-"+task.uid+"-"+task.revision;
  reviewAccumulated=0;
  try{reviewAccumulated=Number(sessionStorage.getItem(reviewKey)||0);}catch{}
  if(!document.hidden)reviewStarted=performance.now();
}
function resumeTime(){if(!document.hidden&&loaded&&task&&!reviewStarted)reviewStarted=performance.now();}
window.addEventListener("blur",stopTime);
window.addEventListener("focus",resumeTime);
window.addEventListener("pagehide",stopTime);
document.addEventListener("visibilitychange",()=>document.hidden?stopTime():resumeTime());
