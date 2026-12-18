<script setup>
import {computed,ref,watch,onMounted,onUnmounted} from 'vue'
import {ZoomIn, ZoomOut, Maximize, EyeOff, Eye, Undo2} from 'lucide-vue-next'
const p=defineProps({url:String,boxes:Array,focus:Array,masking:Boolean,masks:Array,failed:Boolean})
const emit=defineEmits(['size','mask','undo','select'])
const img=ref(), frame=ref()
const w=ref(1),h=ref(1),z=ref(1),px=ref(0),py=ref(0),drag=ref(null),shadow=ref(null),boxesOn=ref(true)
const colors={table:'#28d0b4',basis:'#bf95ff',name:'#54abff',amount:'#ffab43',reference_pct:'#fd6993'}
const rect=b=>({x:b[0],y:b[1],width:b[2]-b[0],height:b[3]-b[1]})
const fw=ref(0),fh=ref(0)
let ro
onMounted(()=>{ro=new ResizeObserver(([entry])=>{fw.value=entry.contentRect.width;fh.value=entry.contentRect.height});ro.observe(frame.value)})
onUnmounted(()=>ro?.disconnect())
const css=computed(()=>{
  const ratio=Math.min(fw.value/w.value,fh.value/h.value)
  return {width:w.value*ratio+'px',height:h.value*ratio+'px',transform:'translate('+px.value+'px,'+py.value+'px) scale('+z.value+')'}
})
function fit(){z.value=1;px.value=0;py.value=0}
function done(){w.value=img.value.naturalWidth;h.value=img.value.naturalHeight;fit();emit('size',[w.value,h.value])}
function zoom(factor,e){
  if(!p.url)return;
  const next=Math.min(6,Math.max(1,z.value*factor))
  if(next===1){fit();return}
  const bounds=frame.value.getBoundingClientRect()
  const cx=e?e.clientX-bounds.left-bounds.width/2:0,cy=e?e.clientY-bounds.top-bounds.height/2:0
  px.value=cx-(cx-px.value)*next/z.value;py.value=cy-(cy-py.value)*next/z.value;z.value=next
}
function point(e){
  const b=img.value.getBoundingClientRect()
  return [Math.max(0,Math.min(w.value,Math.round((e.clientX-b.left)*w.value/b.width))),
          Math.max(0,Math.min(h.value,Math.round((e.clientY-b.top)*h.value/b.height)))]
}
function start(e){
  if(!p.url||e.button!==0)return
  frame.value.setPointerCapture(e.pointerId)
  drag.value={x:e.clientX,y:e.clientY,a:point(e),px:px.value,py:py.value}
}
function move(e){
  if(!drag.value)return
  const d=drag.value
  if(p.masking){
    const [a,b]=d.a,[c,f]=point(e)
    shadow.value=[Math.min(a,c),Math.min(b,f),Math.max(a,c),Math.max(b,f)]
  }else if(z.value>1){
    const br=img.value.getBoundingClientRect()
    const limit=(v,b)=>Math.max(-b*.48,Math.min(b*.48,v))
    px.value=limit(d.px+e.clientX-d.x,br.width);py.value=limit(d.py+e.clientY-d.y,br.height)
  }
}
function release(e){
  if(!drag.value)return
  const box=shadow.value
  if(p.masking&&box&&box[2]-box[0]>=3&&box[3]-box[1]>=3)emit('mask',box)
  else if(!p.masking&&Math.hypot(e.clientX-drag.value.x,e.clientY-drag.value.y)<5){
    const [x,y]=point(e)
    const r=p.boxes?.find(r=>r.kind!=='table'&&r.box[0]<=x&&x<=r.box[2]&&r.box[1]<=y&&y<=r.box[3])
    if(r)emit('select',r.region_id)
  }
  cancel()
}
function cancel(){drag.value=null;shadow.value=null}
watch(()=>p.url,()=>{fit();boxesOn.value=true})
</script>
<template>
  <div class="stage" ref="frame" :class="{masking}" @wheel.prevent="zoom($event.deltaY<0?1.17:1/1.17,$event)" @pointerdown="start" @pointermove="move" @pointerup="release" @pointercancel="cancel">
    <div class="photo-plane" :style="css" v-if="url">
      <img ref="img" :src="url" alt="待核对的包装图" @load="done" draggable="false">
      <svg v-if="w>1" :viewBox="'0 0 '+w+' '+h" preserveAspectRatio="none">
        <template v-if="boxesOn">
          <rect v-for="r in boxes" :key="r.region_id" v-bind="rect(r.box)" :stroke="colors[r.kind]"
             :stroke-width="focus.includes(r.region_id)?2.5:1.4" :opacity="focus.length&&!focus.includes(r.region_id)&&r.kind!=='table'?.42:.98"
             :fill="focus.includes(r.region_id)?colors[r.kind]+'42':'none'" vector-effect="non-scaling-stroke"/>
        </template>
        <rect v-for="(b,i) in masks" :key="'m'+i" v-bind="rect(b)" fill="#0c1918"/>
        <rect v-if="shadow" v-bind="rect(shadow)" fill="#0c1918c0"/>
      </svg>
    </div>
    <span v-if="masking" class="masktip">在图上拖出需要遮挡的区域</span>
    <div class="zoomtools" @pointerdown.stop>
      <button aria-label="缩小" @click="zoom(.8)"><ZoomOut/></button><span>{{Math.round(z*100)}}%</span>
      <button aria-label="放大" @click="zoom(1.25)"><ZoomIn/></button>
      <button aria-label="适应画面" @click="fit"><Maximize/></button>
      <button v-if="boxes?.length" @click="boxesOn=!boxesOn" :title="boxesOn?'隐藏框':'显示框'"><Eye v-if="boxesOn"/><EyeOff v-else/></button>
      <button v-if="masks.length" @click="$emit('undo')" title="撤回遮挡"><Undo2/></button>
    </div>
  </div>
</template>
