import {createHash} from 'node:crypto'
import {readFile,writeFile} from 'node:fs/promises'
import {fileURLToPath} from 'node:url'
import {resolve} from 'node:path'
import {build} from 'vite'
import vue from '@vitejs/plugin-vue'
import {supplementFor,validateStudy} from '../web/attribution.mjs'

const root=fileURLToPath(new URL('../',import.meta.url))
const preview=process.argv[2]==='--preview'
const base=resolve(root,preview?'outputs/m9/qa/fixture':'evidence/m9')
const hashes=JSON.parse(await readFile(resolve(base,'files.json'),'utf8'))
for(const file of ['records.json','summary.json']){
  const digest=createHash('sha256').update(await readFile(resolve(base,file))).digest('hex')
  if(hashes[file]!==digest)throw Error('离线汇总与已核查记录不一致')
}
const data=validateStudy(JSON.parse(await readFile(resolve(base,'summary.json'),'utf8')))
const packet=JSON.parse(await readFile(resolve(base,'supplement.json'),'utf8'))
if(packet.main_sha256!==hashes['records.json'])throw Error('补充评估与主实验没有配对')
const supplement=supplementFor(data,packet)
if(preview?data.plan!=='LOCAL_VISUAL_TEST_ONLY':!/^[a-f0-9]{64}$/.test(data.plan)){
  throw Error('测试页面与实际实验结果必须分开')
}
const {output}=await build({
  configFile:false,root:resolve(root,'web'),plugins:[vue()],publicDir:false,logLevel:'error',
  build:{write:false,cssCodeSplit:false,modulePreload:false,target:'es2020',
    rollupOptions:{input:resolve(root,'web/offline-m9.mjs'),
      output:{format:'iife',inlineDynamicImports:true}}}
})
const script=output.find(x=>x.type==='chunk')?.code
const style=output.find(x=>x.type==='asset'&&x.fileName.endsWith('.css'))?.source
if(output.length!==2||!script||!style||/<\/script/i.test(script)||/<\/style|url\(/i.test(style)){
  throw Error('离线页不能依赖外部资源')
}
const codeHash=createHash('sha256').update(script).digest('base64')
const json=JSON.stringify({record:data,supplement}).replaceAll('<','\\u003c')
const mark=preview?'仅测试界面 · 合成数据，不是实验成绩':'M9　/　等预算选样实验'
const html=`<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-${codeHash}'; style-src 'unsafe-inline'; base-uri 'none'; img-src data:; form-action 'none'">
<title>NutriLoop · ${mark}</title><link rel="icon" href="data:,">
<style>
body{margin:0;background:#f5f7f4;font:16px/1.55 system-ui,'Microsoft YaHei',sans-serif}
header{border-bottom:1px solid #d1dfd7;background:#fff}
header section,main{max-width:1110px;width:calc(100% - 40px);margin:auto}
header section{display:flex;gap:10px;justify-content:space-between;align-items:center;min-height:68px;flex-wrap:wrap}
header b{color:#10483d;font-size:21px}header small{color:${preview?'#96381e':'#426356'};font-size:14px}
@media(max-width:590px){header section,main{width:calc(100% - 24px)}header section{min-height:58px}}
${style}</style></head>
<body><header><section><b>NutriLoop</b><small>${mark}</small></section></header>
<main id="app"><noscript>启用 JavaScript 查看离线图表，或阅读同目录的汇总记录。</noscript></main>
<script type="application/json" id="metrics">${json}</script>
<script>${script}</script></body></html>`
await writeFile(resolve(base,'index.html'),html,'utf8')
console.log(mark,Buffer.byteLength(html),'bytes')
