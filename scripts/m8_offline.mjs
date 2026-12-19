// One document with embedded, anonymous charts. No server, third-party URL or private media.
import {build} from 'vite'
import vue from '@vitejs/plugin-vue'
import {readFile,writeFile,mkdir,rename} from 'node:fs/promises'
import {fileURLToPath} from 'node:url'
import {createHash} from 'node:crypto'
import {resolve} from 'node:path'
import {verifiedStudy} from '../web/verification.mjs'

const repo=fileURLToPath(new URL('../',import.meta.url))
const release=process.argv.includes('--release')
const keys=['validation','groups','independent','controls','exploration','trace','fallback','fit']
const evidence={}
for(const key of keys){
  try{
    evidence[key]=JSON.parse(await readFile(resolve(repo,'evidence/m8',key+'.json'),'utf8'))
  }catch(e){
    if(release||e.code!=='ENOENT'||['validation','groups','independent'].includes(key))throw e
  }
}
verifiedStudy(evidence)
const {output}=await build({configFile:false,root:resolve(repo,'web'),plugins:[vue()],publicDir:false,logLevel:'error',
  build:{write:false,cssCodeSplit:false,assetsInlineLimit:0,
    rollupOptions:{input:resolve(repo,'web/offline-m8.mjs'),output:{format:'iife',inlineDynamicImports:true}},
    modulePreload:false,sourcemap:false,target:'es2020'}})
const chunks=output.filter(x=>x.type==='chunk'),assets=output.filter(x=>x.type==='asset')
if(chunks.length!==1||assets.length!==1||!assets[0].fileName.endsWith('.css')||chunks[0].imports.length)
  throw Error('离线文件不能依赖外部资源')
const css=String(assets[0].source),script=chunks[0].code
if(/<\/script/i.test(script)||/<\/style|url\(/i.test(css))throw Error('请核对离线样式或脚本边界')
const sum=createHash('sha256').update(script).digest('base64')
const page=`<!doctype html><html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'sha256-#HASH#'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'">
<title>NutriLoop · M8 整改验证 · 离线副本</title><link rel="icon" href="data:,">
<style>#CSS#
.offbrand{background:#fff;border-bottom:1px solid #d6e4df}
.offbrand .container{display:flex;align-items:center;justify-content:space-between;gap:15px;min-height:66px}
.offbrand b{color:#0c493c;letter-spacing:-.5px;font-size:21px}.offbrand span{color:#576c65;font-size:13px}
@media(max-width:445px){.offbrand .container{padding:12px 0;align-items:flex-start;flex-direction:column;gap:1px}}
</style></head>
<body><header class="offbrand"><div class="container"><b>NutriLoop</b><span>M8　/　离线副本 · #SCOPE#</span></div></header>
<main class="container" id="app"><noscript>启用浏览器 JavaScript 后可查看离线图表。也可以直接阅读同目录的 Markdown 说明。</noscript></main>
<script>#JS#</script></body></html>`
const body=page.replace('#HASH#',()=>sum).replace('#CSS#',()=>css)
  .replace('#SCOPE#',release?'已归档指标':'阶段性统计').replace('#JS#',()=>script)
const dir=resolve(repo,'outputs/m8/offline')
await mkdir(dir,{recursive:true})
const filename=resolve(dir,release?'NutriLoop-M8.html':'preview.html')
await writeFile(filename+'.next',body,'utf8')
await rename(filename+'.next',filename)
console.log('offline',Object.keys(evidence),Buffer.byteLength(body),'bytes')
