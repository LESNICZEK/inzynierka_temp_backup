import {readFileSync as read} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {runInNewContext} from 'node:vm'
import assert from 'node:assert/strict'
import {test} from 'node:test'
const html=read('ui/index.html','utf8')
const script=read('ui/explorer.js','utf8')
const app=read('ui/app.js','utf8')
const archive=JSON.parse(gunzipSync(read('games.jsonl.trees/87097bc1-9090-4d4b-95ef-345db94cbf1c.json.gz')))
test('every fixed UI binding has an element',()=>{
  const ids=[...html.matchAll(/ id="(\w+)"/g)].map(m=>m[1])
  assert.equal(new Set(ids).size,ids.length)
  for(const [,id] of (app+script).matchAll(/\$\('([^']+)'\)/g))assert.ok(ids.includes(id)||id==='forecast',id)
})
test('real archived bluff expands lazily, shows both EVs and supports navigation',()=>{
  const elements={}
  const document={getElementById(id){return elements[id]??={rows:[],value:0,showModal(){},querySelector(){return {}},replaceChildren(){this.rows=[]},
    insertRow(){const row={classList:new Set(),setAttribute(){},focus(){},scrollIntoView(){}}
      row.classList.remove=row.classList.delete;this.rows.push(row);return row}}}}
  const api=runInNewContext(script+';({explore,esc})',{document})
  assert.equal(api.esc('<img>'),'&lt;img&gt;')
  const root=archive.trees.at(-1)
  api.explore([root])
  const grid=elements.branches
  const n=grid.rows.length
  assert.equal(n,root.children.length+1)
  const best=grid.rows.find(row=>row.innerHTML.includes('bet 33 ★ ●'))
  assert.match(best.innerHTML,/\+4\.873/)
  best.onclick()
  assert.ok(grid.rows.length>n)
  const call=grid.rows.find(row=>/call +●/.test(row.innerHTML))
  assert.match(call.innerHTML,/22\.23%/)
  assert.match(call.innerHTML,/−31\.876|-31\.87/)
  call.onclick()
  assert.match(elements.detail.textContent,/Step 2/)
  elements.parent.onclick()
  assert.match(elements.detail.textContent,/Step 1/)
  elements.root.onclick()
  assert.match(elements.detail.textContent,/Step 0/)
})
test('live table shows likely responses, hides predictions and escapes player names',async()=>{
  const elements={}
  const document={querySelectorAll:()=>[],getElementById(id){
    return elements[id]??={checked:false,querySelectorAll:()=>[]}
  }}
  const state={players:[{name:'<Alice>',stack:95,bet:0},{name:'Bot',stack:95,bet:0}],
    pot:10,min:4,max:95,current:0,call:0,events:[],
    pred:{range:[.2,.4,.4],hands:0,experts:[['Population',1,.2,.4,.4]],evidence:[]}}
  const replies=[['bet 5',...Array(4).fill([.1,0,.7,0,0,.2,0,0,0])]]
  const window={__TAURI__:{core:{invoke:async(_,q)=>JSON.stringify(JSON.parse(q.request).op==='state'?state:replies)}}}
  runInNewContext(script+'\n'+app,{document,window})
  await new Promise(resolve=>setImmediate(resolve))
  assert.match(elements.felt.innerHTML,/&lt;Alice&gt;/)
  assert.match(elements.forecast.innerHTML,/class="likely">70.0%/)
  assert.match(elements.forecast.innerHTML,/Checking ends/)
  elements.hide.checked=true
  elements.hide.onchange()
  assert.equal(elements.pred.textContent,'Predictions hidden')
  assert.equal(elements.call.textContent,'Check')
})
