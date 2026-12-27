const $=id=>document.getElementById(id)
const esc=x=>String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const pct=(x,n=1)=>x==null?'—':(100*x).toFixed(n)+'%'
const signed=(x,n=0)=>(x>0?'+':'')+x.toFixed(n)
const ranks=['J','Q','K']
const rangeText=r=>ranks.map(k=>k+' '+pct(r[k])).join('　')
function explore(trees,reconstructed=false){
  $('explorer').querySelector('h2').textContent=reconstructed?'Decision explorer · Reconstructed':'Decision explorer'
  $('pick').innerHTML=trees.map((t,i)=>`<option value="${i}">${i+1} · ${t.board?'Public card':'Preflop'} · Pot ${t.pot} · ${esc(t.selected)} ${t.search_ns!=null?' · '+(t.search_ns/1e9).toFixed(4)+' s':''}</option>`).join('')
  $('pick').onchange=()=>showRoot(trees[+$('pick').value])
  $('explorer').showModal()
  $('pick').onchange()
}
function showRoot(root){
  const name=esc(root.opponent)
  $('summary').innerHTML=`Hand <b>${esc(root.move)}</b>　 Stack ${root.stack}　 Best <b>${esc(root.selected)}</b>　 EV <b>${signed(root.value-root.stack,3)}</b>`
  $('timeline').textContent=root.opponent+'　'+root.timeline.map(([event,r])=>event+'　'+rangeText(r)).join('　→　')
  const open=new Set([root]),parents=new Map(),rows=new Map()
  let selected=root
  function select(n,focus=true){
    rows.get(selected)?.classList.remove('active')
    selected=n
    const row=rows.get(n),p=parents.get(n)||n
    row.classList.add('active')
    if(focus){row.focus({preventScroll:true});row.scrollIntoView({block:'nearest'})}
    $('parent').disabled=p===n
    $('detail').textContent=`Step ${n.depth}　 Board ${n.board||'—'}　 Stacks before payout ${n.stacks.join(' / ')}　 ${root.opponent}　`+
      ranks.map(k=>k+' '+pct(p.ranks[k],2)+' → '+pct(n.ranks[k],2)).join('　')+
      (n.bound!=null?'　Pruned by upper bound':n.omitted>1e-10?'　Removed '+pct(n.omitted,3):'')
  }
  function draw(){
    rows.clear()
    const body=$('branches')
    body.replaceChildren()
    function add(n,p){
      const tr=body.insertRow(),expand=n.children?.length,best=p.selected===n.move
      const actor=n===root?'Hand':p.kind==='MAX'?'ALMM':p.kind==='Board'?'Board':name
      const ev=stack=>{
        const x=(n.value??n.bound)-stack
        return '<td class="'+(x<0?'neg':'pos')+'">'+(n.value==null?'≤ ':'')+signed(x,3)+'</td>'
      }
      tr.tabIndex=0
      if(expand)tr.setAttribute('aria-expanded',open.has(n))
      tr.innerHTML=`<td style="padding-left:${10+n.depth*19}px" class="${best?'best':''}">${expand?(open.has(n)?'▾':'▸'):'　'} <span class="actor">${actor}</span> ${esc(n.move)} ${best?'★':''} ${n.played?'●':''}</td>
        <td>${esc(n.kind)}</td><td>${pct(n.p,2)}</td>${ev(root.stack)}${ev(p.stack)}<td>${n.pot}</td>
        ${ranks.map(k=>'<td>'+pct(n.ranks[k])+'</td>').join('')}<td>${n.descendants.toLocaleString()}</td>`
      rows.set(n,tr)
      tr.onfocus=()=>select(n,false)
      tr.onclick=()=>{if(expand){if(open.has(n))open.delete(n);else open.add(n);draw()}select(n)}
      tr.onkeydown=e=>{
        if(e.key==='Enter'||e.key===' '){e.preventDefault();tr.click()}
        if(e.key==='ArrowLeft')select(p)
        if(e.key==='ArrowRight'&&expand){if(!open.has(n))tr.click();else select(n.children[0])}
        if(['ArrowDown','ArrowUp'].includes(e.key)){e.preventDefault();const list=[...rows.keys()];select(list[list.indexOf(n)+(e.key==='ArrowDown'?1:-1)]||n)}
      }
      if(open.has(n))for(const child of n.children||[]){parents.set(child,n);add(child,n)}
    }
    add(root,root)
  }
  $('parent').onclick=()=>select(parents.get(selected)||root)
  $('root').onclick=()=>select(root)
  draw();select(root)
}
