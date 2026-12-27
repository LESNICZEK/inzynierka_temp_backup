async function rpc(data){
  const request=JSON.stringify(data)
  return JSON.parse(await window.__TAURI__.core.invoke("dispatch",{request}))
}
let live,hands,filtered,index,timer,busy=false
function error(e){
  const n=$('notice')
  ;(document.querySelector('dialog[open]:last-of-type')||[...document.querySelectorAll('dialog[open]')].pop()||document.body).append(n)
  n.textContent=String(e);n.hidden=false;setTimeout(()=>n.hidden=true,5500)
}
window.onunhandledrejection=e=>error(e.reason)
document.querySelectorAll('[data-close]').forEach(b=>b.onclick=()=>b.closest('dialog').close())
const card=c=>c?`<span class="card ${c[1]==='h'?'red':''}">${esc(c[0])}${c[1]==='h'?'♥':'♠'}</span>`:'<span class="card back"></span>'
function events(g){
  return g.events.map(e=>e.type==='action'?`<div class="event"><b>${esc(g.players[e.player].name)}</b> ${esc(e.action)} ${esc(e.to??(e.paid||''))} ${e.all_in?' · All-in':''}<i></i>${e.search_ns!=null?(e.search_ns/1e9).toFixed(4)+' s　':''} Pot ${esc(e.pot_after)}</div>`:`<div class="event">Board　${esc(e.cards[0])}</div>`).join('')
}
function settlements(g){
  return (g.result?.settlements||[]).map(s=>{
    const seats=s.winner_seats.length?s.winner_seats:s.contributors
    return '<div class="event">'+esc(s.kind.replace('_',' '))+' · ' +esc(s.amount)+' → '+seats.map(j=>esc(g.players[j].name)).join(', ')+'</div>'
  }).join('')
}
function summary(g){
  return g.players.map(p=>esc(p.name)+' '+signed(p.net)).join('　')+' · '+esc(g.result.reason)
}
function render(g){
  live=g
  $('match').textContent=g.players.map(p=>p.name).join('  /  ')
  const seat=(p,i)=>`<div class="seat">${card(p.hole_cards)}<div><b>${esc(p.name)} ${i===g.dealer_button?'Ⓓ':''}</b><br>${p.stack} chips · ${p.folded?'Folded':'Bet '+p.bet}</div></div>`
  $('felt').innerHTML=`<div class="seats">${g.players.slice(1).map((p,i)=>seat(p,i+1)).join('')}</div><div class="center">${card(g.board)}<div>${g.board?'Public card':'Preflop'}<br><strong>Pot ${g.pot}</strong></div></div>${seat(g.players[0],0)}`
  $('feed').innerHTML=events(g)+settlements(g);$('add').textContent='Add to predictor';$('feed').scrollTop=$('feed').scrollHeight
  $('status').textContent=g.result?g.result.winner_names.join(' & ')+' · '+g.result.reason+' · You '+signed(g.players[0].net):'Your turn'
  $('next').disabled=!g.result||!g.can_continue
  $('add').disabled=!g.result||!g.pred
  $('memory').disabled=!g.pred
  $('controls').querySelectorAll('button,input').forEach(b=>b.disabled=!g.min)
  $('fold').disabled=!g.call||!!g.result
  $('call').disabled=!!g.result
  $('call').textContent=g.call?'Call '+g.call:'Check'
  $('raise').textContent=g.current?'Raise to':'Bet'
  Object.assign($('amount'),{min:g.min,max:g.max,value:g.min})
  predictions()
}
function grid(headers,rows,highlights=[]){
  return '<table><thead><tr>'+headers.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+rows.map((r,i)=>'<tr>'+r.map((x,j)=> (j===highlights[i]?'<td class="likely">':'<td>')+esc(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table>'
}
function predictions(){
  const p=live.pred,box=$('pred')
  $('amount').onchange=null
  if(!p||$('hide').checked){box.textContent=p?'Predictions hidden':'Select a foundation for heads-up predictions.';return}
  box.innerHTML=ranks.map((k,i)=>`<button class="range" data-rank="${i}">${k}<meter min="0" max="1" value="${p.range[i]}"></meter>${pct(p.range[i])}</button>`).join('')+
    `<button data-rank="3">Full range</button>　${p.hands} approved hands<div id="forecast"></div><h3>Active experts · before showdown</h3>`+
    grid(['Model','Current weight',...ranks],p.experts.map(([name,...v])=>[name,...v.map(x=>pct(x))]))+
    '<h3>Evidence</h3>'+grid(['Observation','J','Q','K','Impact'],p.evidence.map(([event,before,after,impact])=>[event,...after.map((x,i)=>pct(before[i])+' → '+pct(x)),pct(impact)]))
  let active=3,revision=0
  async function forecast(i){
    active=i;const version=++revision
    if(live.result)return
    const hand=live
    const rows=await rpc({op:'forecast',amount:+$('amount').value})
    if(version!==revision||$('hide').checked||active!==i||hand!==live||!$('forecast'))return
    const header='<h3>Replies · '+(ranks[i]||'full range')+'</h3>'
    const labels=['Move','Fold','Check','Call','<20%','20–40','40–70','70–110','110–200','≥200%']
    const best=[]
    const replies=rows.map(([move,...values])=>{
      const dist=values[i]
      best.push(1+dist.indexOf(Math.max(...dist)))
      return [move,...dist.map(x=>x?pct(x):'—')]
    })
    const note=live.call?'Calling ends betting this round.':rows.some(([move])=>move==='check')?'':'Checking ends betting this round.'
    $('forecast').innerHTML=header+(p.range[i]===0?'Card blocked':(replies.length?grid(labels,replies,best):'')+note)
  }
  box.querySelectorAll('[data-rank]').forEach(b=>b.onmouseenter=b.onfocus=b.onclick=()=>forecast(+b.dataset.rank))
  $('amount').onchange=()=>forecast(active)
  forecast(active)
}
async function send(op,action){
  if(busy)return
  busy=true;$('status').textContent='Thinking…'
  try{const g=await rpc({op,action});if(!live)$('hide').checked=g.hide;render(g)}
  catch(e){if(live)render(live);error(e)}finally{busy=false}
}
$('hide').onchange=predictions
$('min').onclick=()=>size(live.min)
$('pot').onclick=()=>size(live.current+live.pot+live.call)
$('all').onclick=()=>size(live.max)
function size(x){$('amount').value=Math.min(live.max,Math.max(live.min,x));$('amount').onchange?.()}
$('call').onclick=()=>send('act',0)
$('fold').onclick=()=>send('act',-1)
$('raise').onclick=()=>send('act',+$('amount').value>0?+$('amount').value:null)
$('next').onclick=()=>send('new')
$('restart').onclick=()=>send('restart')
$('memory').onclick=async()=>{
  const data=await rpc({op:'memory'})
  $('entry').innerHTML='<option value="-1">Summary</option>'+data.records.map((r,i)=>'<option value="'+i+'">'+esc(r.game_id)+' · '+esc(r.target.name)+'</option>').join('')
  $('entry').onchange=()=>document.querySelector('pre').textContent=JSON.stringify(data.records[+$('entry').value]||data.summary,null,2)
  $('entry').onchange();$('stats').showModal()
}
async function approve(id,b){
  b.textContent=await rpc({op:'approve',id});b.disabled=true
}
$('add').onclick=()=>approve(live.game_id,$('add'))
$('history').onclick=async()=>{
  hands=await rpc({op:'history'});$('log').showModal();filter()
}
function filter(){
  const q=$('query').value.toLowerCase()
  filtered=hands.filter(h=>(h.game_id+' '+h.players.map(p=>p.name).join(' ')).toLowerCase().includes(q)&&h.result.pot>=+$('minimum').value)
  $('hands').innerHTML=filtered.map(h=>`<button>${esc(h.finished_at.slice(0,19))}<br>${summary(h)}</button>`).join('')
  Array.from($('hands').children).forEach((b,i)=>b.onclick=()=>choose(i))
  stop()
  if(!filtered.length)$('hands').textContent='No matching hands'
  $('replay').parentElement.hidden=!filtered.length
  if(filtered.length)choose(0)
}
$('query').oninput=$('minimum').oninput=filter
function stop(){clearInterval(timer);timer=null;$('auto').textContent='Autoplay'}
$('log').onclose=stop
function choose(i){
  stop();index=i
  Array.from($('hands').children).forEach((b,j)=>b.classList.toggle('active',i===j))
  const g=filtered[i]
  $('step').max=g.events.length
  $('step').value=g.events.length
  $('back').disabled=i===0;$('forward').disabled=i===filtered.length-1
  $('analyse').disabled=!g.archive
  $('import').disabled=!live.pred||g.player_count!==2||g.players[0].kind!=='human'||g.players[0].participated===false
  $('import').textContent='Add to predictor'
  $('import').onclick=()=>approve(g.game_id,$('import'))
  replay()
}
function replay(){
  const g=filtered[index],n=+$('step').value,ev=g.events.slice(0,n)
  let pot=g.player_count,board='—',stacks=g.players.map(p=>Math.max(0,p.starting_stack-1)),bets=stacks.map(()=>0)
  const folded=new Set()
  for(const e of ev){
    if(e.type==='board_revealed'){board=e.cards[0];bets=bets.map(()=>0)}
    else{stacks=e.stacks_after;bets=e.bets_after;pot=e.pot_after;if(e.action==='fold')folded.add(e.player)}
  }
  $('replayState').innerHTML='<b>Action '+n+' / '+g.events.length+'　 Pot '+esc(pot)+'　 Board '+esc(board)+'</b>'+
    grid(['Player','Card','Stack','Bet','Result'],g.players.map((p,i)=>[p.name+(i===g.dealer_button?' Ⓓ':''),p.hole_cards,stacks[i],bets[i],folded.has(i)?'Fold':n===g.events.length?signed(p.net):'—']))
  $('replay').innerHTML='<h3>'+esc(g.game_id)+'</h3>'+g.players.map(p=>esc(p.name)+' '+esc(p.hole_cards)+' · '+esc(p.starting_stack)).join('　')+
   events({...g,events:ev})+(n===g.events.length?'<h3>'+summary(g)+'</h3>'+settlements(g):'')
  $('replay').scrollTop=$('replay').scrollHeight
  if(n===g.events.length)stop()
}
$('back').onclick=()=>choose(index-1)
$('forward').onclick=()=>choose(index+1)
$('step').oninput=replay
$('prev').onclick=()=>{$('step').stepDown();replay()}
$('advance').onclick=()=>{$('step').stepUp();replay()}
$('auto').onclick=()=>{
  if(timer)return stop()
  if($('step').value===$('step').max)$('step').value=0
  replay();$('auto').textContent='Pause';timer=setInterval($('advance').onclick,850)
}
$('analyse').onclick=async()=>{
  stop()
  let data=await rpc({op:'trees',id:filtered[index].game_id})
  explore(data.trees,data.reconstructed)
}
send('state')
