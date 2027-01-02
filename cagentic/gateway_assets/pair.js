// The page a phone enters its code on (pair.html). What it gets back is a cookie that no script can
// read. Phones lose it now and then, and the code was asked for again. So before it asks, this page shows
// the computer what is left: the key as app.js keeps it, and which device this is for Tailscale.
const code=document.getElementById('code'), go=document.getElementById('go'), said=document.getElementById('said');
let busy=false;
function say(text){ said.textContent=text; if(text) code.setAttribute('aria-invalid','true'); else code.removeAttribute('aria-invalid'); }
// What the computer lists it as, where it can be removed again. An iPad says that it is a Mac.
function deviceName(){
  const agent=navigator.userAgent;
  if(/iPhone/.test(agent)) return 'iPhone';
  if(/iPad/.test(agent)||(/Macintosh/.test(agent)&&navigator.maxTouchPoints>1)) return 'iPad';
  if(/Android/.test(agent)) return /Mobile/.test(agent)?'Android phone':'Android tablet';
  return /Macintosh/.test(agent)?'Mac':/Windows/.test(agent)?'Windows PC':'Browser';
}
const KEY='cagentic_device', TRIED='cagentic_came_back';
const post=(path,body,wait)=>fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:AbortSignal.timeout(wait)});
let ask='';
async function ticket(){
  if(!ask) return '';
  try{ return (await (await fetch(ask+'/ticket',{signal:AbortSignal.timeout(3000)})).json()).ticket||''; }catch(e){ return ''; }
}
async function again(body){
  const r=await post('/api/pair/again',body,8000); if(!r.ok) return false;
  const answer=await r.json(); ask=answer.ask||'';
  return answer.paired;
}
async function comeBack(){
  let key='', last=0;
  try{ key=localStorage.getItem(KEY)||''; last=+sessionStorage.getItem(TRIED)||0; }catch(e){}
  // Here again right after it worked: this browser keeps no cookies, and would go round for ever.
  if(Date.now()-last<15000) return false;
  let known=false;
  try{
    known=await again({key});
    if(!known&&ask){ const shown=await ticket(); if(shown) known=await again({ticket:shown}); }
    // Removed in Settings, so the key opens nothing any more.
    if(!known) try{ localStorage.removeItem(KEY); }catch(e){}
  }catch(e){}
  if(known){ try{ sessionStorage.setItem(TRIED,Date.now()); }catch(e){} location.replace('/'); }
  return known;
}
comeBack().then(known=>{
  if(known) return;
  document.getElementById('wait').hidden=true; document.querySelector('main').hidden=false; code.focus();
});
const digits=()=>code.value.replace(/[\s-]/g,'');
async function pair(){
  if(busy) return;
  if(digits().length<6){ say('The code has six digits.'); code.focus(); return; }
  busy=true; go.disabled=true; go.textContent='Pairing\u2026'; say('');
  try{
    const r=await post('/api/pair',{code:digits(),name:deviceName(),ticket:await ticket()},20000);
    const answer=await r.json().catch(()=>({}));
    if(r.ok){ location.replace('/'); return; }
    say(answer.error||'That didn\u2019t work. Try again.'); code.value='';
  }catch(e){ say('Your computer didn\u2019t answer. Check that it is awake and that Tailscale is on here too.'); }
  busy=false; go.disabled=false; go.textContent='Pair'; code.focus();
}
code.oninput=()=>{ say(''); if(digits().length===6) pair(); };
document.getElementById('form').onsubmit=e=>{ e.preventDefault(); pair(); };
