// The page a phone enters its code on (pair.html). What it gets back is a cookie that no script can
// read, so there is nothing to keep here.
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
const digits=()=>code.value.replace(/[\s-]/g,'');
async function pair(){
  if(busy) return;
  if(digits().length<6){ say('The code has six digits.'); code.focus(); return; }
  busy=true; go.disabled=true; go.textContent='Pairing\u2026'; say('');
  try{
    const r=await fetch('/api/pair',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({code:digits(),name:deviceName()})});
    const answer=await r.json().catch(()=>({}));
    if(r.ok){ location.replace('/'); return; }
    say(answer.error||'That didn\u2019t work. Try again.'); code.value='';
  }catch(e){ say('Your computer didn\u2019t answer. Check that it is awake and that Tailscale is on here too.'); }
  busy=false; go.disabled=false; go.textContent='Pair'; code.focus();
}
code.oninput=()=>{ say(''); if(digits().length===6) pair(); };
document.getElementById('form').onsubmit=e=>{ e.preventDefault(); pair(); };
