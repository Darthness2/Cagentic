'use strict';
// Pictures that Cagentic makes: how one stands in a reply, and the Pictures tab of the Models window.
// Loaded before app.js and uses its helpers ($, esc, api, mbDraw, ...), so nothing here runs by itself.

// -- in a reply --
// What came of a step that makes one. The picture stands below the steps like a part of the answer:
// folded away under "Used 1 tool" nobody would see what they had asked for.
function showMadePicture(body){
  if(!body) return;
  if(body.needs==='picture model'){
    const box=document.createElement('div'); box.className='picture-setup';
    box.innerHTML='<button class="mb-btn" type="button"><svg class="ico sm" aria-hidden="true"><use href="#i-image"/></svg>Choose a picture model</button>';
    box.firstChild.onclick=()=>openModels('images');
    addPart(box); return;
  }
  if(!body.picture) return;
  const box=document.createElement('figure'); box.className='made-picture';
  box.innerHTML='<span class="made-picture-name" data-picture="'+esc(body.picture)+'">'+esc(body.text||'Picture')+'</span><figcaption></figcaption>';
  for(const [label,how] of [['Open','open'],['Show in folder','folder']]){
    const b=document.createElement('button'); b.type='button'; b.className='cb-act'; b.textContent=label;
    b.onclick=()=>showFile(body.picture,how); box.lastChild.append(b);
  }
  addPart(box); showPictures(box);
}

// -- the Pictures tab --
const pics={now:null,error:'',timer:0};
function picsShow(){
  if(pics.now) picsDraw(); else $('#mbDetail').innerHTML='<div class="mb-rec-page">'+mbSkeleton(3)+'</div>';
  picsPoll();
}
// A download goes on after the window is closed, so this does too, and says when it is done.
async function picsPoll(){
  clearTimeout(pics.timer);
  try{ picsTake(await api('/api/images')); pics.error=''; }catch(e){ pics.error=mbWhy(e); picsDraw(); }
  if(pics.now&&pics.now.downloading) pics.timer=setTimeout(picsPoll,mbIsOpen()?700:3000);
}
function picsTake(now){
  const was=pics.now&&pics.now.downloading; pics.now=now;
  const done=was&&!now.downloading&&now.models.find(m=>m.id===was);
  if(done&&done.installed) mbToast(done.name+' is ready. Ask for a picture in any chat.');
  else if(done&&now.problem) mbToast(now.problem,true);
  picsDraw();
}
async function picsDo(what,model){
  try{ picsTake(await api('/api/images/'+what,{model})); }catch(e){ mbToast(mbWhy(e),true); }
  picsPoll();
}
function picsFoot(m,now){
  if(now.downloading===m.id){
    const pct=now.total?Math.min(100,Math.floor(now.completed*100/now.total)):0;
    return '<span class="mb-line">'+(now.waiting?'No connection. It goes on by itself.':esc(fmtSize(now.completed)||'0 MB')+' of '+esc(fmtSize(now.total)))+'</span>'+
      '<span class="picture-acts"><span class="mb-inline-progress" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="'+pct+'" aria-label="Downloading '+esc(m.name)+'"><i style="width:'+pct+'%"></i><b>'+pct+'%</b></span>'+
      '<button class="mb-btn quiet" type="button" data-do="cancel">Cancel</button></span>';
  }
  if(m.installed){
    const two=now.models.filter(x=>x.installed).length>1, used=two&&now.chosen===m.id;
    return '<span class="mb-line">Installed</span><span class="picture-acts"><button class="mb-btn quiet" type="button" data-do="remove">Delete</button>'+
      (used?'<span class="mb-state-pill ok"><svg class="ico" aria-hidden="true"><use href="#i-check"/></svg>In use</span>':two?'<button class="mb-btn" type="button" data-do="choose">Use</button>':'')+'</span>';
  }
  return '<span class="mb-line">'+esc(fmtSize(m.size))+' to download</span>'+
    (now.downloading||m.fit==='no'?'':'<button class="mb-btn'+(m===now.models[0]?' primary':'')+'" type="button" data-do="download">'+(now.failed===m.id?'Try again':'Download')+'</button>');
}
function picsDraw(){
  const box=$('#mbDetail'), now=pics.now; if(mb.tab!=='images'||!mbIsOpen()) return;
  if(!now){ mbFail(box,'This couldn\u2019t be loaded',pics.error,picsShow); return; }
  if(!now.supported){ box.innerHTML='<div class="mb-rec-page">'+mbEmpty('Not on this computer','Making pictures needs Windows, Linux or a Mac with an Apple chip.')+'</div>'; return; }
  const cards=now.models.map(m=>'<div class="mb-pick" data-row="'+esc(m.id)+'"><div class="mb-pick-head"><span class="mb-eyebrow">'+(m.edits?'Makes and changes pictures':'Makes pictures')+'</span>'+mbFit(m.fit,m.fit_note)+'</div>'+
    '<h4>'+esc(m.name)+'</h4><p>'+esc(m.about)+'</p>'+
    (now.failed===m.id?'<p class="picture-problem" role="alert">'+esc(now.problem)+'</p>':'')+
    '<span class="mb-line picture-from">'+esc(m.maker)+' \u00b7 <a class="mb-linkbtn" href="'+esc(safeUrl(m.page))+'" target="_blank" rel="noopener noreferrer">Apache 2.0</a></span>'+
    '<div class="mb-pick-foot">'+picsFoot(m,now)+'</div></div>').join('');
  mbDraw(box,'<div class="mb-rec-page"><div class="mb-hw"><h3>Make pictures on this computer</h3><p>Download one of these, then ask for a picture in any chat. What you describe and what comes of it stay here.</p></div>'+
    '<div class="mb-picks">'+cards+'</div><p class="mb-footnote">Pictures are saved in the folder Cagentic in your Pictures. While one is made, your chat model leaves the memory and comes back afterwards. Made with <a class="mb-linkbtn" href="https://github.com/leejet/stable-diffusion.cpp" target="_blank" rel="noopener noreferrer">stable-diffusion.cpp</a>, which is free and open source.</p></div>');
  box.querySelectorAll('[data-do]').forEach(b=>b.onclick=()=>{
    const id=b.closest('[data-row]').dataset.row, what=b.dataset.do, m=now.models.find(x=>x.id===id);
    if(what==='remove') showConfirm('You can download it again later. Pictures you made with it stay.',()=>picsDo(what,id),{title:'Delete '+m.name+'?',ok:'Delete'});
    else if(mbBusy(b)) picsDo(what,id);
  });
}
