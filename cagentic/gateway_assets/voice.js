/* Voice chat: talking with Cagentic without touching anything.

   The page has the microphone and the loudspeaker, because the browser can take its own voice out of
   what the microphone hears; the recognising and speaking is done by the app on this computer
   (voice.py). What was said goes out like a typed message, so it is an ordinary chat, and the reply
   is read out sentence by sentence while it is still being written. Somebody who speaks meanwhile
   is listened to: the voice stops, and goes on only if it was nothing (a cough, "mhm").

   The same ears write what is dictated with the microphone button, once they are on this computer.
   Loaded before app.js and only used after it: nothing here runs by itself. */
const VOICE_RATE=16000, VOICE_SIDE_TALK=.25, VOICE_IDLE_MS=10*60*1000;
const vc={on:false, dictating:false, starting:false, status:null, page:'', gone:0, run:0, turn:0, toSay:[], playing:new Set()};

// ---- WHAT IT NEEDS ------------------------------------------------------------
async function voiceStatus(){
  const s=await api('/api/voice'); vc.status=s; drawVoiceSetup();
  if(s.downloading) voicePoll();
  return s;
}
function voicePoll(){
  if(vc.polling) return;
  vc.polling=setTimeout(async()=>{
    vc.polling=0;
    let s; try{ s=await voiceStatus(); }catch(e){ voicePoll(); return; }
    if(s.downloading) return;
    if(s.installed){
      if($('#voiceModal').classList.contains('hidden')) toast('Voice chat is ready.',false,{label:'Start',run:voiceStart});
    }else if(s.problem&&$('#voiceModal').classList.contains('hidden')) toast(s.problem,true);
  },1000);
}
function voiceLine(s){
  if(!s.downloading) return '';
  const part=Math.floor(100*s.completed/Math.max(1,s.total));
  return (s.waiting?'Waiting for the connection\u2026 ':'Downloading\u2026 ')+part+'%';
}
function drawVoiceSetup(){
  const s=vc.status; if(!s) return;
  const mic=$('#micBtn');
  if(s.installed&&mic.classList.contains('unavailable')){ mic.classList.remove('unavailable'); mic.removeAttribute('aria-disabled'); mic.title='Voice input'; }
  const line=voiceLine(s), error=s.supported?s.problem:'Voice chat doesn\u2019t work on this kind of computer yet.';
  $('#vmSize').textContent=s.installed?'Everything it needs is on this computer.':'It is a one-time download of '+s.size+'.';
  $('#vmError').hidden=!error; $('#vmError').textContent=error||'';
  $('#vmProgress').hidden=!s.downloading; $('#vmBar').style.width=100*s.completed/Math.max(1,s.total)+'%'; $('#vmLine').textContent=line;
  $('#vmCancel').textContent=s.downloading?'Stop download':'Not now';
  const go=$('#vmGo'); go.disabled=s.downloading||!s.supported; go.textContent=s.installed?'Start talking':'Download';
  // The same in Settings > Voice.
  $('#stVcState').textContent=line||(error?error:s.installed?'On this computer. '+($('#voiceBtn').hidden?'It works in the app there, not on this device.':'Start it with the button beside the microphone.'):'Needs a one-time download of '+s.size+'.');
  const btn=$('#stVcBtn'); btn.hidden=!s.supported; btn.textContent=s.downloading?'Stop download':s.installed?'Remove':'Download';
  $('#stVcVoices').hidden=$('#stVcSample').hidden=!s.installed;
  const pick=$('#setChatVoice');
  if(pick.options.length!==s.voices.length) pick.replaceChildren(...s.voices.map(v=>new Option(v,v)));
  pick.value=s.voices.includes(prefs.chatVoice)?prefs.chatVoice:s.voices[0];
}
async function voiceDo(what,body={}){
  try{ vc.status=await api('/api/voice/'+what,body); drawVoiceSetup(); if(vc.status.downloading) voicePoll(); return true; }
  catch(e){ toast(e.message,true); return false; }
}
function voiceSetUp(){ drawVoiceSetup(); openDialog('#voiceModal','#vmGo'); }

// ---- THE MICROPHONE -----------------------------------------------------------
// Made in the moment of the click: a browser lets only that one make sound later.
function voiceSound(){
  let mic; try{ mic=new AudioContext({sampleRate:VOICE_RATE}); }catch(e){ mic=new AudioContext(); }
  const out=new AudioContext(), meter=out.createAnalyser(); meter.fftSize=512; meter.connect(out.destination);
  return {mic,out,meter};
}
async function voiceOpenMic(sound,hear,lost){
  if(!navigator.mediaDevices||!navigator.mediaDevices.getUserMedia) throw new Error(micNotAllowed());
  let stream;
  try{ stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true,channelCount:1}}); }
  catch(e){
    throw new Error(e.name==='NotFoundError'?'No microphone was found.':e.name==='NotReadableError'?'Another program is using the microphone.':micNotAllowed());
  }
  sound.stream=stream; stream.getAudioTracks()[0].onended=lost;
  let source;
  try{ source=sound.mic.createMediaStreamSource(stream); }
  catch(e){ sound.mic.close(); sound.mic=new AudioContext(); source=sound.mic.createMediaStreamSource(stream); }   // Firefox
  await sound.mic.audioWorklet.addModule('/voice-mic.js');
  const node=new AudioWorkletNode(sound.mic,'mic',{numberOfOutputs:0,channelCount:1,channelCountMode:'explicit'});
  node.port.onmessage=e=>hear(e.data); source.connect(node);
  if(sound.mic.state!=='running') await sound.mic.resume();
}
function voiceCloseSound(sound){
  if(sound.stream) sound.stream.getTracks().forEach(t=>{ t.onended=null; t.stop(); });
  for(const c of [sound.mic,sound.out]) if(c&&c.state!=='closed') c.close().catch(()=>{});
}

// ---- BEGINNING AND ENDING -----------------------------------------------------
async function voiceStart(){
  if(vc.on||vc.starting||!state.bootReady) return;
  if(!state.settings.model){ toast('Choose a model first. It is the one you will talk with.'); toggleModelMenuSoon(); return; }
  dropDictation();
  await voiceListen(true);
}
// Both voice chat and dictation: open the microphone, load the models, hear.
async function voiceListen(speaks){
  const mine=++vc.gone, sound=voiceSound(); vc.starting=true;
  Object.assign(vc,{sound,page:newReplyId(),chunks:[],talked:0,talking:false,soFar:'',heardAt:performance.now(),muted:false,level:0,next:''});
  const over=()=>mine!==vc.gone;
  try{
    const s=await voiceStatus(); if(over()) return false;
    if(!s.installed){ voiceCloseSound(sound); vc.starting=false; voiceSetUp(); return false; }
    vc.on=speaks; vc.dictating=!speaks; voiceLeave(); voiceShow(); if(!speaks) setVoiceInputState(true);
    // What is said while the models load is kept, and heard as soon as they are there.
    await Promise.all([
      voiceOpenMic(sound,piece=>{ if(!over()) voicePiece(piece); },()=>voiceEnd('The microphone was disconnected.')),
      api('/api/voice/start',{page:vc.page,speaks}),
    ]);
    if(over()) return false;
    vc.starting=false; vc.afresh=true; vc.heardAt=performance.now(); voicePaint(); voicePump(mine);
    if(speaks) voiceWarm();
    return true;
  }catch(e){ if(!over()) voiceEnd(e.message); voiceCloseSound(sound); return false; }
}
function voiceEnd(why){
  if(!vc.on&&!vc.dictating&&!vc.starting) return;
  const was=vc.dictating; vc.gone++;
  voiceLeave(); voiceCloseSound(vc.sound);
  Object.assign(vc,{on:false,dictating:false,starting:false,chunks:[]});
  api('/api/voice/stop',{page:vc.page}).catch(()=>{});
  if(was) setVoiceInputState(false);
  voiceShow(); if(why) toast(why,true);
  if(!TOUCHED&&!_visibleDialog()) input.focus({preventScroll:true});
}
function voiceMute(){
  vc.muted=!vc.muted;
  if(vc.sound.stream) vc.sound.stream.getAudioTracks().forEach(t=>{ t.enabled=!vc.muted; });   // silence goes on arriving
  vc.heardAt=performance.now(); voicePaint();
}

// The model comes into memory while the first words are being said.
function voiceWarm(){
  const spec=state.settings.model; if(mm.switching||state.busy||!spec) return;
  if(/^(idle|starting)$/.test(modelState(spec).kind)&&mem.known){ _warmed=spec; loadModel(spec); }
  else readAhead();
}
function voiceEsc(){
  if(!vc.on){ voiceEnd(); return; }
  if(!vc.speaking&&!state.busy){ voiceEnd(); return; }
  voiceLeave(); if(state.busy) abortGeneration(); voicePaint();
}

// ---- HEARING ------------------------------------------------------------------
function voicePiece(piece){
  let sum=0; for(const v of piece) sum+=v*v;
  vc.level=Math.sqrt(sum/piece.length);
  vc.chunks.push(piece); if(vc.chunks.length>300) vc.chunks.shift();   // half a minute, when nobody takes them
  if(vc.woken) vc.woken();
}
async function voicePump(mine){
  let failed=0;
  while(mine===vc.gone){
    if(!vc.chunks.length){ await new Promise(go=>vc.woken=go); continue; }
    const some=vc.chunks.splice(0), all=new Float32Array(some.reduce((n,c)=>n+c.length,0));
    let at=0; for(const c of some){ all.set(c,at); at+=c.length; }
    let d;
    try{
      const r=await fetch('/api/voice/hear?page='+encodeURIComponent(vc.page)+(vc.afresh?'&afresh=1':''),{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:all});
      d=await r.json(); if(mine!==vc.gone) return;
      if(!r.ok){ voiceEnd(d.error||'Voice chat has stopped.'); return; }
    }catch(e){
      if(mine!==vc.gone) return;
      if(++failed>3){ voiceEnd('Cagentic isn\u2019t responding, so voice chat has ended.'); return; }
      vc.chunks.unshift(all); await new Promise(go=>setTimeout(go,400*failed)); continue;
    }
    failed=0; vc.afresh=false;
    if(d.over){ voiceEnd(vc.on?'Voice chat has ended here. It was started in another window.':''); return; }
    voiceHeard(d,all.length/VOICE_RATE);
  }
}
function voiceHeard(d,seconds){
  const was=vc.talking; vc.talking=d.talking; vc.soFar=d.so_far||(d.talking?vc.soFar:'');
  if(d.talking||d.said||d.so_far) vc.heardAt=performance.now();
  if(d.talking){
    vc.talked=was?vc.talked+seconds:seconds;
    if(vc.talked>=VOICE_SIDE_TALK) voiceHold();
  }else if(!d.said&&!d.so_far&&vc.held) voiceGoOn();
  if(d.said){ vc.soFar=''; if(vc.dictating) voiceWrite(d.said); else voiceTurn(d.said); }
  const quiet=performance.now()-vc.heardAt;
  if(vc.dictating&&quiet>(vc.wrote?4000:15000)){ const none=!vc.wrote; voiceEnd(none?'Nothing was heard. Try again.':''); return; }
  if(vc.on&&!state.busy&&!vc.speaking&&quiet>VOICE_IDLE_MS){ voiceEnd(); toast('Voice chat has ended, because nobody spoke for ten minutes.'); return; }
  voicePaint();
}
const _voiceWords=t=>(t.toLowerCase().match(/[\p{L}\p{N}]+/gu)||[]);
// The browser takes the voice out of what the microphone hears, but not all of it on every computer.
// Three words in a row that it has just said are its own.
function voiceIsEcho(text){
  if(!vc.speaking&&performance.now()-(vc.spokeAt||0)>1500) return false;
  const words=_voiceWords(text);
  return words.length>2&&(' '+_voiceWords(vc.spoken||'').join(' ')+' ').includes(' '+words.join(' ')+' ');
}
const VOICE_STOP=/^\W*(?:(?:ok(?:ay)?|please|hey|no)\W+)?(?:stop(?: it| talking| that)?|wait|hold on|be quiet|quiet|shut up|never ?mind|pause|cancel|stopp|sei still|warte|halt|arr[e\u00ea]te|para|basta)(?:\W+please)?\W*$/i;
async function voiceTurn(text){
  if(voiceIsEcho(text)){ voiceGoOn(); return; }
  const card=openCard();
  if(card){
    // A yes is only ever given on the screen: a word heard wrong must not delete a file.
    if(card._say&&!VOICE_STOP.test(text)){ voiceQuiet(); card._say(text); }
    else voiceTell('I need your answer on the screen.','en');
    return;
  }
  voiceLeave();
  const mine=vc.gone;
  if(VOICE_STOP.test(text)){ if(state.busy) abortGeneration(); return; }
  vc.next=vc.next?vc.next+' '+text:text;   // said while the one before was being stopped
  if(vc.sending) return;
  vc.sending=true;
  try{
    if(state.busy) await abortGeneration();
    for(let i=0;(state.busy||live.stopping||state.creatingChat)&&i<100;i++) await new Promise(go=>setTimeout(go,50));
  }finally{ vc.sending=false; }
  const said=vc.next; vc.next='';
  if(mine!==vc.gone||!said) return;
  if(state.busy||commandIn(said)){ voiceTell('That didn\u2019t work. Please say it again.','en'); return; }
  vc.got=false; vc.asked=said;
  const turn=vc.turn, going=send(said,{spoken:true}); vc.reading=live; voicePaint();
  await going;
  // It never got to the model. What was said is in the message box, and the chat says why.
  if(mine===vc.gone&&turn===vc.turn&&!vc.got&&input.value.includes(said)) voiceEnd();
}

// ---- SPEAKING -----------------------------------------------------------------
// The events of a reply, as `handle` in app.js gets them.
function voiceReads(k,d){
  if(!vc.on||vc.reading!==live) return;
  vc.got=true;
  if(k==='delta'){ vc.raw+=d.text||''; voiceCut(false); }
  else if(k==='assistant'||k==='narration'){
    const full=d.text||'', done=vc.raw.slice(0,vc.at);
    if(!vc.raw) vc.raw=full; else if(full.startsWith(done)) vc.raw=full;
    voiceCut(true); vc.raw=''; vc.at=0;
  }
  else if(k==='tool_call'){ vc.raw=''; vc.at=0; }   // a call that was written out as text
  else if(k==='permission'&&!('answer' in d)) voiceTell('I need your OK on the screen.','en');
  else if(k==='question'&&!('answer' in d)) voiceTell([d.question,...(Array.isArray(d.options)?d.options:[])].filter(Boolean).map(t=>plain(String(t))).join(' '));
  else if(k==='error') voiceTell('That didn\u2019t work. The reason is on the screen.','en');
  else if(k==='done') voiceCut(true);
  voicePaint();
}
const _SHORT_FORM=/(?:\b(?:mr|mrs|ms|dr|st|prof|vs|e\.g|i\.e|etc|approx|no|z\.b|bzw|ca)|(?:^|\s)\d{1,3}|\b\p{L})\.$/iu;
// Cuts what can be said off the front of the reply. *all*: nothing more is coming.
function voiceCut(all){
  for(;;){
    let rest=vc.raw.slice(vc.at); if(!rest) return;
    const fence=rest.indexOf('```');
    if(fence>=0&&!rest.slice(0,fence).trim()){
      // Code, a chart, a table: that is for the eyes.
      const end=rest.indexOf('```',fence+3); if(end<0&&!all) return;
      vc.at=end<0?vc.raw.length:vc.at+end+3; if(voiceLang()==='en') voiceSay('It\u2019s on the screen.','en'); continue;
    }
    const whole=all||fence>=0; if(fence>=0) rest=rest.slice(0,fence);
    let end=0; const least=vc.toSay.length||vc.speaking?24:2;
    for(const m of rest.matchAll(/[.!?\u2026]+["')\]*_\u201d]*(?=\s)|\n+|[\u3002\uff01\uff1f]/gu)){
      const upTo=m.index+m[0].length;
      if(rest.slice(0,upTo).trim().length<least||_SHORT_FORM.test(rest.slice(0,upTo))) continue;
      end=upTo; break;
    }
    if(!end&&rest.length>260){ const cut=rest.slice(0,240); end=Math.max(cut.lastIndexOf(', '),cut.lastIndexOf('; ')); if(end<80) end=cut.lastIndexOf(' '); end=end>0?end+1:240; }
    if(!end){ if(!whole) return; end=rest.length; }
    vc.at+=end;
    // A table row or a formula of a hundred signs isn't speech either.
    const words=plain(rest.slice(0,end)).replace(/\p{Extended_Pictographic}|\u200d|\ufe0f/gu,'').trim();
    if(/[\p{L}\p{N}]/u.test(words)) voiceSay(words);
  }
}
function voiceLang(){ return languageOf(vc.raw.length>60?vc.raw:(vc.asked||'')+' '+vc.raw); }
function voiceTell(words,lang){ if(vc.on){ voiceQuiet(); voiceSay(words,lang||languageOf(words)); } }
function voiceSay(text,lang){
  if(lang){ if(vc.told===text) return; vc.told=text; }   // three blocks of code are mentioned once
  vc.toSay.push({text,lang:lang||voiceLang()}); vc.speaking=true; voiceWork();
}
// One after the other: fetched at most two sentences ahead, and played without a gap.
async function voiceWork(){
  if(vc.working===vc.run) return;
  const run=vc.working=vc.run, out=vc.sound.out, still=()=>run===vc.run;
  const room=n=>new Promise(go=>{ const look=()=>!still()||vc.playing.size<=n?go():setTimeout(look,40); look(); });
  try{
    while(still()&&vc.toSay.length){
      const next=vc.toSay.shift();
      if(!vc.status.languages.includes(next.lang)){ await room(0); if(still()) await voiceByBrowser(next.text,still); continue; }
      const r=await fetch('/api/voice/say',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:next.text,lang:next.lang,voice:prefs.chatVoice,speed:parseFloat(prefs.voiceRate)||1})});
      if(!still()) return;
      if(!r.ok) throw new Error((await r.json().catch(()=>({}))).error||'Cagentic can\u2019t speak at the moment.');
      const samples=new Float32Array(await r.arrayBuffer()), rate=+r.headers.get('X-Rate'); if(!still()) return;
      if(samples.length&&rate){
        const sound=out.createBuffer(1,samples.length,rate); sound.copyToChannel(samples,0);
        const from=out.createBufferSource(); from.buffer=sound; from.connect(vc.sound.meter);
        const at=Math.max(out.currentTime+.03,vc.until||0); vc.until=at+sound.duration;
        vc.playing.add(from); from.onended=()=>{ vc.playing.delete(from); voiceMaybeDone(run); };
        from.start(at); vc.spoken=((vc.spoken||'')+' '+next.text).slice(-900); voicePaint();
      }
      await room(1);
    }
  }catch(e){ if(still()){ voiceQuiet(); toast(e.isNetworkError||e instanceof TypeError?'Cagentic isn\u2019t responding.':e.message,true); } }
  finally{ if(vc.working===run) vc.working=-1; if(still()&&vc.toSay.length) voiceWork(); voiceMaybeDone(run); }
}
// A language the voices don't have (Chinese, for example) is read by one of this device's own.
function voiceByBrowser(text,still){
  const voice=window.speechSynthesis&&pickVoice(text); if(!voice) return Promise.resolve();
  return new Promise(go=>{
    const u=new SpeechSynthesisUtterance(text); u.voice=voice; u.rate=parseFloat(prefs.voiceRate)||1;
    vc.spoken=((vc.spoken||'')+' '+text).slice(-900);
    const look=setInterval(()=>{ if(!still()) end(); },100), end=()=>{ clearInterval(look); go(); };
    u.onend=u.onerror=end; speechSynthesis.speak(u);
  });
}
function voiceMaybeDone(run){
  if(run!==vc.run||vc.toSay.length||vc.playing.size||vc.working===run) return;
  if(vc.speaking){ vc.speaking=false; vc.spokeAt=vc.heardAt=performance.now(); voicePaint(); }
}
// Stop at once, and forget what was still to be said.
function voiceQuiet(){
  vc.run++; vc.toSay=[]; vc.until=0; vc.held=false; vc.raw=''; vc.at=0; vc.told='';
  for(const from of vc.playing){ from.onended=null; try{ from.stop(); }catch(e){} }
  vc.playing=new Set();
  if(vc.speaking){ vc.speaking=false; vc.spokeAt=performance.now(); if(window.speechSynthesis) speechSynthesis.cancel(); }
  if(vc.sound&&vc.sound.out.state==='suspended') vc.sound.out.resume();
}
// And don't read the rest of this reply either.
function voiceLeave(){ vc.turn++; vc.reading=null; voiceQuiet(); }
// Somebody speaks: wait, until it is clear whether it was for us.
function voiceHold(){ if(vc.speaking&&!vc.held){ vc.held=true; vc.sound.out.suspend(); if(window.speechSynthesis) speechSynthesis.pause(); } }
function voiceGoOn(){ if(vc.held){ vc.held=false; vc.sound.out.resume(); if(window.speechSynthesis) speechSynthesis.resume(); } }

// ---- DICTATION ----------------------------------------------------------------
async function voiceDictate(){
  vc.wrote=false;
  await voiceListen(false);
}
function voiceWrite(text){
  const from=input.selectionStart??input.value.length, to=input.selectionEnd??from, left=input.value.slice(0,from), right=input.value.slice(to);
  const words=(left&&!/\s$/.test(left)?' ':'')+text+(right&&!/^\s/.test(right)?' ':'');
  input.value=left+words+right; input.setSelectionRange(from+words.length,from+words.length); vc.wrote=true;
  autoGrow(); syncComposerState(); scheduleDraftSave();
}

// ---- ON THE SCREEN ------------------------------------------------------------
function voicePhase(){
  if(vc.starting) return ['starting','Getting ready\u2026'];
  if(openCard()&&!vc.speaking) return ['waiting',openCard()._say?'Waiting for your answer':'Waiting for your OK on the screen'];
  if(vc.talking&&!vc.muted) return ['hearing','Listening\u2026'];
  if(vc.speaking) return ['speaking','Speaking'];
  if(state.busy||vc.sending) return ['thinking',live.toolRows&&wait.phase==='tool'?'Working on it\u2026':'Thinking\u2026'];
  return vc.muted?['muted','Your microphone is off']:['listening','Listening'];
}
function voiceShow(){
  $('#voiceBar').classList.toggle('hidden',!vc.on); $('#cmdBox').classList.toggle('hidden',vc.on);
  $('#app').classList.toggle('voice-on',vc.on);
  if(vc.on){ voicePaint(); $('#voiceBar').focus({preventScroll:true}); voiceMove(); }
}
function voicePaint(){
  if(!vc.on) return;
  const [phase,words]=voicePhase(), bar=$('#voiceBar'), says=$('#voiceState');
  bar.dataset.phase=phase;
  if(says.textContent!==words) says.textContent=words;
  const hint=vc.soFar||(phase==='speaking'&&!vc.muted?'Speak to interrupt':phase==='listening'?'Just talk. Say \u201cstop\u201d to stop.':''), line=$('#voiceSoFar');
  if(line.textContent!==hint) line.textContent=hint;
  line.classList.toggle('words',!!vc.soFar);
  const mute=$('#voiceMute'), label=vc.muted?'Turn the microphone on':'Turn the microphone off';
  mute.setAttribute('aria-pressed',vc.muted?'true':'false'); mute.title=label; mute.setAttribute('aria-label',label);
  mute.querySelector('use').setAttribute('href',vc.muted?'#i-mic-off':'#i-mic');
}
// The ring grows with the voice that is heard, yours or its own.
function voiceMove(){
  if(!vc.on||vc.moving) return;
  const ring=$('#voiceRing'), wave=new Float32Array(512); let now=0; vc.moving=true;
  const step=()=>{
    if(!vc.on){ vc.moving=false; return; }
    let level=0;
    if(vc.speaking&&!vc.held){ vc.sound.meter.getFloatTimeDomainData(wave); let sum=0; for(const v of wave) sum+=v*v; level=Math.sqrt(sum/wave.length); }
    else if(!vc.muted&&!vc.starting) level=vc.level;
    now+=(Math.min(1,level*6)-now)*.25; ring.style.setProperty('--level',now.toFixed(3));
    requestAnimationFrame(step);
  };
  step();
}
async function voiceSample(){
  const btn=$('#stVcPlay'); if(btn.disabled) return;
  const own=!vc.on, page=newReplyId(), sound=own?voiceSound():vc.sound; btn.disabled=true; btn.lastChild.textContent='One moment\u2026';
  try{
    if(own) await api('/api/voice/start',{page});
    const r=await fetch('/api/voice/say',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:'Hi, I\u2019m '+$('#setChatVoice').value+'. This is how I sound when we talk.',voice:$('#setChatVoice').value,lang:'en',speed:parseFloat(prefs.voiceRate)||1})});
    if(!r.ok) throw new Error((await r.json()).error);
    const samples=new Float32Array(await r.arrayBuffer()), buffer=sound.out.createBuffer(1,samples.length,+r.headers.get('X-Rate')); buffer.copyToChannel(samples,0);
    const from=sound.out.createBufferSource(); from.buffer=buffer; from.connect(sound.out.destination);
    await new Promise(go=>{ from.onended=go; from.start(); });
  }catch(e){ stStatus(e.message||'Couldn\u2019t play the sample.',true); }
  if(own){ voiceCloseSound(sound); api('/api/voice/stop',{page}).catch(()=>{}); }
  btn.disabled=false; btn.lastChild.textContent='Play sample';
}
// Called once by app.js, when the rest of the page is there.
function voiceWire(){
  // The microphone needs an address the browser trusts: this computer's own. A phone has plain http,
  // and in Chrome's side panel the page is a guest, which gets none.
  $('#voiceBtn').hidden=!window.isSecureContext||window.top!==window;
  voiceStatus().catch(()=>{});
  $('#voiceBtn').onclick=voiceStart; $('#voiceEnd').onclick=()=>voiceEnd(); $('#voiceMute').onclick=voiceMute;
  $('#vmGo').onclick=()=>{ if(vc.status&&vc.status.installed){ closeDialog('#voiceModal'); voiceStart(); } else voiceDo('download'); };
  $('#vmCancel').onclick=()=>{ if(vc.status&&vc.status.downloading) voiceDo('cancel'); else closeDialog('#voiceModal'); };
  $('#vmClose').onclick=()=>closeDialog('#voiceModal');
  $('#stVcBtn').onclick=()=>{
    const s=vc.status||{};
    if(s.downloading) voiceDo('cancel');
    else if(!s.installed) voiceDo('download');
    else showConfirm('This frees '+s.size+'. You can download it again at any time.',()=>{ voiceEnd(); voiceDo('remove'); },{title:'Remove voice chat?',ok:'Remove'});
  };
  $('#setChatVoice').onchange=e=>{ setPref('chatVoice',e.target.value); stStatus('Saved'); };
  $('#stVcPlay').onclick=voiceSample;
  window.addEventListener('pagehide',()=>{ if(vc.on||vc.dictating) fetch('/api/voice/stop',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({page:vc.page}),keepalive:true}).catch(()=>{}); });
}
