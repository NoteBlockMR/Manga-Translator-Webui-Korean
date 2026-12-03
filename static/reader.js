'use strict';
const $=id=>document.getElementById(id);
const parameters=new URLSearchParams(location.search);
const synth=window.speechSynthesis;
let pages=[],index=0,selected=null,activeData=null,generation=0,observer=null,speechGeneration=0,voices=[];
const cache=new Map();
let voiceProfiles={};
try{voiceProfiles=JSON.parse(localStorage.getItem('manga.readerVoices')||'{}');if(!voiceProfiles||typeof voiceProfiles!=='object'||Array.isArray(voiceProfiles))voiceProfiles={};}catch{}
const status=text=>{$('readerStatus').textContent=text;};
async function api(path){const r=await fetch(path);if(!r.ok)throw Error('페이지를 불러오지 못했습니다.');return r.json();}
function stopSpeech(){speechGeneration++;if(synth)synth.cancel();}
function profile(name){const value=Object.hasOwn(voiceProfiles,name)?voiceProfiles[name]:Object.hasOwn(voiceProfiles,'')?voiceProfiles['']:{};return value&&typeof value==='object'?value:{};}
function saveVoice(){
  const value={voice:$('voiceChoice').value,rate:Number($('voiceRate').value),pitch:Number($('voicePitch').value)};
  Object.defineProperty(voiceProfiles,$('voiceSpeaker').value,{value,writable:true,enumerable:true,configurable:true});
  localStorage.setItem('manga.readerVoices',JSON.stringify(voiceProfiles));
}
function loadVoice(){const p=profile($('voiceSpeaker').value);$('voiceChoice').value=p.voice||'';$('voiceRate').value=p.rate||1;$('voicePitch').value=p.pitch||1;}
function loadVoices(){
  if(!synth)return;
  voices=synth.getVoices();
  $('voiceChoice').replaceChildren(new Option('한국어 기본 음성',''));
  for(const voice of voices)$('voiceChoice').add(new Option(`${voice.name} (${voice.lang})${voice.localService?'':' · 온라인'}`,voice.voiceURI));
  loadVoice();
}
function updateSpeakers(data){
  const previous=$('voiceSpeaker').value;
  const names=[...new Set([...Object.keys(voiceProfiles),...data.regions.map(r=>r.speaker).filter(Boolean)])].filter(Boolean).sort();
  $('voiceSpeaker').replaceChildren(new Option('기본 음성',''));
  for(const name of names)$('voiceSpeaker').add(new Option(name,name));
  $('voiceSpeaker').value=names.includes(previous)?previous:'';
  loadVoice();
}
function spokenText(region){if(region.erase_only||region.translation_stale||region.duplicate_of)return '';const note=region.is_effect?region.effect_note:'';return region.translation_excluded?note:(region.translation||note);}
function say(regions){
  stopSpeech();
  if(!synth){status('이 브라우저에서는 음성 합성을 사용할 수 없습니다.');return;}
  const queue=regions.filter(r=>r.enabled&&spokenText(r));
  if(!queue.length){status('읽을 한국어 번역이나 효과음 해설이 없습니다.');return;}
  const token=speechGeneration;
  function next(position){
    if(token!==speechGeneration||position>=queue.length)return;
    const region=queue[position],p=profile(region.speaker||'');
    const utterance=new SpeechSynthesisUtterance(spokenText(region));
    const voice=voices.find(v=>v.voiceURI===p.voice)||voices.find(v=>v.lang.toLowerCase().startsWith('ko')&&v.localService)||voices.find(v=>v.lang.toLowerCase().startsWith('ko'));
    if(!voice){status('한국어 음성이 없습니다. 운영체제의 한국어 음성을 설치한 뒤 다시 열어 주세요.');return;}
    utterance.voice=voice;utterance.lang=voice.lang;utterance.rate=Math.max(.5,Math.min(2,p.rate||1));utterance.pitch=Math.max(.5,Math.min(2,p.pitch||1));
    utterance.onend=()=>{if(token!==speechGeneration)return;if(position+1<queue.length)next(position+1);else status('음성 재생을 마쳤습니다.');};
    utterance.onerror=event=>{if(token===speechGeneration&&event.error!=='canceled'&&event.error!=='interrupted')status('음성 재생에 실패했습니다. 다른 목소리를 선택해 주세요.');};
    status(`${region.speaker||'대사'} 읽는 중 · ${position+1}/${queue.length}`);
    synth.speak(utterance);
  }
  next(0);
}
function choose(data,region,node){
  stopSpeech();activeData=data;selected=region;
  index=pages.findIndex(p=>p.id===data.id);updatePosition();updateSpeakers(data);
  $('dialogueSpeaker').textContent=region.speaker||'선택한 대사';
  $('readerSource').textContent=region.source||'원문 없음';
  $('readerTranslation').textContent=spokenText(region)||'번역 또는 해설 없음';
  document.querySelectorAll('.hotspot.selected').forEach(el=>el.classList.remove('selected'));if(node)node.classList.add('selected');
  if(region.speaker){$('voiceSpeaker').value=region.speaker;loadVoice();}
  localStorage.setItem('manga.session',data.id);
  if($('speakOnClick').checked)say([region]);
}
function getPage(id){
  if(!cache.has(id))cache.set(id,api('/api/reader/'+id).catch(error=>{cache.delete(id);throw error;}));
  const page=cache.get(id);cache.delete(id);cache.set(id,page);
  while(cache.size>64)cache.delete(cache.keys().next().value);
  return page;
}
function placeholder(card,page){
  card.loadId=(card.loadId||0)+1;delete card.dataset.loading;
  const text=document.createElement('p');text.className='page-placeholder';text.textContent=page.filename;card.replaceChildren(text);
}
function imageUrl(data){return $('originalView').checked?data.original_url:data.output_url||data.original_url;}
async function fillPage(card,page,token){
  if(card.dataset.loading)return;
  const loadId=card.loadId=(card.loadId||0)+1;
  const current=()=>token===generation&&card.isConnected&&card.loadId===loadId&&card.dataset.near!=='false';
  card.dataset.loading='true';
  try{
    const data=await getPage(page.id);
    if(!current())return;
    card.replaceChildren();
    card.style.minHeight='0';
    const image=new Image();image.alt=data.filename;image.loading='lazy';image.width=data.width;image.height=data.height;card.append(image);
    const hotspots=document.createElement('div');hotspots.className='hotspots';hotspots.hidden=true;card.append(hotspots);
    function failed(message){
      if(!current())return;
      const text=document.createElement('p');text.className='page-placeholder';text.textContent=message;
      const retry=document.createElement('button');retry.textContent='다시 불러오기';retry.onclick=()=>{cache.delete(page.id);delete card.dataset.loading;fillPage(card,page,token);};
      card.replaceChildren(text,retry);
    }
    image.onload=()=>{if(current()&&image.isConnected)hotspots.hidden=false;};
    image.onerror=()=>failed('이미지를 불러오지 못했습니다. 최신 페이지를 다시 불러오세요.');
    const regions=data.regions.filter(r=>r.enabled&&Array.isArray(r.bbox)&&r.bbox.length===4);
    const area=r=>(r.bbox[2]-r.bbox[0])*(r.bbox[3]-r.bbox[1]);
    for(const region of [...regions].sort((a,b)=>area(b)-area(a))){
      const [x,y,right,bottom]=region.bbox;
      const button=document.createElement('button');button.className='hotspot';button.setAttribute('aria-label',region.speaker?`${region.speaker}의 대사 원문 확인`:'말풍선 원문 확인');
      Object.assign(button.style,{left:`${x/data.width*100}%`,top:`${y/data.height*100}%`,width:`${(right-x)/data.width*100}%`,height:`${(bottom-y)/data.height*100}%`});
      button.onclick=()=>choose(data,region,button);hotspots.append(button);
      if(region.is_effect&&region.effect_note){
        const note=document.createElement('button');note.className='effect-note';note.textContent=region.effect_note;
        const left=Math.max(0,Math.min(65,x/data.width*100));
        Object.assign(note.style,{left:`${left}%`,maxWidth:`${Math.min(70,100-left)}%`,top:`${Math.min(98,bottom/data.height*100)}%`});
        note.hidden=!$('showEffects').checked;note.onclick=()=>choose(data,region,button);hotspots.append(note);
      }
    }
    if(!data.output_current){const warning=document.createElement('span');warning.className='page-warning';warning.textContent='최신 번역본 없음 · 원본 표시';card.append(warning);}
    image.src=imageUrl(data);
    if(page.id===pages[index]?.id){activeData=data;updateSpeakers(data);}
  }catch(error){if(current()){
    const text=document.createElement('p');text.className='page-placeholder';text.textContent=error.message;
    const retry=document.createElement('button');retry.textContent='다시 불러오기';retry.onclick=()=>{delete card.dataset.loading;fillPage(card,page,token);};
    card.replaceChildren(text,retry);
  }}
}
function updatePosition(){
  $('pagePosition').textContent=pages.length?`${index+1} / ${pages.length}`:'페이지 없음';
  $('previousPage').disabled=index<=0;$('nextPage').disabled=index>=pages.length-1;
  if(pages[index])localStorage.setItem('manga.session',pages[index].id);
}
function widthFor(page){
  const scale=$('readerZoom').value;
  return scale==='fit'?`${page.width}px`:`${page.width*Number(scale)/100}px`;
}
function showPages(){
  stopSpeech();selected=null;activeData=null;generation++;const token=generation;
  $('readerSource').textContent='';$('readerTranslation').textContent='';
  if(observer)observer.disconnect();
  const host=$('readerPages');host.replaceChildren();
  const scrolling=$('readerMode').value==='scroll';host.classList.toggle('scroll',scrolling);document.body.classList.toggle('zoomed',$('readerZoom').value!=='fit');
  const visible=scrolling?pages:pages.slice(index,index+1);
  observer=new IntersectionObserver(entries=>{
    for(const entry of entries){
      const page=pages.find(p=>p.id===entry.target.dataset.id);if(!page)continue;
      entry.target.dataset.near=String(entry.isIntersecting);
      if(entry.isIntersecting)fillPage(entry.target,page,token);
      else if(entry.target.dataset.loading)placeholder(entry.target,page);
    }
  },{rootMargin:'800px'});
  for(const page of visible){
    const card=document.createElement('article');card.className='comic-page';card.dataset.id=page.id;card.style.width=widthFor(page);card.style.aspectRatio=`${page.width} / ${page.height}`;
    placeholder(card,page);host.append(card);observer.observe(card);
    if(!scrolling)fillPage(card,page,token);
  }
  if(scrolling)requestAnimationFrame(()=>document.querySelector(`.comic-page[data-id="${pages[index]?.id}"]`)?.scrollIntoView({block:'start'}));
  updatePosition();
}
function navigate(delta){
  const next=Math.max(0,Math.min(pages.length-1,index+delta));if(next===index)return;
  stopSpeech();index=next;
  if($('readerMode').value==='scroll'){
    selected=null;$('readerSource').textContent='';$('readerTranslation').textContent='';
    document.querySelector(`.comic-page[data-id="${pages[index].id}"]`)?.scrollIntoView({block:'start'});updatePosition();
    const token=generation;getPage(pages[index].id).then(data=>{if(token===generation&&pages[index]?.id===data.id){activeData=data;updateSpeakers(data);}}).catch(error=>status(error.message));
  }else showPages();
}
$('previousPage').onclick=()=>navigate(-1);$('nextPage').onclick=()=>navigate(1);
$('readerMode').onchange=()=>{localStorage.setItem('manga.readerMode',$('readerMode').value);showPages();};$('readerZoom').onchange=showPages;
$('originalView').onchange=showPages;
$('showEffects').onchange=()=>document.querySelectorAll('.effect-note').forEach(el=>el.hidden=!$('showEffects').checked);
$('speakSelected').onclick=()=>say(selected?[selected]:[]);
$('speakPage').onclick=async()=>{try{const id=pages[index]?.id,token=speechGeneration;if(!id)return;const data=await getPage(id);if(token===speechGeneration&&pages[index]?.id===id)say(data.regions);}catch(error){status(error.message);}};
$('stopSpeech').onclick=()=>{stopSpeech();status('음성을 정지했습니다.');};$('voiceSpeaker').onchange=loadVoice;
for(const id of ['voiceChoice','voiceRate','voicePitch'])$(id).onchange=saveVoice;
$('fullScreen').onclick=async()=>{try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen();}catch{status('전체화면을 사용할 수 없습니다.');}};
document.addEventListener('keydown',event=>{if(event.key==='Escape')stopSpeech();if(['INPUT','SELECT','TEXTAREA'].includes(event.target.tagName))return;if(event.key==='ArrowLeft'){event.preventDefault();navigate(-1);}if(event.key==='ArrowRight'){event.preventDefault();navigate(1);}});
window.addEventListener('pagehide',stopSpeech);
const readerHeader=document.querySelector('header');
new ResizeObserver(()=>document.documentElement.style.setProperty('--reader-header-height',readerHeader.offsetHeight+'px')).observe(readerHeader);
let scrollQueued=false;
window.addEventListener('scroll',()=>{
  if(scrollQueued||$('readerMode').value!=='scroll')return;
  scrollQueued=true;requestAnimationFrame(()=>{
    scrollQueued=false;
    const host=$('readerPages').getBoundingClientRect(),top=document.querySelector('header').getBoundingClientRect().bottom;
    const element=document.elementFromPoint(Math.max(1,Math.min(innerWidth-1,host.left+host.width/2)),Math.min(innerHeight-1,top+60));
    const card=element?.closest('.comic-page');if(!card)return;
    const next=pages.findIndex(p=>p.id===card.dataset.id);if(next<0||next===index)return;
    stopSpeech();index=next;selected=null;activeData=null;updatePosition();
    $('readerSource').textContent='';$('readerTranslation').textContent='';
    const token=generation;getPage(pages[index].id).then(data=>{if(token===generation&&pages[index]?.id===data.id){activeData=data;updateSpeakers(data);}}).catch(error=>status(error.message));
  });
},{passive:true});
if(synth){loadVoices();synth.addEventListener('voiceschanged',loadVoices);}else{for(const id of ['speakSelected','speakPage','stopSpeech','voiceChoice','voiceRate','voicePitch','speakOnClick'])$(id).disabled=true;}
async function initializeReader(){
  try{
    const all=await api('/api/sessions'),scope=parameters.get('scope')||'';
    const compare=new Intl.Collator('ja',{numeric:true,sensitivity:'base'});
    let selection=null;
    if(parameters.get('selection')==='1'){
      const ids=JSON.parse(sessionStorage.getItem('manga.readerSessions')||'[]');
      selection=new Set(Array.isArray(ids)?ids:[]);
    }
    pages=all.filter(p=>(!selection||selection.has(p.id))&&(!scope||p.folder_root===scope)).sort((a,b)=>compare.compare(a.source_relative_path||a.filename,b.source_relative_path||b.filename)||(a.archive_order||0)-(b.archive_order||0)||a.id.localeCompare(b.id));
    const requested=parameters.get('session')||localStorage.getItem('manga.session');index=Math.max(0,pages.findIndex(p=>p.id===requested));
    if(!pages.length){status('읽을 페이지가 없습니다. 편집기에서 이미지를 추가하세요.');updatePosition();return;}
    $('readerMode').value=localStorage.getItem('manga.readerMode')==='scroll'?'scroll':'page';showPages();
  }catch(error){status(error.message);}
}
initializeReader();
