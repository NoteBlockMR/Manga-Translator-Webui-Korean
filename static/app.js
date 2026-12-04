'use strict';
const APP_VERSION='0.6.13';
const $ = id => document.getElementById(id);
const canvas = $('canvas'), ctx = canvas.getContext('2d');
let state = null, selectedId = null, view = 'bubble', tool = 'select', busy = false;
let originalImage = null, outputImage = null, maskImage = null, zoom = null;
let gesture = null, dirty = false, activeJob = null, pageItems = [], renderingToken = 0;
let activeFolder = localStorage.getItem('manga.folderScope') || '';
let activeSessionIds = null;
try {const saved=JSON.parse(localStorage.getItem('manga.visibleSessions'));if(Array.isArray(saved))activeSessionIds=saved.filter(id=>typeof id==='string');}catch{}
function replacePages(ids, folder='') {
  activeSessionIds=[...new Set(ids)];activeFolder=folder;
  localStorage.setItem('manga.visibleSessions',JSON.stringify(activeSessionIds));
  if(folder)localStorage.setItem('manga.folderScope',folder);else localStorage.removeItem('manga.folderScope');
}
const pageCollator = new Intl.Collator('ja', {numeric:true,sensitivity:'base'});
let fontItems=[];
let voicePresets={personality:[],nsfw:[]};
const gradientDirections={down:['↓ 위 → 아래','to bottom'],up:['↑ 아래 → 위','to top'],right:['→ 왼쪽 → 오른쪽','to right'],left:['← 오른쪽 → 왼쪽','to left'],down_right:['↘ 왼쪽 위 → 오른쪽 아래','to bottom right'],up_left:['↖ 오른쪽 아래 → 왼쪽 위','to top left'],down_left:['↙ 오른쪽 위 → 왼쪽 아래','to bottom left'],up_right:['↗ 왼쪽 아래 → 오른쪽 위','to top right']};
const colorPairs={pink:['#ff4d8d','#7856ff'],ocean:['#00b8d9','#2448cc'],sunset:['#f15a24','#bb1261'],forest:['#168a52','#15536b'],gold:['#a85d00','#e0a900']};
let autoSaveTimer=null,autoSavePromise=null,editorVersion=0,textComposing=false;
let cancelRequested=false;
const layoutNames={auto:'원문 방향',horizontal:'가로쓰기',vertical:'세로쓰기',vertical_rl:'세로쓰기 · 오른쪽부터'};
let defaultWritingMode=localStorage.getItem('manga.writingMode')||'auto';
if(!Object.hasOwn(layoutNames,defaultWritingMode))defaultWritingMode='auto';

function escapeHtml(text) { return String(text ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
async function api(path, options = {}) {
  if (options.body && !(options.body instanceof FormData)) {
    options.headers = {'Content-Type':'application/json', ...options.headers};
    options.body = JSON.stringify(options.body);
  }
  const response = await fetch(path, options);
  if (!response.ok) {
    let error; try { error = await response.json(); } catch { error = {}; }
    if(response.status===404&&(/^\/api\/(folders|fonts|batch|review)(\/|$)/.test(path)||/\/(lock|review|ocr-choice)$/.test(path)))throw new Error('서버가 이전 버전으로 실행 중일 수 있습니다. 기존 서버 창에서 Ctrl+C로 종료하고 start.bat을 다시 실행한 뒤 Ctrl+F5로 새로고침하세요.');
    throw new Error(typeof error.detail === 'string' ? error.detail : `요청을 처리하지 못했습니다 (${response.status}).`);
  }
  return response.json();
}
function notify(message, success = false) {
  $('message').textContent = message; $('message').hidden = !message;
  $('message').classList.toggle('success', success);
}
function selected() { return state?.regions.find(r => r.id === selectedId); }
function setBusy(value) { busy = value; updateControls(); }
function updateControls() {
  renderVisionReport();
  for(const id of ['visionAssist','visionRecover','paddleMemory'])if($(id))$(id).disabled=busy;
  updateLayoutControls();
  const hasRegions = !!state?.regions.length;
  $('analyzeButton').disabled = !state || busy;
  $('translateButton').disabled = !hasRegions || busy || !$('modelSelect').value;
  $('renderButton').disabled = !hasRegions || busy;
  const fontPending=!!state&&$('fontSelect').value!==(state.font_id||'');
  const effectsPending=!!state&&$('excludeEffects').checked!==(state.exclude_effects??true);
  $('oneClickButton').disabled = !state || busy || !$('modelSelect').value;
  $('batchTranslateButton').disabled = !pageItems.length || busy || !$('modelSelect').value;
  $('downloadAllButton').disabled = busy || dirty || !pageItems.some(p=>p.output_current);
  $('saveToFolderButton').disabled = busy || dirty || !pageItems.some(p=>p.output_current);
  $('saveToZipButton').disabled = busy || dirty || !pageItems.some(p=>p.output_current);
  $('downloadCbzButton').disabled = busy || dirty || !pageItems.length || !pageItems.every(p=>p.output_current);
  $('readerButton').disabled = busy || !pageItems.length;
  $('archiveInput').disabled=busy;
  $('undoEditButton').disabled = busy || !state || (!dirty && !state.undo_count);
  $('deleteSelectedButton').disabled = busy || !selected() || !!selected()?.locked;
  $('reviewInboxButton').disabled=busy||!pageItems.length;
  for(const id of ['folderPath','folderRecursive','addFolderButton','showAllPages']) $(id).disabled=busy;
  $('downloadButton').disabled = !state?.output_url || busy || dirty || fontPending || effectsPending || state.translation_pending || state.output_revision !== state.revision;
  $('exportButton').disabled = !state || busy || dirty;
  $('manualFolderButton').disabled=busy;
  $('fileInput').disabled = busy; $('demoButton').disabled = busy;
  $('modelSelect').disabled = busy;
  for(const id of ['fontSelect','fontFile','folderButton']) $(id).disabled=busy;
  for(const id of ['analysisTileSize','analysisProfile','ocrEngine'])$(id).disabled=busy;
  for(const id of ['quickBlack','quickWhite','quickAuto','quickColorMode','quickColorStart','quickColorEnd','quickColorDirection'])$(id).disabled=busy;
  $('applySelectedColor').disabled=busy||!selected()||!!selected()?.locked;
  $('applyPageColor').disabled=busy||!hasRegions;
  for(const id of ['toneSelect','personalitySelect','nsfwSelect','contextNotes','retranslateExisting','excludeEffects','explainEffects','negativeText','separateVerticalLines','detectSize','confidence','detailed','glossary','styleInput']) $(id).disabled=busy;
  document.querySelectorAll('#regionEditor button,#regionEditor input,#regionEditor textarea,#regionEditor select').forEach(el => {el.disabled=busy || (!!selected()?.locked && !['toggleRegionLock','reviewRegion','compareOcr'].includes(el.id));if(el.dataset.ocrChoice)el.disabled=busy||!!selected()?.locked||!!selected()?.review?.comparison_stale||el.dataset.invalid==='true';});
  $('staleLabel').textContent = state?.output_url && (dirty || fontPending || effectsPending || state.output_revision !== state.revision) ? '수정한 내용을 미리보기에 반영해 주세요' : '';
  $('canvas').style.cursor = tool === 'select' ? 'default' : tool === 'rectangle' ? 'crosshair' : 'cell';
  $('cancelJobButton').hidden=!activeJob;
  $('cancelJobButton').disabled=cancelRequested;
  $('cancelJobButton').textContent=cancelRequested?'취소 요청 중…':'번역 취소';
}
function loadImage(url) { return new Promise((resolve, reject) => {const image = new Image(); image.onload=()=>resolve(image);image.onerror=()=>reject(new Error('이미지를 불러오지 못했습니다.'));image.src=url;}); }
async function refreshPages() {
  const all = await api('/api/sessions');
  const visible=activeSessionIds===null?null:new Set(activeSessionIds);
  pageItems = all.filter(p=>(!visible||visible.has(p.id))&&(!activeFolder||p.folder_root===activeFolder))
    .sort((a,b)=>pageCollator.compare(a.source_relative_path||a.filename,b.source_relative_path||b.filename)||(a.archive_order||0)-(b.archive_order||0)||a.id.localeCompare(b.id));
  $('pageCount').textContent = pageItems.length;
  $('folderScope').textContent=activeFolder?(activeFolder.startsWith('archive:')?`현재 만화책: ${pageItems[0]?.collection_name||''} · ${pageItems.length}페이지`:`현재 폴더: ${activeFolder} · ${pageItems.length}페이지`):visible?`이번에 불러온 작업 · ${pageItems.length}페이지`:'전체 작업 · 파일명 숫자 순서';
  $('pageList').innerHTML = pageItems.map(p => `<button class="page-item ${p.id===state?.id?'active':''}" data-session="${p.id}" title="${escapeHtml(p.source_relative_path||p.filename)}"><img loading="lazy" src="/files/${p.id}/original.png" alt=""><div><strong>${escapeHtml(p.filename)}</strong><small>${p.width} × ${p.height}${p.output_current?' · 완료':''}</small></div></button>`).join('');
  $('pageList').querySelectorAll('button').forEach(button => button.onclick = () => guard(()=>navigateSession(button.dataset.session)));
  updateControls();
}
async function openSession(id) {
  await acceptState(await api(`/api/sessions/${id}`), true);
  await refreshPages(); localStorage.setItem('manga.session', id);
}
async function navigateSession(id){
  if(busy)return;
  await saveSelected();
  if(busy)return;
  setBusy(true);
  try{await openSession(id);}finally{setBusy(false);}
}
async function acceptState(next, reset = false, options = {}) {
  const previous = state;
  state = next;
  if (reset || !state.regions.some(r => r.id===selectedId)) selectedId = next.selected_id || next.regions[0]?.id || null;
  if (next.selected_id) selectedId = next.selected_id;
  const duplicate=state.regions.find(r=>r.id===selectedId)?.duplicate_of;
  if(duplicate)selectedId=duplicate;
  if(!options.keepEditor)dirty = false;
  $('pageTitle').textContent = state.filename;
  $('dimensions').textContent = `${state.width} × ${state.height} px`;
  $('empty').hidden = true; canvas.hidden = false;
  if (previous?.id !== next.id || !originalImage) { originalImage = await loadImage(next.original_url); outputImage = null; zoom = null; }
  if (next.output_url && (previous?.output_url !== next.output_url || !outputImage)) outputImage = await loadImage(next.output_url);
  if(!next.output_url){outputImage=null;if(view==='output'){view='bubble';setActiveView();}}
  $('folderStorageInfo').hidden=!state.folder_workspace;
  $('folderStoragePath').textContent=state.folder_workspace||'';
  renderRegionList(); if(!options.keepEditor)renderEditor(); await refreshMask(); updateControls(); draw();
}
function renderRegionList() {
  const active=(state?.regions||[]).filter(r=>!r.duplicate_of),archived=(state?.regions||[]).filter(r=>r.duplicate_of);
  $('regionCount').textContent = active.length;
  $('regionList').innerHTML = active.length ? active.map(r => `<button class="region-chip ${r.id===selectedId?'active':''} ${r.enabled?'':'off'}" data-id="${r.id}" title="${escapeHtml(r.source||'원문 없음')}">${r.number}${r.locked?' 🔒':''}${r.review?.pending?' !':r.translation?' ✓':''}</button>`).join('') : '<p class="placeholder">자동 분석하거나 영역을 직접 추가하세요.</p>';
  if(archived.length)$('regionList').innerHTML+=`<details><summary>보관된 중복 영역 ${archived.length}개</summary>${archived.map(r=>`<button class="region-chip off" data-id="${r.id}" title="${escapeHtml(r.source||'원문 없음')}">보관 ${r.number}</button>`).join('')}</details>`;
  $('regionList').querySelectorAll('button').forEach(b => b.onclick=()=>guard(()=>choose(b.dataset.id)));
}
async function choose(id) { if(busy) return; await saveSelected();if(busy||!state?.regions.some(r=>r.id===id))return;selectedId=id;renderRegionList();renderEditor();await refreshMask();draw(); }
function voiceOptions(kind,value='',inherit=false){
  return `<option value="">${inherit?'기본 성향 사용':'원문 유지 · 지정 안 함'}</option>`+
    (inherit?`<option value="none" ${value==='none'?'selected':''}>이 말풍선은 성향 적용 안 함</option>`:'')+
    voicePresets[kind].map(row=>`<option value="${row.id}" ${value===row.id?'selected':''}>${escapeHtml(row.label)}</option>`).join('');
}
function ocrComparisonHtml(region){
  const comparison=region.ocr_comparison;if(!comparison)return '';
  return `<section class="ocr-comparison"><h4>OCR 비교 결과</h4>${region.review?.comparison_stale?'<p class="warning">마스크나 설정이 바뀌었습니다. 다시 비교하세요.</p>':''}${(comparison.results||[]).map(row=>`<div class="ocr-result"><strong>${row.engine==='manga_ocr'?'MangaOCR':row.engine==='ppocr_v6_gpu'?'PP-OCRv6 GPU':'PP-OCRv6 CPU'}</strong><pre>${escapeHtml(row.error||row.text)}</pre><button data-ocr-choice="${escapeHtml(row.engine)}" data-invalid="${!!row.error||!row.text?.trim()}">이 원문 적용</button></div>`).join('')}</section>`;
}
async function toggleRegionLock(){
  if(busy||!selected())return;await saveSelected();if(busy||!selected())return;
  setBusy(true);try{await acceptState(await api(`/api/sessions/${state.id}/regions/${selectedId}/lock`,{method:'POST',body:{locked:!selected().locked}}));await refreshPages();}finally{setBusy(false);}
}
async function toggleReviewAcknowledgement(){
  if(busy||!selected())return;await saveSelected();if(busy||!selected())return;
  setBusy(true);try{await acceptState(await api(`/api/sessions/${state.id}/regions/${selectedId}/review`,{method:'POST',body:{acknowledged:!selected().review?.acknowledged}}));}finally{setBusy(false);}
}
async function applyOcrChoice(engine){
  if(busy||!selected())return;await saveSelected();if(busy||!selected())return;
  setBusy(true);try{await acceptState(await api(`/api/sessions/${state.id}/regions/${selectedId}/ocr-choice`,{method:'POST',body:{engine}}));await refreshPages();notify('원문을 적용했습니다. 번역이 오래된 경우 이 대사 재번역을 실행하세요.',true);}finally{setBusy(false);}
}
let reviewRows=[];
function renderReviewInbox(){
  const rows=reviewRows.filter(row=>!row.acknowledged||$('showAcknowledgedReview').checked);
  $('reviewSummary').textContent=`확인 필요 ${reviewRows.filter(r=>r.pending).length}개 · 확인함 ${reviewRows.filter(r=>r.acknowledged).length}개`;
  $('reviewItems').innerHTML=rows.length?rows.map(row=>`<button class="review-item" data-review-index="${reviewRows.indexOf(row)}"><strong>${escapeHtml(row.filename)} · 말풍선 ${row.number}${row.locked?' · 잠금':''}</strong><span>${escapeHtml(row.issues.map(i=>i.message).join(' / '))}</span><small>${escapeHtml(row.translation||row.source||'원문 없음')}</small></button>`).join(''):'<p>현재 조건에서 확인할 후보가 없습니다.</p>';
  $('reviewItems').querySelectorAll('[data-review-index]').forEach(button=>button.onclick=()=>guard(()=>openReviewItem(Number(button.dataset.reviewIndex))));
}
async function openReviewInbox(){
  if(busy||!pageItems.length)return;await saveSelected();if(busy)return;setBusy(true);
  try{const report=await api('/api/review',{method:'POST',body:{session_ids:pageItems.map(p=>p.id)}});reviewRows=report.items;renderReviewInbox();$('reviewDialog').showModal();}finally{setBusy(false);}
}
async function openReviewItem(index){
  const row=reviewRows[index];if(!row||busy)return;await saveSelected();if(busy)return;
  $('reviewDialog').close();await navigateSession(row.session_id);await choose(row.region_id);
}
function updateVoicePreview(){
  for(const kind of ['personality','nsfw']){
    const row=voicePresets[kind].find(row=>row.id===$(kind+'Select').value);
    $(kind+'Preview').textContent=row?.prompt||'';
  }
}
function updateColorPreview(){
  if(!$('textColorPreview'))return;
  const mode=$('textFill').value,start=$('colorStart').value,end=$('colorEnd').value;
  const preview=$('textColorPreview');
  preview.style.backgroundImage=mode==='gradient'?`linear-gradient(${gradientDirections[$('gradientDirection').value][1]},${start},${end})`:'none';
  preview.style.color=mode==='gradient'?'transparent':mode==='solid'?start:'var(--text, #202638)';
  preview.textContent=mode==='auto'?'원본 글자색 자동 유지':mode==='solid'?'단색 글자 미리보기':'그라디언트 글자 미리보기';
}
function renderEditor() {
  const r=selected();
  if(!r) { $('regionEditor').innerHTML='<p class="placeholder">말풍선을 선택하면 원문과 번역문을<br>확인하고 다듬을 수 있습니다.</p>';return; }
  $('regionEditor').innerHTML=`<div class="editor-title"><span>말풍선 ${r.number}${r.locked?' · 잠금':''}</span><button id="deleteRegion">영역 삭제</button></div>
    <p class="region-meta">${r.manual?'직접 추가':r.detection_source==='negative_text'?'흰 글자 보완 감지':r.detection_source==='color_text'?'색상 글자 보완 감지':['dark_text','light_text'].includes(r.detection_source)?'본문 글자 보완 감지':r.detection_source==='outlined_text'?'테두리 글자 보완 감지':r.detection_source==='sparse_text'?'독립 세로 글자 보완 감지':r.detection_source==='enclosed_text'?'닫힌 영역 · 글자 구조 확인':r.detection_source==='combined_text'?'부분 겹침 통합':`감지 신뢰도 ${Math.round(r.confidence*100)}%`} · ${r.refined?'경계 보정됨':'마스크 확인 권장'} · 글자 ${r.ink_pixels.toLocaleString()}px</p>
    <div class="editor-actions"><button id="toggleRegionLock">${r.locked?'잠금 해제':'수정 완료 · 잠금'}</button><button id="reviewRegion">${r.review?.acknowledged?'검수 확인 취소':'검수 확인'}</button></div>
    <div id="regionReviewArea" class="region-review">${(r.review?.issues||[]).map(issue=>`<p>${r.review.acknowledged?'확인함 · ':''}${escapeHtml(issue.message)}</p>`).join('')}</div>
    <img class="crop-preview" src="${r.crop_url}" alt="선택한 말풍선 원본">
    <label class="check"><input id="regionEnabled" type="checkbox" ${r.enabled?'checked':''}> 이 말풍선 번역에 포함</label>
    <label for="textKind">글자 종류</label><select id="textKind"><option value="auto" ${!r.text_kind||r.text_kind==='auto'?'selected':''}>자동 판별</option><option value="dialogue" ${r.text_kind==='dialogue'?'selected':''}>대사 · 효과음 후보여도 번역</option><option value="effect" ${r.text_kind==='effect'?'selected':''}>효과음 · 제외 설정 적용</option></select>
    <p id="exclusionNotice" class="warning" ${r.translation_excluded?'':'hidden'}>${escapeHtml(r.exclusion_reason||'')}</p>
    <label for="sourceText">일본어 원문</label><textarea id="sourceText" lang="ja" rows="3" spellcheck="false">${escapeHtml(r.source)}</textarea>
    <label for="translationText">한국어 번역</label><textarea id="translationText" lang="ko" rows="3" placeholder="번역을 실행하거나 직접 입력하세요.">${escapeHtml(r.translation)}</textarea>
    <p id="translationStaleNotice" class="warning" ${r.translation_stale?'':'hidden'}>원문이 바뀌어 이전 번역을 출력에서 제외했습니다. 재번역하거나 한국어를 수정하세요.</p>
    <button id="confirmTranslation" ${r.translation_stale?'':'hidden'}>현재 번역이 맞음 · 그대로 사용</button>
    <label for="speakerName">인물 이름 · 읽기 모드 음성 구분</label><input id="speakerName" maxlength="80" value="${escapeHtml(r.speaker||'')}" placeholder="예: 주인공">
    <label for="effectNote">효과음 해설 · 원본 유지</label><textarea id="effectNote" rows="2" maxlength="1000" placeholder="읽기 화면에 표시할 짧은 뜻">${escapeHtml(r.effect_note||'')}</textarea>
    <button id="explainEffect">이 영역 효과음 해설</button>
    <details class="settings"><summary>이 말풍선의 성격 · NSFW 성향</summary>
      <label for="regionPersonality">성격</label><select id="regionPersonality">${voiceOptions('personality',r.personality_id||'',true)}</select>
      <label for="regionNsfw">NSFW 성향</label><select id="regionNsfw">${voiceOptions('nsfw',r.nsfw_id||'',true)}</select>
      <p class="help">성향 변경을 저장한 뒤 이 대사 재번역으로 적용하세요.</p></details>
    <button id="compareOcr">PP-OCRv6 · MangaOCR 비교</button><p class="help">두 결과를 비교한 후 원문을 선택합니다. 비교만으로 기존 원문이나 번역을 교체하지 않습니다. v6는 상단 OCR 설정을 따르며 MangaOCR 선택 중에는 v6 CPU와 비교합니다.</p>${ocrComparisonHtml(r)}<div class="editor-actions"><button id="ocrRegion">OCR 다시 읽기</button><button id="translateRegion">이 대사 재번역</button></div>
    <div class="editor-actions"><button id="undoMask">되돌리기 (Ctrl+Z)</button></div>
    <div class="editor-actions"><button id="rebuildInk" title="원본의 배경·글자 명암에 맞춰 마스크를 다시 계산합니다. 직접 칠한 마스크도 교체되며 Ctrl+Z로 복구할 수 있습니다.">글자 마스크 다시 계산</button></div>
    <label for="inpaintMethod">글자 지우기 방식</label><select id="inpaintMethod"><option value="auto" ${!r.inpaint_method||r.inpaint_method==='auto'?'selected':''}>자동 · 단색 배경 우선</option><option value="background" ${r.inpaint_method==='background'?'selected':''}>배경색으로 깔끔하게 지우기 · 단색용</option><option value="telea" ${r.inpaint_method==='telea'?'selected':''}>주변 픽셀 보간 · 빠름</option><option value="lama" ${r.inpaint_method==='lama'?'selected':''}>Generative Fill · LaMa AI 채우기</option></select>
    <label class="check"><input id="eraseOnly" type="checkbox" ${r.erase_only?'checked':''}> 번역 없이 글자만 지우기</label>
    <button id="aiFillPreview">선택 영역 AI 지우기 미리보기</button>
    <button id="cleanErasePreview">배경색으로 글자만 깔끔하게 지우기</button>
    <p class="help">최초 사용 시 모델을 다운로드합니다. AI 방식은 수정 저장 후 미리보기 갱신으로 실행하세요. 번역을 표시하려면 글자만 지우기를 해제하세요. 번역 포함·효과음 제외 설정을 따릅니다.</p>
    <div class="mask-options"><label>테두리 보호 (px)<input id="marginInput" type="number" min="1" max="16" value="${r.margin}"></label><label>글자 확장 (px)<input id="expansionInput" type="number" min="0" max="4" value="${r.expansion}"></label></div>
    <label for="inkMode">글자 · 배경 명암</label><select id="inkMode"><option value="auto" ${!r.ink_mode||r.ink_mode==='auto'?'selected':''}>자동 · 중앙부 기준</option><option value="dark_on_light" ${r.ink_mode==='dark_on_light'?'selected':''}>밝은 배경 · 검은 글자</option><option value="light_on_dark" ${r.ink_mode==='light_on_dark'?'selected':''}>검은 배경 · 흰 글자</option></select>
    <p class="help">현재 마스크 판별: <span id="inkPolarityLabel">${r.ink_polarity==='light_on_dark'?'검은 배경 · 밝은 글자':'밝은 배경 · 어두운 글자'}</span>. 명암을 바꾸고 저장하면 글자 마스크를 다시 계산합니다. 직접 칠한 마스크도 교체되며 Ctrl+Z로 복구할 수 있습니다. OCR도 다시 실행하세요.</p>
    <label>최대 글자 크기 (자동 맞춤)<input id="fontInput" type="number" min="10" max="80" value="${r.max_font}"></label>
    <label for="writingMode">글자 배치</label><select id="writingMode"><option value="auto" ${!r.writing_mode||r.writing_mode==='auto'?'selected':''}>자동 · 세로 원문은 왼쪽 열부터</option><option value="horizontal" ${r.writing_mode==='horizontal'?'selected':''}>가로쓰기</option><option value="vertical" ${r.writing_mode==='vertical'?'selected':''}>세로쓰기 · 왼쪽 → 오른쪽</option><option value="vertical_rl" ${r.writing_mode==='vertical_rl'?'selected':''}>세로쓰기 · 오른쪽 → 왼쪽</option></select>
    <label for="regionFont">이 말풍선 폰트</label><select id="regionFont"><option value="">페이지 폰트 사용</option>${fontItems.map(f=>`<option value="${escapeHtml(f.id)}" ${r.font_id===f.id?'selected':''}>${escapeHtml(f.name)}</option>`).join('')}</select>
    <details class="settings"><summary>글자 색상 · 그라디언트 방향</summary>
      <label for="textFill">색상 모드</label><select id="textFill"><option value="auto" ${!r.text_fill||r.text_fill==='auto'?'selected':''}>원본 글자색 자동 유지</option><option value="solid" ${r.text_fill==='solid'?'selected':''}>단색 · 시작색</option><option value="gradient" ${r.text_fill==='gradient'?'selected':''}>두 색 그라디언트</option></select>
      <label for="colorPair">색깔 조합</label><select id="colorPair"><option value="">직접 선택</option><option value="pink">핑크 · 보라</option><option value="ocean">청록 · 파랑</option><option value="sunset">주황 · 자주</option><option value="forest">초록 · 청록</option><option value="gold">브라운 · 골드</option></select>
      <div class="mask-options"><label>시작색<input id="colorStart" type="color" value="${escapeHtml(r.color_start||'#ff4d8d')}"></label><label>끝색<input id="colorEnd" type="color" value="${escapeHtml(r.color_end||'#7856ff')}"></label></div>
      <label for="gradientDirection">시작색 → 끝색 방향</label><select id="gradientDirection">${Object.entries(gradientDirections).map(([id,item])=>`<option value="${id}" ${(r.gradient_direction||'down')===id?'selected':''}>${item[0]}</option>`).join('')}</select>
      <p id="textColorPreview" class="text-color-preview"></p><p class="help">자동 모드는 원본의 단색·그라디언트·여러 색을 추정합니다. 표본이 부족하면 단색을 유지합니다. 수동 색상으로 바꿀 수도 있습니다.</p></details>
    <p id="regionWarning" class="warning" ${r.warning?'':'hidden'}>${escapeHtml(r.warning||'')}</p>
    <button id="saveRegion" class="editor-save">수정 저장</button>`;
  $('colorPair').addEventListener('input',()=>{const pair=colorPairs[$('colorPair').value];if(pair){$('colorStart').value=pair[0];$('colorEnd').value=pair[1];$('textFill').value='gradient';}});
  for(const id of ['colorStart','colorEnd'])$(id).addEventListener('input',()=>{$('colorPair').value='';});
  $('regionEditor').querySelectorAll('input,textarea,select').forEach(el=>el.addEventListener('input',()=>{editorVersion++;dirty=true;$('saveRegion').textContent='수정 저장 · 저장하지 않은 변경';updateControls();updateColorPreview();if(['translationText','speakerName','effectNote','writingMode','regionFont','textKind','regionPersonality','regionNsfw','textFill','colorPair','colorStart','colorEnd','gradientDirection'].includes(el.id))scheduleAutoSave();}));
  updateColorPreview();
  for(const id of ['translationText','effectNote','speakerName']){
    $(id).addEventListener('compositionstart',()=>{textComposing=true;clearTimeout(autoSaveTimer);});
    $(id).addEventListener('compositionend',()=>{textComposing=false;scheduleAutoSave();});
  }
  $('saveRegion').onclick=()=>guard(async()=>{await saveSelected();notify(state.output_revision===state.revision?'대사와 설정을 저장했습니다.':'설정을 저장했습니다. 미리보기 갱신으로 이미지에 반영하세요.',true);});
  $('confirmTranslation').onclick=()=>guard(async()=>{
    if(busy||!selected())return;await saveSelected();if(busy||!selected())return;setBusy(true);
    try{await acceptState(await api(`/api/sessions/${state.id}/regions/${selectedId}?render=true`,{method:'PATCH',body:{confirm_translation:true}}));await refreshPages();notify('현재 번역을 변경된 원문에 연결했습니다.',true);}
    finally{setBusy(false);}
  });
  $('aiFillPreview').onclick=()=>guard(async()=>{
    if(busy||!selected())return;
    await saveSelected();if(busy||!selected())return;
    if(!selected().enabled||($('excludeEffects').checked&&selected().is_effect))throw Error('번역 포함과 효과음 제외 설정을 확인하세요. 제외된 영역은 AI로 지우지 않습니다.');
    $('inpaintMethod').value='lama';$('eraseOnly').checked=true;editorVersion++;dirty=true;
    await startJob('render');
  });
  $('cleanErasePreview').onclick=()=>guard(async()=>{
    if(busy||!selected())return;
    await saveSelected();if(busy||!selected())return;
    if(!selected().enabled||($('excludeEffects').checked&&selected().is_effect))throw Error('제외된 영역은 지우지 않습니다. 번역 포함·효과음 제외 설정을 확인하세요.');
    $('inpaintMethod').value='background';$('eraseOnly').checked=true;editorVersion++;dirty=true;
    await startJob('render');
  });
  $('ocrRegion').onclick=()=>guard(()=>startJob('ocr',{region_ids:[r.id]}));
  $('translateRegion').onclick=()=>guard(()=>startJob('translate',{region_ids:[r.id],only_missing:false}));
  $('explainEffect').onclick=()=>guard(async()=>{
    if(busy)return;
    if($('textKind').value==='dialogue')throw Error('글자 종류를 효과음으로 바꾼 뒤 실행하세요.');
    $('textKind').value='effect';editorVersion++;dirty=true;
    $('excludeEffects').checked=true;localStorage.setItem('manga.excludeEffects','true');
    await startJob('effects',{region_ids:[r.id]});
  });
  $('undoMask').onclick=()=>guard(undoEdit);
  $('rebuildInk').onclick=()=>guard(async()=>{
    if(busy)return;await saveSelected();if(busy)return;setBusy(true);
    try{await acceptState(await api(`/api/sessions/${state.id}/regions/${r.id}/rebuild-ink`,{method:'POST'}));await refreshPages();notify(state.output_revision===state.revision?'글자 마스크와 번역 이미지를 갱신했습니다.':'글자 마스크를 갱신했습니다. 미리보기 갱신으로 AI 채우기를 실행하세요.',true);}
    finally{setBusy(false);}
  });
  $('deleteRegion').onclick=()=>guard(deleteSelected);
  $('toggleRegionLock').onclick=()=>guard(toggleRegionLock);
  $('reviewRegion').onclick=()=>guard(toggleReviewAcknowledgement);
  $('compareOcr').onclick=()=>guard(()=>startJob('compare_ocr',{region_ids:[r.id]}));
  $('regionEditor').querySelectorAll('[data-ocr-choice]').forEach(button=>button.onclick=()=>guard(()=>applyOcrChoice(button.dataset.ocrChoice)));
  updateControls();
}
async function saveSelected() {
  clearTimeout(autoSaveTimer);
  if(autoSavePromise)await autoSavePromise;
  while(dirty&&selected()&&$('sourceText')){
    if(busy)throw new Error('다른 작업이 진행 중입니다. 입력한 내용은 유지됩니다. 완료 후 다시 저장하세요.');
    clearTimeout(autoSaveTimer);await runAutoSave();
  }
}
function editorValues(){
  return {source:$('sourceText').value,translation:$('translationText').value,enabled:$('regionEnabled').checked,
    margin:Number($('marginInput').value),expansion:Number($('expansionInput').value),max_font:Number($('fontInput').value),font_id:$('regionFont').value,text_kind:$('textKind').value,
    personality_id:$('regionPersonality').value,nsfw_id:$('regionNsfw').value,
    text_fill:$('textFill').value,color_start:$('colorStart').value,color_end:$('colorEnd').value,gradient_direction:$('gradientDirection').value,
    writing_mode:$('writingMode').value,speaker:$('speakerName').value,effect_note:$('effectNote').value,
    inpaint_method:$('inpaintMethod').value,erase_only:$('eraseOnly').checked,ink_mode:$('inkMode').value};
}
function scheduleAutoSave(){
  clearTimeout(autoSaveTimer);if(textComposing)return;autoSaveTimer=setTimeout(()=>guard(runAutoSave),1000);
}
async function runAutoSave(){
  if(autoSavePromise)return autoSavePromise;
  if(busy||!dirty||!selected()||!$('sourceText'))return;
  const sid=state.id,rid=selectedId,version=editorVersion,values=editorValues();
  $('saveRegion').textContent='이미지에 반영 중…';
  const operation=(async()=>{
    const render=values.inpaint_method!=='lama';
    const next=await api(`/api/sessions/${sid}/regions/${rid}?render=${render}&page_font=${encodeURIComponent($('fontSelect').value)}`,{method:'PATCH',body:values});
    if(state?.id!==sid||selectedId!==rid)return;
    dirty=editorVersion!==version;
    if(next.output_url){view='output';setActiveView();}
    await acceptState(next,false,{keepEditor:true});
    if($('effectNote').value===values.effect_note&&$('sourceText').value===values.source)$('effectNote').value=selected()?.effect_note||'';
    $('inkPolarityLabel').textContent=selected()?.ink_polarity==='light_on_dark'?'검은 배경 · 밝은 글자':'밝은 배경 · 어두운 글자';
    const warning=selected()?.warning||'';
    if($('regionWarning')){$('regionWarning').textContent=warning;$('regionWarning').hidden=!warning;}
    if($('exclusionNotice')){$('exclusionNotice').textContent=selected()?.exclusion_reason||'';$('exclusionNotice').hidden=!selected()?.translation_excluded;}
    if($('regionReviewArea'))$('regionReviewArea').innerHTML=(selected()?.review?.issues||[]).map(issue=>`<p>${selected()?.review?.acknowledged?'확인함 · ':''}${escapeHtml(issue.message)}</p>`).join('');
    if($('reviewRegion'))$('reviewRegion').textContent=selected()?.review?.acknowledged?'검수 확인 취소':'검수 확인';
    if($('translationStaleNotice'))$('translationStaleNotice').hidden=!selected()?.translation_stale;
    if($('confirmTranslation'))$('confirmTranslation').hidden=!selected()?.translation_stale;
    $('saveRegion').textContent=dirty?'수정 저장 · 저장하지 않은 변경':next.output_revision===next.revision?'저장됨 · 이미지 최신 상태':'저장됨 · 미리보기 갱신 필요';
    await refreshPages();
    if(dirty)scheduleAutoSave();
  })();
  autoSavePromise=operation.finally(()=>{autoSavePromise=null;});
  try{await autoSavePromise;}catch(error){if($('saveRegion'))$('saveRegion').textContent='저장 실패 · 다시 저장';throw error;}
}
async function refreshMask() {
  const r=selected(),token=++renderingToken;
  maskImage=null;
  if(r && view==='ink') {
    const img=await loadImage(r.ink_url);if(token!==renderingToken)return;
    const off=document.createElement('canvas');off.width=img.width;off.height=img.height;
    const c=off.getContext('2d');c.drawImage(img,0,0);const pixels=c.getImageData(0,0,off.width,off.height);
    for(let i=0;i<pixels.data.length;i+=4){const alpha=pixels.data[i];pixels.data[i]=235;pixels.data[i+1]=67;pixels.data[i+2]=145;pixels.data[i+3]=alpha?190:0;}
    c.putImageData(pixels,0,0);maskImage=off;
  }
}
function scale() { if(!state)return 1;return zoom||Math.min(1,Math.max(150,$('canvasScroll').clientWidth-48)/state.width); }
function draw() {
  if(!state || !originalImage)return;
  const s=scale();canvas.width=state.width;canvas.height=state.height;
  canvas.style.width=`${Math.round(state.width*s)}px`;canvas.style.height=`${Math.round(state.height*s)}px`;
  $('zoomLabel').textContent=`${Math.round(s*100)}%`;
  ctx.drawImage(view==='output'&&outputImage?outputImage:originalImage,0,0);
  if(view==='bubble'||view==='ink') {
    for(const r of state.regions) {
      if(r.duplicate_of)continue;
      const active=r.id===selectedId;ctx.beginPath();
      for(const polygon of r.polygons){polygon.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();}
      ctx.fillStyle=r.enabled?(active?'rgba(91,114,233,.23)':'rgba(91,114,233,.11)'):'rgba(130,137,150,.10)';
      if(view==='bubble')ctx.fill();
      ctx.strokeStyle=active?'#425ce1':'#8898db';ctx.lineWidth=(active?2:1)/s;ctx.stroke();
      const [x1,y1]=r.bbox;const fs=Math.max(13,13/s);ctx.font=`bold ${fs}px sans-serif`;ctx.fillStyle=active?'#4f61d6':'#8994be';
      ctx.fillRect(x1,y1,fs*1.65,fs*1.65);ctx.fillStyle='white';ctx.fillText(r.number,x1+fs*.35,y1+fs*1.18);
    }
    const r=selected();if(r&&maskImage&&view==='ink')ctx.drawImage(maskImage,r.bbox[0],r.bbox[1]);
  }
  if(gesture) {
    if(tool==='rectangle'){ctx.strokeStyle='#d25b9a';ctx.lineWidth=2/s;ctx.setLineDash([5/s,4/s]);ctx.strokeRect(gesture.start[0],gesture.start[1],gesture.last[0]-gesture.start[0],gesture.last[1]-gesture.start[1]);ctx.setLineDash([]);}
    else if(tool==='paint'||tool==='erase'){ctx.strokeStyle=tool==='erase'?'rgba(250,80,80,.65)':'rgba(91,114,233,.65)';ctx.lineWidth=Number($('brushSize').value)*2;ctx.lineCap='round';ctx.beginPath();gesture.points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();}
  }
  $('viewerHint').textContent= tool==='rectangle'?'말풍선 전체가 들어오도록 드래그하세요. 흰 내부 경계를 자동 보정합니다.':tool==='paint'||tool==='erase'?`${view==='ink'?'지울 글자':'말풍선'} 마스크 수정 · 선택 영역 범위 안에서 적용됩니다.`:view==='output'?'번역 결과 · 대사를 다듬은 뒤 미리보기를 갱신하세요.':'말풍선을 클릭해 선택하세요. 브러시로 미세하게 수정할 수 있습니다.';
}
function point(event) {const rect=canvas.getBoundingClientRect();return [Math.round((event.clientX-rect.left)*state.width/rect.width),Math.round((event.clientY-rect.top)*state.height/rect.height)];}
function pointInPolygon([x,y],polygon) {
  let inside=false;
  for(let i=0,j=polygon.length-1;i<polygon.length;j=i++){
    const [xi,yi]=polygon[i],[xj,yj]=polygon[j];
    if((yi>y)!==(yj>y)&&x<(xj-xi)*(y-yi)/(yj-yi)+xi)inside=!inside;
  }
  return inside;
}
function hitRegion(p) {
  if(!state)return null;
  const padding=5/scale(),labelSize=Math.max(13,13/scale())*1.65;
  const candidates=state.regions.filter(r=>!r.duplicate_of).map(r=>{
    const [x1,y1,x2,y2]=r.bbox;
    const label=p[0]>=x1&&p[0]<=x1+labelSize&&p[1]>=y1&&p[1]<=y1+labelSize;
    const inside=r.polygons.some(poly=>pointInPolygon(p,poly));
    const box=p[0]>=x1-padding&&p[0]<=x2+padding&&p[1]>=y1-padding&&p[1]<=y2+padding;
    return {region:r,rank:label?0:inside?1:box?2:3,area:(x2-x1)*(y2-y1)};
  }).filter(hit=>hit.rank<3).sort((a,b)=>a.rank-b.rank||a.area-b.area);
  return candidates[0]?.region||null;
}
function selectTool(next) {
  tool=next;document.querySelectorAll('[data-tool]').forEach(b=>b.classList.toggle('active',b.dataset.tool===next));
  updateControls();draw();
}
canvas.addEventListener('pointerdown',async event=>{
  if(busy||!state)return;
  if(event.button!==0)return;
  canvas.focus({preventScroll:true});
  const hit=hitRegion(point(event));
  if(tool==='select') {if(hit)guard(()=>choose(hit.id));else notify('감지된 영역이 없습니다. 영역 추가로 직접 지정할 수 있습니다.');return;}
  if((tool==='paint'||tool==='erase')&&hit&&hit.id!==selectedId){guard(()=>choose(hit.id));return;}
  if((tool==='paint'||tool==='erase')&&selected()?.locked){notify('잠금을 해제한 뒤 마스크를 수정하세요.');return;}
  if((tool==='paint'||tool==='erase')&&!selected()){notify('수정할 말풍선을 먼저 선택하세요.');return;}
  if(view==='output'||view==='original'){view='bubble';setActiveView();await refreshMask();}
  canvas.setPointerCapture(event.pointerId);const p=point(event);gesture={start:p,last:p,points:[p]};draw();
});
canvas.addEventListener('pointermove',event=>{if(!gesture)return;const p=point(event);gesture.last=p;if(gesture.points.length<2000)gesture.points.push(p);draw();});
canvas.addEventListener('pointercancel',()=>{gesture=null;draw();});
canvas.addEventListener('pointerup',event=>{
  if(!gesture)return;const g=gesture;gesture=null;g.last=point(event);
  guard(async()=>{await saveSelected();setBusy(true);try{
    if(tool==='rectangle')await acceptState(await api(`/api/sessions/${state.id}/regions`,{method:'POST',body:{bbox:[...g.start,...g.last],writing_mode:defaultWritingMode}}));
    else await acceptState(await api(`/api/sessions/${state.id}/regions/${selectedId}/mask`,{method:'POST',body:{kind:view==='ink'?'ink':'bubble',erase:tool==='erase',radius:Number($('brushSize').value),points:g.points}}));
  }finally{setBusy(false);draw();}});
});
function setActiveView(){document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('active',b.dataset.view===view));}
document.querySelectorAll('[data-view]').forEach(b=>b.onclick=()=>guard(async()=>{if(b.dataset.view==='output'&&!outputImage){notify('번역을 실행하거나 번역문을 입력한 뒤 미리보기를 갱신하세요.');return;}view=b.dataset.view;setActiveView();await refreshMask();draw();}));
document.querySelectorAll('[data-tool]').forEach(b=>b.onclick=()=>{if(busy)return;selectTool(b.dataset.tool);canvas.focus({preventScroll:true});});
$('brushSize').oninput=()=>{$('brushLabel').textContent=`${$('brushSize').value}px`;};
$('zoomIn').onclick=()=>{zoom=Math.min(4,scale()*1.25);draw();};$('zoomOut').onclick=()=>{zoom=Math.max(.1,scale()/1.25);draw();};$('zoomFit').onclick=()=>{zoom=null;draw();};window.addEventListener('resize',draw);
if($('paddleMemory')){ $('paddleMemory').value=localStorage.getItem('manga.paddleMemory')==='balanced'?'balanced':'low';$('paddleMemory').onchange=()=>localStorage.setItem('manga.paddleMemory',$('paddleMemory').value);}
function visionOptions(){return {vision_assist:!!$('visionAssist')?.checked,vision_backend:'paddle_vl',paddle_memory:$('paddleMemory')?.value||'low',vision_recover:$('visionRecover')?.checked!==false};}
function renderVisionReport(){
  const node=$('visionReport');if(!node)return;
  const r=state?.vision_detection;if(!r){node.textContent=state?.regions?.length&&$('visionAssist')?.checked?'이 페이지는 PaddleOCR-VL 검증이 아직 적용되지 않았습니다. 말풍선 분석 + OCR을 다시 실행하세요.':'';return;}
  const gib=value=>typeof value==='number'?(value/1073741824).toFixed(2)+' GiB':'측정 불가';
  node.textContent=(r.model!=='PaddlePaddle/PaddleOCR-VL-1.8'?'이전 모델의 검증 기록입니다. PaddleOCR-VL 적용은 재분석이 필요합니다. ':'')+`${r.model_name||r.model||'PaddleOCR-VL-1.8-0.9B'}: 검증 ${r.verified} · 제외 ${r.rejected} · 보완 ${r.recovered} · 불확실 ${r.uncertain} · ${r.status==='complete'?'완료':'일부 실패'} | 워커 최대 할당 ${gib(r.memory?.worker_peak_allocated_bytes)} / 시스템 GPU 메모리 최대 ${gib(r.memory?.peak_used_bytes)} (다른 앱 포함)`+(r.errors?.length?' | '+r.errors.join(' / '):'');
}
for(const id of ['visionAssist','visionRecover'])if($(id)){
  const saved=localStorage.getItem('manga.'+id);
  if(saved!==null){if(id==='visionContext'||id==='visionBackend')$(id).value=saved;else $(id).checked=saved==='true';}
  $(id).onchange=()=>{localStorage.setItem('manga.'+id,String($(id).checked));renderVisionReport();};
}
async function startJob(action, extra={}) {
  if(busy||!state)return;
  await saveSelected();if(busy)return;notify('');setBusy(true);
  try {
    const job=await api(`/api/sessions/${state.id}/jobs`,{method:'POST',body:{action,model:$('modelSelect').value,
      confidence:Number($('confidence').value),size:Number($('detectSize').value),detailed:$('detailed').checked,
      glossary:$('glossary').value,style:$('styleInput').value,font_id:$('fontSelect').value,
      tone:$('toneSelect').value,context_note:$('contextNotes').value,exclude_effects:$('excludeEffects').checked,negative_text:$('negativeText').checked,
      personality_id:$('personalitySelect').value,nsfw_id:$('nsfwSelect').value,
      explain_effects:$('explainEffects').checked,
      separate_vertical_lines:$('separateVerticalLines').checked,
      default_text_style:quickTextStyle(),
      default_writing_mode:defaultWritingMode,
      ...visionOptions(),tile_size:Number($('analysisTileSize').value)||768,analysis_profile:$('analysisProfile').value||'original',ocr_engine:$('ocrEngine').value||'ppocr_v6_gpu',
      only_missing:!$('retranslateExisting').checked,...extra}});
    activeJob=job.id;localStorage.setItem('manga.job',job.id);await pollJob(job.id);
  }catch(e){setBusy(false);throw e;}
}
async function pollJob(id) {
  activeJob=id;cancelRequested=false;$('progressPanel').hidden=false;setBusy(true);
  try {
    for(;;){
      const job=await api(`/api/jobs/${id}`);$('progressText').textContent=job.message;$('progressPercent').textContent=`${Math.round(job.progress*100)}%`;$('progressBar').value=job.progress;
      if(job.status==='cancelling'){cancelRequested=true;updateControls();}
      if(job.status==='done'||job.status==='error'||job.status==='cancelled'){
        if(job.kind==='batch'){
          await acceptState(await api(`/api/sessions/${job.current_session_id||job.session_id}`),true);
          localStorage.setItem('manga.session',state.id);
        }else if(state?.id===job.session_id)await acceptState(await api(`/api/sessions/${job.session_id}`));
        await refreshPages();
        localStorage.removeItem('manga.job');activeJob=null;cancelRequested=false;
        if(job.status==='error')throw new Error(job.message+(job.errors?.length?'\n'+job.errors.slice(0,5).map(e=>`${pageItems.find(p=>p.id===e.session_id)?.filename||e.session_id}: ${e.error}`).join('\n'):''));
        notify(job.status==='cancelled'||job.kind==='batch'?job.message:job.removed_regions?`${job.message}. 정상 영역은 계속 처리했습니다. 삭제는 Ctrl+Z로 되돌릴 수 있습니다.`:state.regions.length?'작업을 완료했습니다. 말풍선과 대사를 확인해 주세요.':'감지된 말풍선이 없습니다. 신뢰도를 낮춰 다시 분석하거나 영역을 직접 추가하세요.',job.status!=='cancelled');
        break;
      }
      await new Promise(resolve=>setTimeout(resolve,1000));
    }
  }finally{setBusy(false);$('progressPanel').hidden=true;draw();}
}
$('analyzeButton').onclick=()=>{if(state?.regions.length)$('confirmDialog').showModal();else guard(()=>startJob('analyze'));};
$('cancelReanalyze').onclick=()=>$('confirmDialog').close();$('confirmReanalyze').onclick=()=>{$('confirmDialog').close();guard(()=>startJob('analyze'));};
$('translateButton').onclick=()=>guard(()=>startJob('translate'));$('renderButton').onclick=()=>guard(()=>startJob('render'));
$('downloadButton').onclick=()=>{window.location.href=`/api/sessions/${state.id}/download`;};$('exportButton').onclick=()=>{window.location.href=`/api/sessions/${state.id}/export`;};
async function addFiles(files) {
  if(busy||!files.length)return;await saveSelected();if(busy)return;setBusy(true);notify('');
  const imported=[],errors=[];let folder='';
  try{for(const file of files){
    try{
      if(/\.(cbz|zip)$/i.test(file.name)){const result=await uploadComic(file,false);imported.push(...result.session_ids);if(files.length===1)folder=result.collection_id;}
      else{const form=new FormData();form.append('file',file);await acceptState(await api('/api/upload',{method:'POST',body:form}),true);imported.push(state.id);localStorage.setItem('manga.session',state.id);}
    }catch(error){errors.push(`${file.name}: ${error.message}`);}
  }
  if(imported.length)replacePages(imported,folder);
  await refreshPages();
  if(errors.length)notify(`불러오기 실패 ${errors.length}개\n${errors.slice(0,5).join('\n')}`);
  }
  finally{setBusy(false);$('fileInput').value='';}
}
$('fileInput').onchange=()=>guard(()=>addFiles([...$('fileInput').files]));
document.querySelector('.upload').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();$('fileInput').click();}});
$('demoButton').onclick=()=>guard(async()=>{if(busy)return;await saveSelected();if(busy)return;setBusy(true);try{await acceptState(await api('/api/demo',{method:'POST'}),true);replacePages([state.id]);await refreshPages();localStorage.setItem('manga.session',state.id);}finally{setBusy(false);}});
$('dropZone').addEventListener('dragover',e=>{e.preventDefault();$('dropZone').classList.add('dragging');});$('dropZone').addEventListener('dragleave',()=>$('dropZone').classList.remove('dragging'));
$('dropZone').addEventListener('drop',e=>{e.preventDefault();$('dropZone').classList.remove('dragging');guard(()=>addFiles([...e.dataTransfer.files]));});
async function refreshStatus() {
  const status=await api('/api/status');$('runtime').textContent=`${status.gpu} · 서버 ${status.version||'이전 버전'}`;
  $('serverVersionNotice').hidden=status.version===APP_VERSION;
  $('serverVersionNotice').textContent=status.version===APP_VERSION?'':`화면은 ${APP_VERSION}이지만 서버는 ${status.version||'이전 버전'}입니다. 수정된 분석 코드를 적용하려면 기존 서버 창에서 Ctrl+C로 종료한 뒤 start.bat을 다시 실행하고 Ctrl+F5를 누르세요.`;
  const ollama=status.ollama,previous=localStorage.getItem('manga.model')||$('modelSelect').value;
  $('modelSelect').innerHTML=ollama.models.length?ollama.models.map(model=>`<option value="${escapeHtml(model)}">${escapeHtml(model.split('/').at(-1).replace(':',' · '))}</option>`).join(''):'<option value="">사용할 모델이 없습니다</option>';
  $('modelSelect').value=ollama.models.includes(previous)?previous:ollama.preferred;
  $('ollamaNote').textContent=ollama.connected?`${ollama.models.length}개 모델 연결됨 · 번역 시 이미지 모델의 VRAM을 해제합니다.`:ollama.error;
  updateControls();
}
$('refreshModels').onclick=()=>guard(refreshStatus);$('modelSelect').onchange=()=>{localStorage.setItem('manga.model',$('modelSelect').value);updateControls();};
window.addEventListener('beforeunload',event=>{if(dirty){event.preventDefault();event.returnValue='';}});
function clearFolderScope(){activeFolder='';activeSessionIds=null;localStorage.removeItem('manga.folderScope');localStorage.removeItem('manga.visibleSessions');}
async function addFolder(){
  if(busy)return;await saveSelected();if(busy)return;setBusy(true);notify('');$('progressPanel').hidden=false;
  try{
    $('progressText').textContent='폴더 이미지 목록 확인 중';$('progressPercent').textContent='';$('progressBar').value=0;
    const scan=await api('/api/folders/scan',{method:'POST',body:{path:$('folderPath').value.trim(),recursive:$('folderRecursive').checked}});
    if(!scan.files.length)throw new Error('폴더에 PNG, JPG, WEBP 이미지가 없습니다.');
    const imported=[],errors=[];let reused=0;
    for(let i=0;i<scan.files.length;i++){
      const file=scan.files[i];$('progressText').textContent=`이미지 추가 ${i+1}/${scan.files.length} · ${file.relative_path}`;
      $('progressPercent').textContent=`${Math.round((i+1)/scan.files.length*100)}%`;$('progressBar').value=(i+1)/scan.files.length;
      try{const result=await api('/api/folders/import-image',{method:'POST',body:{path:file.path,folder:scan.folder}});imported.push(result.session_id);if(result.reused)reused++;}
      catch(error){errors.push(`${file.relative_path}: ${error.message}`);}
    }
    if(imported.length){
      replacePages(imported,scan.folder);localStorage.setItem('manga.folderPath',activeFolder);
      await openSession(imported[0]);
    }else await refreshPages();
    notify(`${imported.length}페이지 추가 · 기존 작업 재사용 ${reused}개 · 실패 ${errors.length}개`+(errors.length?'\n'+errors.slice(0,5).join('\n'):''),errors.length===0);
  }finally{$('progressPanel').hidden=true;setBusy(false);}
}
async function undoEdit(){
  if(busy||!state)return;
  clearTimeout(autoSaveTimer);if(autoSavePromise)await autoSavePromise;
  if(dirty){dirty=false;renderEditor();updateControls();notify('저장하지 않은 수정을 되돌렸습니다.',true);return;}
  setBusy(true);
  try{const restored=await api(`/api/sessions/${state.id}/undo`,{method:'POST'});$('fontSelect').value=restored.font_id||'';localStorage.setItem('manga.font',$('fontSelect').value);await acceptState(restored);await refreshPages();notify(`${restored.undo_label} 작업을 되돌렸습니다.${restored.output_revision===restored.revision?' 이전 이미지도 복원했습니다.':' 미리보기를 갱신해 주세요.'}`,true);}
  finally{setBusy(false);}
}
async function deleteSelected(){
  if(busy||!selected())return;
  if(selected().locked)throw Error('잠금을 해제한 뒤 삭제하세요.');
  await saveSelected();if(busy||!selected())return;const id=selectedId;setBusy(true);
  try{await acceptState(await api(`/api/sessions/${state.id}/regions/${id}`,{method:'DELETE'}));await refreshPages();notify('선택한 말풍선을 삭제했습니다. Ctrl+Z로 복구할 수 있습니다.',true);}
  finally{setBusy(false);}
}
async function startBatch(){
  if(busy||!pageItems.length)return;
  await saveSelected();if(busy)return;notify('');setBusy(true);
  try{
    const job=await api('/api/batch/jobs',{method:'POST',body:{action:'full',session_ids:pageItems.map(p=>p.id),
      model:$('modelSelect').value,confidence:Number($('confidence').value),size:Number($('detectSize').value),
      detailed:$('detailed').checked,glossary:$('glossary').value,style:$('styleInput').value,
      font_id:$('fontSelect').value,tone:$('toneSelect').value,context_note:$('contextNotes').value,exclude_effects:$('excludeEffects').checked,negative_text:$('negativeText').checked,
      personality_id:$('personalitySelect').value,nsfw_id:$('nsfwSelect').value,
      explain_effects:$('explainEffects').checked,
      separate_vertical_lines:$('separateVerticalLines').checked,
      default_text_style:quickTextStyle(),
      default_writing_mode:defaultWritingMode,
      ...visionOptions(),tile_size:Number($('analysisTileSize').value)||768,analysis_profile:$('analysisProfile').value||'original',ocr_engine:$('ocrEngine').value||'ppocr_v6_gpu',
      only_missing:!$('retranslateExisting').checked}});
    activeJob=job.id;localStorage.setItem('manga.job',job.id);await pollJob(job.id);
  }catch(error){setBusy(false);throw error;}
}
async function downloadAll(){
  if(busy||!pageItems.length)return;await saveSelected();if(busy)return;setBusy(true);
  try{
    const response=await fetch('/api/batch/download',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({session_ids:pageItems.map(p=>p.id)})});
    if(!response.ok){const error=await response.json();throw new Error(error.detail||'전체 결과를 저장하지 못했습니다.');}
    const url=URL.createObjectURL(await response.blob()),link=document.createElement('a');
    link.href=url;link.download='manga-translated.zip';document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),60000);
  }finally{setBusy(false);}
}
async function exportToPath(kind){
  if(busy||!pageItems.length)return;await saveSelected();if(busy)return;setBusy(true);
  const sessionIds=pageItems.map(p=>p.id);
  try{
    notify('저장 위치 선택 창에서 원하는 폴더 또는 ZIP 파일명을 지정하세요.');
    const picked=await api('/api/batch/export/pick',{method:'POST',body:{kind,initial_path:localStorage.getItem('manga.exportPath')||''}});
    if(!picked.path){notify('저장을 취소했습니다.');return;}
    notify('현재 작업 목록의 번역 결과를 저장하고 있습니다…');
    const result=await api('/api/batch/export',{method:'POST',body:{kind,path:picked.path,overwrite:!!picked.overwrite,session_ids:sessionIds}});
    localStorage.setItem('manga.exportPath',picked.path);
    notify(`${result.saved}페이지 저장 완료 · 미완료/갱신 필요 ${result.skipped.length}페이지\n${result.path}`,true);
  }finally{setBusy(false);}
}
async function uploadComic(file,replace=true){
  if(file.size>512*1024*1024)throw Error('CBZ·ZIP 파일은 512MB 이하로 올려 주세요.');
  notify('만화책의 이미지 페이지를 파일명 순서로 추가하고 있습니다…');
  const form=new FormData();form.append('file',file);
  const result=await api('/api/archives/import',{method:'POST',body:form});
  if(replace&&result.session_ids.length)replacePages(result.session_ids,result.collection_id);
  if(result.session_ids.length){
    await acceptState(await api(`/api/sessions/${result.session_ids[0]}`),true);
    localStorage.setItem('manga.session',state.id);
  }
  if(replace)await refreshPages();
  const failures=result.errors.length?'\n읽지 못한 페이지: '+result.errors.slice(0,3).map(e=>`${e.file}: ${e.error}`).join('\n'):'';
  notify(`${result.session_ids.length}페이지 추가 · 기존 작업 ${result.reused}페이지 재사용${failures}`,!result.errors.length);
  return result;
}
async function importArchive(){
  const file=$('archiveInput').files[0];if(!file||busy)return;
  await saveSelected();if(busy)return;setBusy(true);
  try{await uploadComic(file);}finally{setBusy(false);$('archiveInput').value='';}
}
async function downloadCbz(){
  if(busy||!pageItems.length)return;await saveSelected();if(busy)return;setBusy(true);
  try{
    const result=await api('/api/batch/cbz/prepare',{method:'POST',body:{session_ids:pageItems.map(p=>p.id)}});
    const link=document.createElement('a');link.href=result.download_url;link.download='manga-translated.cbz';document.body.append(link);link.click();link.remove();
  }finally{setBusy(false);}
}
async function refreshFonts(preferred){
  const response=await api('/api/fonts');fontItems=response.fonts;
  const wanted=preferred??$('fontSelect').value??localStorage.getItem('manga.font')??'';
  $('fontSelect').innerHTML='<option value="">기본 폰트 · 맑은 고딕</option>'+fontItems.map(f=>`<option value="${escapeHtml(f.id)}">${escapeHtml(f.name)} (${escapeHtml(f.source)})</option>`).join('');
  $('fontSelect').value=fontItems.some(f=>f.id===wanted)?wanted:'';
  renderEditor();updateControls();
}
async function initialize(){
  initializeQuickColors();
  $('analysisTileSize').value=['512','768','1024','1280'].includes(localStorage.getItem('manga.tileSize'))?localStorage.getItem('manga.tileSize'):'768';
  $('ocrEngine').value=['ppocr_v6_gpu','ppocr_v6','manga_ocr','hayai','paddle_vl'].includes(localStorage.getItem('manga.ocrEngine'))?localStorage.getItem('manga.ocrEngine'):'ppocr_v6_gpu';
  $('analysisProfile').value=['original','jpg_light','jpg_small'].includes(localStorage.getItem('manga.analysisProfile'))?localStorage.getItem('manga.analysisProfile'):'original';
  const savedJob=localStorage.getItem('manga.job');if(savedJob)setBusy(true);
  try{
    voicePresets=await api('/api/voice-presets');
    for(const kind of ['personality','nsfw']){
      const value=localStorage.getItem('manga.'+kind)||'';
      $(kind+'Select').innerHTML=voiceOptions(kind,value);
    }
    updateVoicePreview();
    $('folderPath').value=localStorage.getItem('manga.folderPath')||(await api('/api/folders/default')).path;
    $('toneSelect').value=localStorage.getItem('manga.tone')||'preserve';
    $('contextNotes').value=localStorage.getItem('manga.contextNotes')||'';
    $('excludeEffects').checked=localStorage.getItem('manga.excludeEffects')!=='false';
    $('negativeText').checked=localStorage.getItem('manga.negativeText')!=='false';
    $('separateVerticalLines').checked=localStorage.getItem('manga.separateVerticalLines')==='true';
    $('explainEffects').checked=localStorage.getItem('manga.explainEffects')==='true';
    if($('explainEffects').checked)$('excludeEffects').checked=true;
    await refreshFonts(localStorage.getItem('manga.font')||'');
    await refreshPages();const saved=localStorage.getItem('manga.session');
    if(saved&&pageItems.some(p=>p.id===saved))await openSession(saved);else if(pageItems.length)await openSession(pageItems[0].id);
    await refreshStatus();
    if(savedJob){try{await pollJob(savedJob);}catch(error){localStorage.removeItem('manga.job');throw error;}}
  }finally{if(!savedJob||!activeJob)setBusy(false);}
}
$('oneClickButton').onclick=()=>guard(()=>startJob('full'));
$('cancelJobButton').onclick=()=>guard(async()=>{
  if(!activeJob||cancelRequested)return;cancelRequested=true;updateControls();
  try{const job=await api(`/api/jobs/${activeJob}/cancel`,{method:'POST'});$('progressText').textContent=job.message;}
  catch(error){cancelRequested=false;updateControls();throw error;}
});
$('batchTranslateButton').onclick=()=>guard(startBatch);
$('reviewInboxButton').onclick=()=>guard(openReviewInbox);$('closeReviewDialog').onclick=()=>$('reviewDialog').close();$('showAcknowledgedReview').onchange=renderReviewInbox;
$('downloadAllButton').onclick=()=>guard(downloadAll);
$('saveToFolderButton').onclick=()=>guard(()=>exportToPath('folder'));
$('saveToZipButton').onclick=()=>guard(()=>exportToPath('zip'));
$('downloadCbzButton').onclick=()=>guard(downloadCbz);
$('readerButton').onclick=()=>guard(async()=>{if(busy)return;await saveSelected();if(busy)return;sessionStorage.setItem('manga.readerSessions',JSON.stringify(pageItems.map(p=>p.id)));location.href=`/reader?selection=1&scope=${encodeURIComponent(activeFolder)}&session=${encodeURIComponent(state?.id||'')}`;});
$('archiveInput').onchange=()=>guard(importArchive);
$('addFolderButton').onclick=()=>guard(addFolder);
$('folderButton').onclick=()=>guard(async()=>{
  if(busy)return;let chosen=null;setBusy(true);notify('Windows 폴더 선택 창에서 만화 폴더를 선택하세요.');
  try{chosen=await api('/api/folders/pick',{method:'POST',body:{initial_path:$('folderPath').value}});}
  finally{setBusy(false);}
  if(chosen?.path){$('folderPath').value=chosen.path;localStorage.setItem('manga.folderPath',chosen.path);await addFolder();}
  else notify('폴더 선택을 취소했습니다.');
});
$('manualFolderButton').onclick=()=>{if(busy)return;$('folderPanel').hidden=!$('folderPanel').hidden;if(!$('folderPanel').hidden)$('folderPath').focus();};
$('folderPath').addEventListener('keydown',event=>{if(event.key==='Enter'){event.preventDefault();guard(addFolder);}});
$('showAllPages').onclick=()=>guard(async()=>{if(busy)return;await saveSelected();clearFolderScope();await refreshPages();});
$('undoEditButton').onclick=()=>guard(undoEdit);$('deleteSelectedButton').onclick=()=>guard(deleteSelected);
$('fontSelect').onchange=()=>{localStorage.setItem('manga.font',$('fontSelect').value);updateControls();notify('폰트를 선택했습니다. 미리보기 갱신 또는 원클릭 번역으로 적용하세요.',true);};
function quickTextStyle(){
  return {text_fill:$('quickColorMode').value,color_start:$('quickColorStart').value,color_end:$('quickColorEnd').value,gradient_direction:$('quickColorDirection').value};
}
function updateLayoutControls(){
  const targets=$('layoutScope').value==='selected'?(selected()?[selected()]:[]):(state?.regions||[]);
  const modes=[...new Set(targets.map(r=>r.writing_mode||'auto'))];
  const mode=modes.length===1?modes[0]:targets.length?'':defaultWritingMode;
  for(const [id,value] of [['layoutHorizontal','horizontal'],['layoutVertical','vertical'],['layoutAuto','auto']]){
    $(id).disabled=busy;$(id).classList.toggle('active',mode===value);$(id).setAttribute('aria-pressed',String(mode===value));
  }
  $('layoutScope').disabled=busy;
  $('layoutStatus').textContent=`현재 ${$('layoutScope').value==='selected'?'선택':'페이지'}: ${mode?layoutNames[mode]:'혼합'} · 새 글자 기본값: ${layoutNames[defaultWritingMode]}`;
}
async function applyLayout(mode){
  if(busy)return;await saveSelected();if(busy)return;
  const selectedOnly=$('layoutScope').value==='selected';
  let needsRender=false,applied=false;
  if(state?.regions.length&&(!selectedOnly||selected())){
    setBusy(true);
    try{
      const next=await api(`/api/sessions/${state.id}/layout`,{method:'POST',body:{writing_mode:mode,region_ids:selectedOnly?[selectedId]:null}});
      applied=true;
      await acceptState(next);needsRender=state.output_revision!==state.revision;
      if(!needsRender&&state.output_url){view='output';setActiveView();draw();}
      await refreshPages();
    }finally{setBusy(false);}
  }
  defaultWritingMode=mode;localStorage.setItem('manga.writingMode',mode);updateLayoutControls();
  notify(`${layoutNames[mode]}로 설정했습니다.${applied?' 번역문을 유지하고 배치만 갱신합니다.':' 새로 감지·추가할 글자의 기본값으로 저장했습니다.'}`,true);
  if(needsRender)await startJob('render');
}
for(const [id,mode] of [['layoutHorizontal','horizontal'],['layoutVertical','vertical'],['layoutAuto','auto']])$(id).onclick=()=>guard(()=>applyLayout(mode));
$('layoutScope').onchange=updateLayoutControls;
for(const [id,key] of [['analysisTileSize','manga.tileSize'],['analysisProfile','manga.analysisProfile'],['ocrEngine','manga.ocrEngine']])$(id).onchange=()=>{localStorage.setItem(key,$(id).value);notify('OCR·이미지 설정은 다음 분석 또는 OCR 다시 읽기에 적용됩니다. 원본과 출력 크기는 유지합니다.',true);};
function updateQuickColors(){
  const style=quickTextStyle(),preview=$('quickColorPreview');
  preview.style.backgroundImage=style.text_fill==='gradient'?`linear-gradient(${gradientDirections[style.gradient_direction][1]},${style.color_start},${style.color_end})`:'none';
  preview.style.color=style.text_fill==='gradient'?'transparent':style.text_fill==='auto'?'#687089':style.color_start;
  preview.style.textShadow=style.text_fill==='solid'&&style.color_start.toLowerCase()==='#ffffff'?'0 0 2px #333':'none';
  localStorage.setItem('manga.defaultTextStyle',JSON.stringify(style));
}
function initializeQuickColors(){
  $('quickColorDirection').innerHTML=Object.entries(gradientDirections).map(([id,item])=>`<option value="${id}">${item[0]}</option>`).join('');
  try{
    const saved=JSON.parse(localStorage.getItem('manga.defaultTextStyle')||'{}');
    if(['auto','solid','gradient'].includes(saved.text_fill))$('quickColorMode').value=saved.text_fill;
    if(/^#[0-9a-fA-F]{6}$/.test(saved.color_start))$('quickColorStart').value=saved.color_start;
    if(/^#[0-9a-fA-F]{6}$/.test(saved.color_end))$('quickColorEnd').value=saved.color_end;
    if(Object.hasOwn(gradientDirections,saved.gradient_direction))$('quickColorDirection').value=saved.gradient_direction;
  }catch{}
  updateQuickColors();
}
async function applyQuickColors(all=false){
  if(busy||!state||(!all&&!selected()))return;
  await saveSelected();if(busy)return;setBusy(true);
  try{
    const body={...quickTextStyle(),region_ids:all?null:[selectedId]};
    await acceptState(await api(`/api/sessions/${state.id}/text-style`,{method:'POST',body}));
    if(state.output_revision===state.revision){view='output';setActiveView();draw();}
    await refreshPages();
    notify(`${all?'현재 페이지 전체':'선택 말풍선'} 글자색을 변경했습니다.${state.output_revision===state.revision?'':' 미리보기 갱신으로 AI 채우기를 적용하세요.'}`,true);
  }finally{setBusy(false);}
}
for(const id of ['quickColorMode','quickColorStart','quickColorEnd','quickColorDirection'])$(id).oninput=updateQuickColors;
for(const [id,color] of [['quickBlack','#000000'],['quickWhite','#ffffff']])$(id).onclick=()=>{if(busy)return;$('quickColorMode').value='solid';$('quickColorStart').value=color;updateQuickColors();};
$('quickAuto').onclick=()=>{if(busy)return;$('quickColorMode').value='auto';updateQuickColors();};
$('applySelectedColor').onclick=()=>guard(()=>applyQuickColors(false));
$('applyPageColor').onclick=()=>guard(()=>applyQuickColors(true));
$('toneSelect').onchange=()=>{localStorage.setItem('manga.tone',$('toneSelect').value);notify('말투 설정을 바꿨습니다. 기존 대사는 이 대사 재번역을 누르거나 기존 번역 다시 번역을 선택해 적용하세요.',true);};
for(const kind of ['personality','nsfw'])$(kind+'Select').onchange=()=>{localStorage.setItem('manga.'+kind,$(kind+'Select').value);updateVoicePreview();notify('기본 성향을 변경했습니다. 기존 대사는 재번역할 때 적용됩니다.',true);};
$('contextNotes').oninput=()=>localStorage.setItem('manga.contextNotes',$('contextNotes').value);
$('explainEffects').onchange=()=>{localStorage.setItem('manga.explainEffects',String($('explainEffects').checked));if($('explainEffects').checked){$('excludeEffects').checked=true;localStorage.setItem('manga.excludeEffects','true');updateControls();}};
$('negativeText').onchange=()=>{localStorage.setItem('manga.negativeText',String($('negativeText').checked));notify('흰 글자 보완 감지 설정은 다음 분석부터 적용됩니다. 기존 페이지는 말풍선 분석 + OCR을 다시 실행하세요.',true);};
$('separateVerticalLines').onchange=()=>{localStorage.setItem('manga.separateVerticalLines',String($('separateVerticalLines').checked));notify('세로 줄 분리 설정은 다음 말풍선 분석 + OCR부터 적용됩니다.',true);};
$('excludeEffects').onchange=()=>guard(async()=>{
  if(!$('excludeEffects').checked){$('explainEffects').checked=false;localStorage.setItem('manga.explainEffects','false');}
  localStorage.setItem('manga.excludeEffects',String($('excludeEffects').checked));updateControls();
  if(state&&!busy)await startJob('render');
});
$('fontFile').onchange=()=>guard(async()=>{
  const file=$('fontFile').files[0];if(!file||busy)return;await saveSelected();if(busy)return;setBusy(true);
  try{const form=new FormData();form.append('file',file);const font=await api('/api/fonts',{method:'POST',body:form});await refreshFonts(font.id);localStorage.setItem('manga.font',font.id);notify(`${font.name} 폰트를 추가했습니다. 미리보기를 갱신해 적용하세요.`,true);}
  finally{$('fontFile').value='';setBusy(false);}
});
document.addEventListener('keydown',event=>{
  const editable=event.target instanceof Element&&event.target.closest('input,textarea,select,[contenteditable="true"]');
  if(editable||event.defaultPrevented||event.isComposing||busy||$('confirmDialog').open)return;
  if((event.ctrlKey||event.metaKey)&&!event.shiftKey&&!event.altKey&&event.key.toLowerCase()==='z'){event.preventDefault();guard(undoEdit);}
  else if(event.key==='Delete'&&!event.ctrlKey&&!event.metaKey&&!event.altKey){if(selected()){event.preventDefault();guard(deleteSelected);}}
  else if(event.key==='Escape'){gesture=null;selectTool('select');}
  else if(event.key.toLowerCase()==='v'&&!event.ctrlKey&&!event.metaKey&&!event.altKey){selectTool('select');}
});
async function guard(callback){try{await callback();}catch(error){notify(error.message);console.error(error);}}
guard(initialize);
