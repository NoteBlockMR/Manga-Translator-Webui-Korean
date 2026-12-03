const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');
function harness(saved={}){
  const memory=new Map(Object.entries(saved)),elements=new Map();
  const element=id=>{
    if(!elements.has(id))elements.set(id,{value:'',checked:false,style:{},classList:{toggle(){},add(){},remove(){}},getContext(){return {};},addEventListener(){},querySelectorAll(){return [];}});
    return elements.get(id);
  };
  const context=vm.createContext({console,Intl,setTimeout,clearTimeout,FormData:class{append(){}},
    localStorage:{getItem:k=>memory.get(k)??null,setItem:(k,v)=>memory.set(k,String(v)),removeItem:k=>memory.delete(k)},
    document:{getElementById:element,querySelector:element,querySelectorAll:()=>[],addEventListener(){}},window:{addEventListener(){}},
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname,'../static/app.js'),'utf8').replace('guard(initialize);',''),context);
  vm.runInContext(`updateControls=()=>{};saveSelected=async()=>{};acceptState=async next=>{state=next;};`,context);
  const run=code=>vm.runInContext(code,context);
  const ids=()=>JSON.parse(run('JSON.stringify(pageItems.map(p=>p.id))'));
  return {run,ids,memory,element};
}
test('new imports replace the list and persist through reload; show all retains earlier work',async()=>{
  const h=harness();
  h.run(`let records=[{id:'old',filename:'0.png'}];let serial=0;
    api=async (url)=>{if(url==='/api/sessions')return records;if(url==='/api/upload'){const p={id:'new'+(++serial),filename:serial+'.png'};records.push(p);return p;}throw Error(url);};`);
  await h.run(`addFiles([{name:'1.png'},{name:'2.png'}])`);
  assert.deepEqual(h.ids(),['new1','new2']);
  await h.run(`addFiles([{name:'3.png'}])`);
  assert.deepEqual(h.ids(),['new3']);
  const reloaded=harness(Object.fromEntries(h.memory));
  reloaded.run(`api=async()=>[{id:'old',filename:'0.png'},{id:'new3',filename:'3.png'}]`);
  await reloaded.run('refreshPages()');assert.deepEqual(reloaded.ids(),['new3']);
  await h.run('clearFolderScope();refreshPages()');
  assert.equal(h.ids().length,4);
});
test('reimporting a folder shows only the current scan, including reused sessions',async()=>{
  const h=harness();
  h.run(`let scanIds=['a','b'];let records=['a','b','removed'].map(id=>({id,filename:id+'.png',folder_root:'folder'}));
    api=async(url,opts)=>{if(url==='/api/sessions')return records;
      if(url==='/api/folders/scan')return {folder:'folder',files:scanIds.map(id=>({path:id,relative_path:id+'.png'}))};
      if(url==='/api/folders/import-image')return {session_id:opts.body.path,reused:true};
      if(url.startsWith('/api/sessions/'))return {id:url.split('/').at(-1)};throw Error(url);};`);
  await h.run('addFolder()');assert.deepEqual(h.ids(),['a','b']);
  await h.run(`scanIds=['b'];addFolder()`);assert.deepEqual(h.ids(),['b']);
});
test('failed imports retain the previous list; partial success replaces it with successful files',async()=>{
  const h=harness();
  h.run(`let records=[{id:'old',filename:'0.png'}],fail=true;
    replacePages(['old']);api=async url=>{if(url==='/api/sessions')return records;
      if(url==='/api/upload'){if(fail)throw Error('bad image');fail=true;records.push({id:'good',filename:'1.png'});return {id:'good'};}throw Error(url);};`);
  await h.run(`addFiles([{name:'bad.png'}])`);assert.deepEqual(h.ids(),['old']);
  await h.run(`fail=false;addFiles([{name:'good.png'},{name:'bad.png'}])`);assert.deepEqual(h.ids(),['good']);
});
test('mixed archive and image imports share a fresh list without earlier archive pages',async()=>{
  const h=harness();
  h.run(`const records=[{id:'old',filename:'0.png'},{id:'a',filename:'1.png',folder_root:'archive:x'},{id:'b',filename:'2.png'}];
    api=async url=>{if(url==='/api/sessions')return records;
      if(url==='/api/archives/import')return {session_ids:['a'],collection_id:'archive:x',errors:[],reused:0};
      if(url==='/api/upload')return records[2];if(url==='/api/sessions/a')return records[1];throw Error(url);};`);
  await h.run(`addFiles([{name:'book.cbz',size:100},{name:'2.png'}])`);
  assert.deepEqual(h.ids(),['a','b']);
});

test('top color buttons save defaults and apply only to the requested scope',async()=>{
  const h=harness();
  h.run(`$('quickColorMode').value='auto';$('quickColorStart').value='#14161c';$('quickColorEnd').value='#7856ff';$('quickColorDirection').value='down';
    state={id:'page',regions:[{id:'r1'},{id:'r2'}],revision:1,output_revision:1};selectedId='r2';
    let styleRequests=[];setActiveView=()=>{};draw=()=>{};
    api=async(url,options)=>{if(url==='/api/sessions')return [{id:'page',filename:'page.png'}];styleRequests.push(options.body);return state;};`);
  h.element('quickWhite').onclick();
  assert.equal(JSON.parse(h.memory.get('manga.defaultTextStyle')).color_start,'#ffffff');
  await h.run('applyQuickColors(false)');
  assert.deepEqual(JSON.parse(h.run('JSON.stringify(styleRequests[0].region_ids)')),['r2']);
  await h.run('applyQuickColors(true)');
  assert.equal(h.run('styleRequests[1].region_ids'),null);
  assert.equal(h.run('styleRequests[1].text_fill'),'solid');
});

test('an older running server is identified and the notice clears after restart',async()=>{
  const h=harness();
  h.run(`let serverVersion;api=async()=>({version:serverVersion,gpu:'GPU',ollama:{models:[],preferred:'',connected:true}});`);
  await h.run('refreshStatus()');
  assert.equal(h.element('serverVersionNotice').hidden,false);
  assert.match(h.element('serverVersionNotice').textContent,/start.bat/);
  await h.run('serverVersion=APP_VERSION;refreshStatus()');
  assert.equal(h.element('serverVersionNotice').hidden,true);
});
