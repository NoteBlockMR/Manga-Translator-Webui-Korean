const test=require('node:test');
const assert=require('node:assert/strict');
const {mount,INTERVAL,KEY}=require('../static/support-banner.js');

function fixture(memory=new Map(),time=1000){
  let tick=time, timer, delay, callback;
  const banner={hidden:true},close={},listeners={};
  const storage={getItem:key=>memory.get(key)??null,setItem:(key,value)=>memory.set(key,value)};
  const control=mount({banner,close,storage,now:()=>tick,schedule:(fn,ms)=>{callback=fn;delay=ms;return ++timer||1;},cancel:()=>{},events:{addEventListener:(name,fn)=>listeners[name]=fn}});
  return {banner,close,memory,control,listeners,get delay(){return delay;},advance:ms=>{tick+=ms;callback?.();}};
}
test('banner appears initially, closes, and returns after exactly 20 minutes',()=>{
  const f=fixture();assert.equal(f.banner.hidden,false);f.close.onclick();
  assert.equal(f.banner.hidden,true);assert.equal(f.delay,INTERVAL);
  f.advance(INTERVAL-1);assert.equal(f.banner.hidden,true);
  f.advance(1);assert.equal(f.banner.hidden,false);
});
test('reload and a second tab honor the persisted dismissal deadline',()=>{
  const f=fixture();f.close.onclick();
  const reload=fixture(f.memory,1000+5*60*1000);
  assert.equal(reload.banner.hidden,true);assert.equal(reload.delay,15*60*1000);
  f.memory.delete(KEY);reload.listeners.storage({key:KEY});assert.equal(reload.banner.hidden,false);
});
test('blocked storage still permits dismissal and timed return',()=>{
  const banner={},close={};let fn;
  mount({banner,close,storage:{getItem(){throw Error();},setItem(){throw Error();}},now:()=>0,schedule:f=>{fn=f;return 1;},cancel(){}});
  assert.equal(banner.hidden,false);assert.doesNotThrow(()=>close.onclick());assert.equal(banner.hidden,true);assert.equal(typeof fn,'function');
});
