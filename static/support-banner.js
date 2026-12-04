'use strict';
(function(root){
  const INTERVAL=20*60*1000, KEY='manga.supportBanner.hiddenUntil';
  function mount({banner,close,storage,now=Date.now,schedule=setTimeout,cancel=clearTimeout,events}){
    if(!banner||!close)return;
    let timer=null, hiddenUntil=0;
    function read(){try{const value=Number(storage.getItem(KEY));hiddenUntil=Number.isFinite(value)?value:0;}catch{}}
    function refresh(){
      if(timer!==null){cancel(timer);timer=null;}
      const remaining=hiddenUntil-now();
      banner.hidden=remaining>0;
      if(remaining>0)timer=schedule(refresh,Math.min(remaining,INTERVAL));
    }
    close.onclick=()=>{
      hiddenUntil=now()+INTERVAL;
      try{storage.setItem(KEY,String(hiddenUntil));}catch{}
      refresh();
    };
    read();refresh();
    events?.addEventListener('storage',event=>{if(event.key===KEY||event.key===null){read();refresh();}});
    events?.addEventListener('pageshow',()=>{read();refresh();});
    return {refresh};
  }
  if(typeof module==='object'&&module.exports)module.exports={mount,INTERVAL,KEY};
  else {
    // Storage may be disabled; closing must still work for this page.
    let storage;try{storage=root.localStorage;}catch{}
    mount({banner:root.document.getElementById('supportBanner'),close:root.document.getElementById('closeSupportBanner'),storage,events:root});
  }
})(typeof window==='undefined'?globalThis:window);
