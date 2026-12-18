/** Opt-in H4 panel in the original app module; same PCM and visual HTTP routes. */
export async function installH4(api) {
  const cfg = await (await fetch('/h4/config')).json();
  const h4 = window.__h4 = {done:false, error:null, running:false, method:cfg.method};
  const panel = document.createElement('section');
  panel.style.cssText='padding:16px;margin:16px;border:2px solid #6a9;background:#18252b;color:white';
  panel.innerHTML=`<strong>H4 Benchmark · ${cfg.method}</strong> <select id="h4-phase"><option value="pilot">60秒 Pilot</option><option value="main">固定 Main</option></select> <button id="h4-start">Start H4</button><pre id="h4-status">固定画像を自動入力します。元のカメラ機能は通常起動時には変更されません。</pre>`;
  document.body.prepend(panel);
  let queue=[], calibration=null, resolveStarted=null, lastMetrics=null;
  const status=(text)=>{document.querySelector('#h4-status').textContent=text;};
  const post=(path,value)=>fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(value)}).then(async r=>{if(!r.ok)throw new Error(`${path}: HTTP ${r.status}`);return r.json();});
  const flush=async()=>{if(queue.length){const batch=queue;queue=[];await post('/h4/events',batch);}};
  const sleep=(ms)=>new Promise(r=>setTimeout(r,Math.max(0,ms)));
  const emit=(kind,fields={})=>queue.push({kind,client_ms:performance.now(),...fields});
  async function calibrate() {
    const rows=[];
    for(let i=0;i<9;i++){
      const a=performance.now(), reply=await(await fetch('/h4/clock',{cache:'no-store'})).json(), b=performance.now();
      rows.push({offset_ms:reply.server_ms-(a+b)/2,rtt_ms:b-a,error_bound_ms:(b-a)/2});
    }
    rows.sort((a,b)=>a.rtt_ms-b.rtt_ms);calibration=rows[0];emit('clock', {calibration,samples:rows});
  }
  window.__h4Control=(message)=>{
    if(message.type==='stream_started' && resolveStarted){resolveStarted();resolveStarted=null;}
    if(['visual_error','error'].includes(message.type))emit('control_error',{message});
  };
  window.__h4Played=(data,ctx)=>{
    if(!h4.running || !calibration)return;
    const now=performance.now(), contextNow=ctx.currentTime;
    const t5_client_ms=now+(data.contextTime-contextNow)*1000;
    emit('t5',{frame:data.frame,context_time:data.contextTime,t5_client_ms,
      t5_server_seconds:(t5_client_ms+calibration.offset_ms)/1000,
      clock_error_bound_ms:calibration.error_bound_ms, audio_clock_quantum_ms:128/ctx.sampleRate*1000,
      timestamp_kind:'Estimated browser performance time of AudioWorklet graph write; not physical speaker output',
      sample_rate:ctx.sampleRate,base_latency:ctx.baseLatency,output_latency:ctx.outputLatency??null});
  };
  window.__h4Metrics=(data)=>{
    if(h4.running && data.type==='metrics'){lastMetrics=data;emit('worklet_metrics',data);}
  };
  h4.run=async(phase='pilot')=>{
    if(h4.running)throw new Error('Already running');
    h4.running=true;h4.done=false;h4.error=null;
    const options=cfg[phase]; const blobs=await Promise.all(cfg.images.map(async im=>(await fetch(im.url)).blob()));
    const timer=setInterval(()=>flush().catch(e=>{h4.error=String(e);}),1000);
    try {
      for(let trial=0;trial<options.repeats;trial++){
        queue=[];lastMetrics=null;calibration=null;
        await post('/h4/begin',{trial:`${phase}_${trial}`,phase,browser:true,options,method:cfg.method,userAgent:navigator.userAgent});
        const visual=api.visualInput;visual.releaseSource();visual.generation+=1;visual.sequence=0;
        visual.enabled=cfg.method!=='MRT2';visual.elements.mode.value='camera';
        visual.elements.model.value=({V1:'gemini',V2:'gemma',V3:'qwen'})[cfg.method]??'gemma';
        visual.elements.ratio.value='0:1';visual.elements['allow-extra-tags'].checked=false;
        const started=new Promise((resolve,reject)=>{resolveStarted=resolve;setTimeout(()=>reject(new Error('stream start timeout')),120000);});
        await api.start();await started;await calibrate();
        const origin=performance.now()+100;emit('schedule_origin',{origin,options});
        for(let step=0;step*options.interval_seconds<options.seconds;step++){
          const due=origin+step*options.interval_seconds*1000;await sleep(due-performance.now());
          if(cfg.method==='MRT2')continue;
          const sequence=++visual.sequence, index=step%3;
          const t0=performance.now();emit('t0',{sequence,image_id:cfg.images[index].id,scheduled_ms:due,
            t0_server_seconds:(t0+calibration.offset_ms)/1000,clock_error_bound_ms:calibration.error_bound_ms});
          const url=`/api/visual/frame/${encodeURIComponent(visual.token)}?generation=${visual.generation}&sequence=${sequence}`;
          const reply=await fetch(url,{method:'POST',body:blobs[index],headers:{'Content-Type':blobs[index].type}});
          emit('upload_result',{sequence,http_status:reply.status});
        }
        await sleep(origin+options.seconds*1000-performance.now());
        status(`${cfg.method} ${phase} trial ${trial+1}/${options.repeats}: stopping`);
        api.stop();await sleep(1000);await calibrate();await flush();
        for(let i=0;i<30;i++){
          const health=await(await fetch('/api/health')).json();if(!health.stream_active)break;await sleep(200);
        }
        await post('/h4/end',{trial:`${phase}_${trial}`,lastMetrics});
      }
      h4.done=true;status('完了。サーバーにJSONL/集計用データを保存しました。');
    } catch(e){h4.error=String(e);api.stop();await flush();status(h4.error);throw e;}
    finally{clearInterval(timer);h4.running=false;}
  };
  document.querySelector('#h4-start').onclick=()=>h4.run(document.querySelector('#h4-phase').value).catch(console.error);
  h4.ready=true;
}
