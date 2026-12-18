"""Browser availability plus deterministic PCM equivalence of worklet hooks."""
import asyncio
import json
import os
from .common import ROOT,config,absolute,atomic
from .server import overlay_worklet


async def check():
    from playwright.async_api import async_playwright
    c=config();os.environ['PLAYWRIGHT_BROWSERS_PATH']=str(absolute(c['browser_path']))
    original=(ROOT/'examples/linux_web/audio-worklet.js').read_text()
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True,args=['--no-sandbox'])
        page=await browser.new_page()
        value=await page.evaluate('''([original,instrumented])=>{
          const make=(source)=>{
            let klass; const messages=[]; let currentTime=0,currentFrame=0; const sampleRate=48000;
            const AudioWorkletProcessor=class{constructor(){this.port={postMessage:x=>messages.push(x)}}};
            const registerProcessor=(name,c)=>klass=c;eval(source);
            return {player:new klass({processorOptions:{frameSamples:1920,targetFrames:3,maxTargetFrames:6}}),messages,
              step(){currentFrame+=128;currentTime=currentFrame/sampleRate;}};
          };
          const a=make(original),b=make(instrumented);let equal=true;
          for(let i=0;i<700;i++){
            if(i===0 || i===240 || i===500){
              for(let k=0;k<4;k++){
                const data=new Float32Array(3840);for(let n=0;n<data.length;n++)data[n]=Math.sin(n/17)/8;
                a.player.port.onmessage({data:{type:'audio',buffer:data.buffer.slice(0)}});
                b.player.port.onmessage({data:{type:'audio',buffer:data.buffer.slice(0),h4:{frame_id:i+k,sequence:k}}});
              }
            }
            const ao=[[new Float32Array(128),new Float32Array(128)]],bo=[[new Float32Array(128),new Float32Array(128)]];
            a.player.process([],ao);b.player.process([],bo);
            for(let ch=0;ch<2;ch++)for(let n=0;n<128;n++)if(ao[0][ch][n]!==bo[0][ch][n])equal=false;
            a.step();b.step();
          }
          return {pcm_bitwise_equal:equal,quanta:700,samples_per_channel:89600,
            original_underruns:a.player.underruns,instrumented_underruns:b.player.underruns,
            tagged_frame_callbacks:b.messages.filter(x=>x.type==='h4_played').length,
            missing_samples:b.player.h4MissingSamples};
        }''',[original,overlay_worklet(original)])
        value.update(chromium=browser.version,scope='Deterministic graph simulator; real AudioWorklet verified separately in Browser Pilot')
        await browser.close()
    assert value['pcm_bitwise_equal'] and value['original_underruns']==value['instrumented_underruns'] and value['tagged_frame_callbacks']>0
    atomic(absolute(c['output'])/'browser_checks.json',value)
    print(json.dumps(value))


if __name__=='__main__':asyncio.run(check())
