#!/usr/bin/env python3
"""Chromium lifecycle mock, no MRT2/Ollama/Gemini or external network."""
import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


async def check():
    from playwright.async_api import async_playwright
    c=json.loads((ROOT/'evaluation/h4/config.json').read_text())
    os.environ['PLAYWRIGHT_BROWSERS_PATH']=str((ROOT/c['browser_path']).resolve())
    module=(ROOT/'evaluation/h4_final/player_lifecycle.js').read_text()
    harness=(ROOT/'examples/linux_web/h4/harness.js').read_text()
    callback=harness.split('window.__h4Played=',1)[1].split('window.__h4Metrics=',1)[0].strip().rstrip(';')
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True,args=['--no-sandbox'])
        context=await browser.new_context();await context.route('**/*',lambda route:route.abort())
        page=await context.new_page();await page.goto('about:blank')
        result=await page.evaluate("""async ({module,callback})=>{
          const {createPlayerObserver}=await import('data:text/javascript;base64,'+module);
          let rows=[], retired=[], stop=false;
          const make=()=>new Function('h4','calibration','performance','emit','return ('+callback+');')(
            {running:true},{offset_ms:10000,error_bound_ms:.4},{now:()=>5000},(kind,data)=>rows.push({kind,...data}));
          const original=make(),ctx={state:'running',currentTime:3,sampleRate:48000,baseLatency:.01},node={};
          const data={type:'h4_played',contextTime:3.04,frame:{frame_id:7,sequence:1}};
          let oldError;try{original(data,null);}catch(e){oldError=e.message;}
          if(!oldError?.includes('currentTime'))throw Error('Old null callback did not reproduce');
          original(data,ctx);const expected=JSON.stringify(rows.pop());
          let current=ctx,currentNode=node;
          const observer=createPlayerObserver({context:ctx,node,currentContext:()=>current,currentNode:()=>currentNode,
            stopping:()=>stop,played:original,retired:(data,reason)=>retired.push({frame_id:data.frame.frame_id,reason})});
          observer(data);if(JSON.stringify(rows.pop())!==expected)throw Error('Active T5 changed');
          stop=true;observer(data);stop=false;ctx.state='closed';observer(data);ctx.state='running';
          current=null;currentNode=null;observer(data);
          const next={...ctx,currentTime:8},nextNode={};current=next;currentNode=nextNode;observer(data);
          if(rows.length)throw Error('Retired callback fabricated T5');
          const fresh=createPlayerObserver({context:next,node:nextNode,currentContext:()=>current,currentNode:()=>currentNode,
            stopping:()=>stop,played:original,retired:(data,reason)=>retired.push({reason})});
          fresh({...data,contextTime:8.04,frame:{frame_id:9,sequence:2}});
          if(rows.length!==1 || rows[0].frame.frame_id!==9 || rows[0].frame.sequence!==2)throw Error('Restart frame identity changed');
          return {old_error:oldError,active_t5_identical:true,restart_frame_identity_preserved:true,retired,
            stages:['stopping','closed','destroyed','replaced_by_next_player'],physical_audio_output_measured:false};
        }""",{'module':base64.b64encode(module.encode()).decode(),'callback':callback})
        result['chromium']=browser.version;await browser.close()
        return result|{'real_model_inference':False,'api_requests':0,'external_network':'aborted'}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);a=parser.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    value=asyncio.run(check())
    with a.output.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2)
    print(json.dumps(value,ensure_ascii=False))
