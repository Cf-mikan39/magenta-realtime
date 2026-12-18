"""Non-browser client of the exact production WebSocket and visual HTTP routes."""
import asyncio
from pathlib import Path
import time
import json
import httpx
import websockets
from .common import checked,absolute


async def run(c,method,phase):
    base='http://'+c['server']['host']+':'+str(c['server']['port']);options=c[phase]
    rows=checked(absolute(c['output'])/'selection.json')['rows']
    async with httpx.AsyncClient(timeout=120) as client:
        for trial in range(options['repeats']):
            name='backend_'+phase+'_'+str(trial)
            await client.post(base+'/h4/begin',json={'trial':name,'phase':phase,'browser':False,'options':options,'method':method})
            async with websockets.connect(base.replace('http','ws')+'/ws/audio',max_size=2**24) as ws:
                hello=json.loads(await ws.recv());token=hello['visual_session'];ready=asyncio.Event()
                await ws.send(json.dumps({'type':'start','prompts':[{'id':0,'text':'ambient','weight':1}],
                    'visual':{'enabled':method!='MRT2','mode':'camera','model':{'V1':'gemini','V2':'gemma','V3':'qwen'}.get(method,'gemma'),'generation':0,'ratio':'0:1','allow_extra_tags':False}}))
                async def consume():
                    async for data in ws:
                        if isinstance(data,str) and json.loads(data).get('type')=='stream_started':ready.set()
                task=asyncio.create_task(consume())
                await asyncio.wait_for(ready.wait(),120);origin=time.perf_counter()+.1
                for step in range(int(options['seconds']/options['interval_seconds'])):
                    due=origin+step*options['interval_seconds'];await asyncio.sleep(max(0,due-time.perf_counter()))
                    if method=='MRT2':continue
                    row=rows[step%3];sequence=step+1;t0=time.perf_counter()
                    await client.post(base+'/h4/events',json=[{'kind':'t0','sequence':sequence,'t0_server_seconds':t0,'scheduled_server_seconds':due,'clock_error_bound_ms':0,'source':'backend_direct_clock'}])
                    reply=await client.post(base+f'/api/visual/frame/{token}?generation=0&sequence={sequence}',content=Path(row['image_path']).read_bytes())
                    if reply.status_code!=202:raise RuntimeError('Backend upload rejected')
                await asyncio.sleep(max(0,origin+options['seconds']-time.perf_counter()));await ws.close();await task
            await asyncio.sleep(1)
            await client.post(base+'/h4/end',json={'trial':name})
