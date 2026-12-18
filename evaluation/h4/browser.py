"""Isolated Playwright driver; no model imports, no Gemini calls by itself."""
import asyncio
import json
import os
import importlib.metadata
from pathlib import Path
from .common import config,absolute,atomic


async def check(c):
    from playwright.async_api import async_playwright
    os.environ['PLAYWRIGHT_BROWSERS_PATH']=str(absolute(c['browser_path']))
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True,args=['--no-sandbox','--autoplay-policy=no-user-gesture-required'])
        page=await browser.new_page()
        await page.goto('about:blank')
        result={'chromium':browser.version,'headless':True,'AudioContext':await page.evaluate('typeof AudioContext'),
            'physical_audio_output_measured':False,'scope':'Availability; real AudioWorklet is checked in Browser Pilot'}
        await browser.close();return result


async def run(c,phase,output):
    from playwright.async_api import async_playwright
    os.environ['PLAYWRIGHT_BROWSERS_PATH']=str(absolute(c['browser_path']))
    errors=[];console=[]
    async with async_playwright() as p:
        browser=await p.chromium.launch(headless=True,args=['--no-sandbox','--autoplay-policy=no-user-gesture-required'])
        page=await browser.new_page(viewport={'width':1440,'height':1000})
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('console',lambda msg:console.append(msg.text) if msg.type=='error' else None)
        await page.goto('http://'+c['server']['host']+':'+str(c['server']['port']),wait_until='networkidle')
        await page.wait_for_function('window.__h4?.ready',timeout=30000)
        await page.select_option('#h4-phase',phase)
        await page.click('#h4-start')
        timeout=(c[phase]['seconds']+150)*c[phase]['repeats']*1000
        await page.wait_for_function('window.__h4.done || window.__h4.error',timeout=timeout)
        status=await page.evaluate('({done:__h4.done,error:__h4.error,method:__h4.method})')
        await page.screenshot(path=str(Path(output)/('browser_'+phase+'.png')),full_page=True)
        await browser.close()
        atomic(Path(output)/('browser_'+phase+'.json'),{'status':status,'page_errors':errors,'console_errors':console,'headless':True,'chromium_version':browser.version,
            'playwright_version':importlib.metadata.version('playwright'),'launch_flags':['--no-sandbox','--autoplay-policy=no-user-gesture-required'],
            'physical_audio_output_measured':False})
        if status['error'] or not status['done']:raise RuntimeError('Browser benchmark failed: '+str(status['error']))


if __name__=='__main__':
    import sys
    c=config()
    if sys.argv[1]=='check':print(json.dumps(asyncio.run(check(c))))
    else:asyncio.run(run(c,sys.argv[1],sys.argv[2]))
