import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs/promises';
import { createServer } from 'node:http';
import os from 'node:os';
import { resolve, join, extname, sep } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import test from 'node:test';

async function until(fn, label, timeout = 8000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    try { const result = await fn(); if (result) return result; } catch { /* not ready */ }
    await sleep(100);
  }
  throw new Error('Timed out: ' + label);
}

function installTauriFixture() {
  const q = new URLSearchParams(location.search);
  const x = window.fixture = {
    present: q.get('present') === '1',
    fail: q.get('fail') === '1',
    engine: q.get('engine') !== '0',
    statusCalls: 0, pathsCalls: 0, starts: 0,
  };
  const listeners = new Map(), callbacks = new Map();
  let next = 0;
  window.__TAURI_INTERNALS__ = {
    transformCallback(fn) { callbacks.set(++next, fn); return next; },
    async invoke(cmd, args) {
      switch (cmd) {
        case 'plugin:event|listen': listeners.set(args.event, args.handler); return args.handler;
        case 'plugin:event|unlisten': return;
        case 'get_default_paths':
          x.pathsCalls++;
          return {project_root:'fixture',model_root:'fixture-models',work_dir:'fixture-work',image_path:'fixture.png',engine_path:'fixture.exe'};
        case 'get_platform_info':
          return {os:'windows',arch:'x64',gpu_summary:'test',recommended_backend:'Local',disk_free_bytes:100,disk_total_bytes:200};
        case 'models_status':
          x.statusCalls++;
          return {root:'fixture-models',total_bytes:10,present_bytes:x.present?(x.engine?10:5):0,
            ready:x.present && x.engine,engine_available:x.engine,components:[
              {id:'core_video',label:'Fixture video',required:true,size_bytes:5,present_bytes:x.present&&x.engine?5:0,files_done:x.present&&x.engine?1:0,files_total:1,ready:x.present&&x.engine},
              {id:'audio',label:'Fixture audio',required:true,size_bytes:5,present_bytes:x.present?5:0,files_done:x.present?1:0,files_total:1,ready:x.present},
            ]};
        case 'start_backend':
          x.starts++;
          if (x.fail) { x.fail=false; throw new Error('Fixture engine failed to start'); }
          return {running:true,endpoint:location.origin,pid:0};
        case 'get_default_poster': return [];
        case 'moss_list_voices': return {ready:false,voices:[],default_voice:''};
        case 'get_backend_state': return {running:false,endpoint:location.origin};
        default: return null;
      }
    },
  };
  // All backend requests stay inside this isolated fixture. Never touch the
  // live installed app on port 18894, even though the production UI references it.
  const nativeFetch = window.fetch.bind(window);
  window.fetch = (input, init) => {
    const url = new URL(typeof input === 'string' ? input : input.url, location.href);
    if (url.pathname.startsWith('/api/avatar-live/')) return Promise.resolve(new Response(null,{status:503}));
    return nativeFetch(input,init);
  };
  x.complete = () => {
    x.present = true;
    const handler = callbacks.get(listeners.get('models:finished'));
    if (!handler) throw new Error('Model listener not registered');
    handler({event:'models:finished',payload:{ok:true}});
  };
}

test('desktop does not start early, starts once when model setup ends, and can retry a startup error', async () => {
  const dist = resolve('dist');
  await fs.access(join(dist,'index.html'));
  const contentType = {'.html':'text/html','.js':'text/javascript','.css':'text/css','.png':'image/png','.svg':'image/svg+xml'};
  const server = createServer(async (req, res) => {
    const p = resolve(dist, '.' + new URL(req.url, 'http://localhost').pathname);
    const filepath = p === dist ? join(dist,'index.html') : p;
    if (!filepath.startsWith(dist + sep)) return res.writeHead(403).end();
    try { res.writeHead(200, {'Content-Type':contentType[extname(filepath)] || 'application/octet-stream'}).end(await fs.readFile(filepath)); }
    catch { res.end(); }
  });
  await new Promise(r => server.listen(0,'127.0.0.1',r));
  const origin = 'http://127.0.0.1:' + server.address().port;
  const profile = await fs.mkdtemp(join(os.tmpdir(),'LocAvatarStartupBrowser-'));
  const edge = process.env.LOCAVATAR_TEST_EDGE || join(process.env['ProgramFiles(x86)'] || 'C:\\Program Files (x86)','Microsoft','Edge','Application','msedge.exe');
  const child = spawn(edge,['--headless=new','--disable-gpu','--disable-background-networking','--no-first-run','--no-default-browser-check','--remote-debugging-address=127.0.0.1','--remote-debugging-port=0','--user-data-dir='+profile,'about:blank'],{stdio:'ignore',windowsHide:true});
  let error; child.on('error', e => {error=e;});
  let ws;
  try {
    const port = await until(async () => (await fs.readFile(join(profile,'DevToolsActivePort'),'utf8')).split(/\r?\n/)[0], 'isolated Edge port');
    if (error) throw error;
    const page = await until(async () => (await (await fetch('http://127.0.0.1:'+port+'/json/list')).json()).find(p => p.type === 'page'), 'Edge page');
    ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((r,j) => {ws.addEventListener('open',r,{once:true});ws.addEventListener('error',j,{once:true});});
    let call = 0;
    function cdp(method,params = {}) {
      return new Promise((r,j) => {
        const id=++call;
        const timer=setTimeout(()=>{ ws.removeEventListener('message',read); j(new Error('CDP '+method)); },6000);
        function read(event) {const m=JSON.parse(event.data); if(m.id!==id)return; clearTimeout(timer); ws.removeEventListener('message',read); m.error?j(new Error(m.error.message)):r(m.result);}
        ws.addEventListener('message',read); ws.send(JSON.stringify({id,method,params}));
      });
    }
    async function value(expression) {
      const v = await cdp('Runtime.evaluate',{expression,returnByValue:true});
      if (v.exceptionDetails) throw new Error(v.exceptionDetails.text);
      return v.result.value;
    }
    await cdp('Page.enable');
    await cdp('Page.addScriptToEvaluateOnNewDocument',{source:'('+installTauriFixture.toString()+')()'});
    await cdp('Page.navigate',{url:origin+'/?present=0'});
    await until(() => value('window.fixture?.statusCalls && window.fixture?.pathsCalls'), 'missing-model state');
    await sleep(300);
    assert.equal(await value('fixture.starts'),0,'must not start before downloading required models');
    await value('fixture.complete()');
    await until(() => value('fixture.starts===1'), 'one start after completion');
    await value('fixture.complete()');
    await sleep(300);
    assert.equal(await value('fixture.starts'),1,'repeated model events must not spawn a second engine');
    await cdp('Page.navigate',{url:origin+'/?present=1&fail=1'});
    await until(() => value('window.fixture?.present && window.fixture.starts===1 && document.querySelector("[data-engine-retry]") !== null'), 'retry after a failed cold start');
    await value('document.querySelector("[data-engine-retry]").click()');
    await until(() => value('fixture.starts===2'), 'explicit retry');
    await sleep(300);
    assert.equal(await value('fixture.starts'),2,'manual retry must not loop');
    await cdp('Page.navigate',{url:origin+'/?present=1&engine=0'});
    await until(() => value('window.fixture?.engine === false && window.fixture.starts === 1'), 'speech starts without a video engine or video model');
    assert.equal(await value('document.querySelector(".startup-gate") === null'),true,'missing unusable video weights must not block speech');
  } finally {
    ws?.close();
    child.kill();
    server.close();
    await fs.rm(profile,{force:true,recursive:true,maxRetries:8,retryDelay:200});
  }
});
