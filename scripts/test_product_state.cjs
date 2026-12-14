/* Native state controls with a minimal document; no browser or fixture rendering. */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const source=fs.readFileSync(path.join(__dirname,'../src/etherglass/web/app.js'),'utf8');
const html=fs.readFileSync(path.join(__dirname,'../src/etherglass/web/index.html'),'utf8');
const ids=new Set([...html.matchAll(/\bid="([^"]+)"/g)].map(match=>match[1]));
const flush=()=>new Promise(resolve=>setImmediate(resolve));
function fixture(id='accepted') {return {capture_id:'owned',analysis_id:id,version:'fixture',name:'owned synthetic',num_samples:4096,original_num_samples:4096,sample_rate:1000000,center_frequency:0,duration:.004096,selection:{start_sample:0,stop_sample:4096,target_center:0,symbol_rate:125000},spectrum:{frequency_hz:[-500000,500000],power_db:[-20,-10]},waterfall:{frequency_hz:[-500000,500000],time_s:[0,.004096],power_db:[[0,1],[1,0]]},classification:{status:'unknown'},warnings:[],provenance:{},diagnostics:{},separation:null};}
function view() {
 const nodes=new Map(),events=new Map(),pending=[],downloads=[];
 let document;
 function element(id='') {return {id,value:'',disabled:false,hidden:false,children:[],dataset:{},attributes:{},handlers:{},textContent:'',className:'',style:{},files:[],classList:{add(){},remove(){},toggle(){}},
   addEventListener(type,fn){(this.handlers[type]??=[]).push(fn);},
   emit(type,event={}) {for(const fn of this.handlers[type]||[])fn({preventDefault(){},target:this,...event});},
   click(){if(!this.disabled)this.emit('click');},setAttribute(k,v){this.attributes[k]=String(v);},getAttribute(k){return this.attributes[k];},
   replaceChildren(...children){this.children=children;},append(...children){this.children.push(...children);},remove(){},
   focus(){document.activeElement=this;for(const fn of events.get('focusin')||[])fn({target:this});},
   showModal(){this.open=true;},close(){this.open=false;},getBoundingClientRect(){return {width:800,height:290,left:0,top:0,right:800,bottom:290};},setPointerCapture(){},releasePointerCapture(){}};}
 const get=id=>{if(!nodes.has(id))nodes.set(id,element(id));return nodes.get(id);};
 const traces=['mixture','target','residual'].map(key=>{const n=element();n.dataset.trace=key;return n;});
 document={getElementById(id){assert.ok(ids.has(id),`Missing actual HTML id: ${id}`);return get(id);},body:element('body'),activeElement:null,hasFocus:()=>true,createElement:tag=>element(tag),addEventListener(type,fn){if(!events.has(type))events.set(type,[]);events.get(type).push(fn);},
 querySelector(sel){if(sel.startsWith('[data-trace='))return traces.find(n=>sel.includes(n.dataset.trace));if(sel==='.instrument')return get('instrument');return get(sel.replace(/^#/,''));},
 querySelectorAll(sel){if(sel==='.trace-button')return traces;if(sel==='#import-form button,#demo-button')return [get('import-submit'),get('demo-button')];return [];}};
 get('method').options=[...html.match(/id="method"[^>]*>([\s\S]*?)<\/select>/)[1].matchAll(/value="([^"]+)"/g)].map(match=>({value:match[1]}));
 get('target-center').value='0';get('symbol-rate').value='125000';get('method').value='hybrid';get('start-ms').value='0';get('stop-ms').value='4.096';document.activeElement=get('separate-button');
 const context=vm.createContext({document,window:{devicePixelRatio:1},ResizeObserver:class{observe(){}},requestAnimationFrame:()=>1,cancelAnimationFrame(){},FormData:class{get(){return "";}delete(){}},URL:{createObjectURL(){downloads.push('created');return 'blob:owned';},revokeObjectURL(){}},setTimeout:fn=>{fn();},console,
 fetch(url,options){return new Promise((resolve,reject)=>pending.push({url,options,resolve,reject}));}});
 vm.runInContext(source.replace(/\ndrawAll\(\);\s*$/,''),context);
 vm.runInContext('drawAll=()=>{};drawSpectrum=()=>{};drawWaterfall=()=>{};drawWaveform=()=>{};drawConstellation=()=>{};',context);
 return {get,traces,pending,downloads,document,dispatch(type,event={}){for(const listener of events.get(type)||[])listener({target:document.body,...event});},eval:code=>vm.runInContext(code,context),receive(a=fixture()){context.incoming=a;vm.runInContext('receive(incoming)',context);},resolve(a=fixture('new')){pending[0].resolve({ok:true,json:async()=>a});}};
}
const cases=[];
const test=(name,fn)=>cases.push([name,fn]);
test('draft input disables export without changing accepted report',async()=>{const v=view();v.receive();assert.equal(v.get('export-button').disabled,false);v.get('target-center').value='1000';v.get('target-center').emit('input');v.get('target-center').emit('change');assert.equal(v.get('export-button').disabled,true);assert.equal(v.eval('state.analysis.selection.target_center'),0);});
test('pending success preserves a newer draft',async()=>{const v=view();v.receive();v.get('separate-form').emit('submit');assert.equal(v.pending.length,1);v.get('target-center').value='1000';v.get('target-center').emit('input');v.get('target-center').emit('change');v.resolve();await flush();assert.equal(v.get('target-center').value,'1000');assert.equal(v.eval('state.analysis.analysis_id'),'new');assert.equal(v.get('export-button').disabled,true);});
test('older error cannot replace newer feedback',async()=>{const v=view();v.receive();v.get('separate-form').emit('submit');v.get('target-center').value='2000';v.get('target-center').emit('input');v.eval('showMessage("Newer input feedback")');v.pending[0].reject(new Error('Older request failed'));await flush();assert.equal(v.get('message').textContent,'Newer input feedback');assert.equal(v.eval('state.busy'),false);assert.equal(v.eval('state.analysis.analysis_id'),'accepted');});
test('double submission sends one request and retains valid result on error',async()=>{const v=view();v.receive();v.get('separate-form').emit('submit');v.get('separate-form').emit('submit');assert.equal(v.pending.length,1);v.pending[0].reject(new Error('owned refusal'));await flush();assert.equal(v.eval('state.busy'),false);assert.equal(v.eval('state.analysis.analysis_id'),'accepted');});
test('owned completion focuses its receipt',async()=>{const v=view();v.receive();v.get('separate-form').emit('submit');v.resolve();await flush();assert.equal(v.document.activeElement,v.get('result-context'));});
test('completion preserves moved focus',async()=>{const v=view();v.receive();v.get('separate-form').emit('submit');v.get('symbol-rate').focus();v.resolve();await flush();assert.equal(v.document.activeElement,v.get('symbol-rate'));});
test('export links carry the accepted result identity',async()=>{const v=view();v.receive();v.get('export-button').click();const links=v.get('export-links').children;assert.equal(links.length,1);assert.match(links[0].href,/expected_analysis_id=accepted/);});
test('numeric draft survives another prior edit',async()=>{const v=view();v.receive();v.get('start-ms').value='1';v.get('start-ms').emit('input');v.get('stop-ms').value='2';v.get('stop-ms').emit('input');v.get('target-center').value='3000';v.get('target-center').emit('input');assert.equal(v.get('start-ms').value,'1');assert.equal(v.get('stop-ms').value,'2');assert.equal(v.eval('state.selection.start'),1000);assert.equal(v.eval('state.selection.stop'),2000);assert.equal(v.get('export-button').disabled,true);});
test('pointer draft disables export until applied',async()=>{const v=view();v.receive();v.eval('state.drag={x1:.4,x2:.6,y1:.2,y2:.7}');v.get('waterfall').emit('pointerup',{pointerId:1});assert.equal(v.get('export-button').disabled,true);assert.ok(v.eval('state.selection.start')>0);});
test('background completion does not take focus',async()=>{const v=view();v.receive();v.document.hasFocus=()=>false;v.get('separate-form').emit('submit');v.resolve();await flush();assert.equal(v.document.activeElement,v.get('separate-button'));});
test('changed server receipt refuses download and retains plots',async()=>{const v=view();v.receive();v.get('export-button').click();v.get('export-links').children[0].emit('click');v.pending[0].resolve({ok:false,status:409,text:async()=>JSON.stringify({detail:'Result changed'})});await flush();assert.equal(v.downloads.length,0);assert.equal(v.eval('state.analysis.analysis_id'),'accepted');assert.equal(v.eval('state.invalidReceipt'),true);assert.equal(v.get('export-button').disabled,true);assert.equal(v.get('message').attributes.role,'alert');});
test('download saves only the accepted receipt',async()=>{const v=view();v.receive();v.get('export-button').click();v.get('export-links').children[0].emit('click');assert.match(v.pending[0].url,/expected_analysis_id=accepted/);v.pending[0].resolve({ok:true,blob:async()=>({})});await flush();assert.equal(v.downloads.length,1);assert.equal(v.eval('state.analysis.analysis_id'),'accepted');assert.equal(v.eval('state.busy'),false);});
test('editing a draft while export is pending prevents saving stale bytes',async()=>{const v=view();v.receive();v.get('export-button').click();v.get('export-links').children[0].emit('click');v.get('target-center').value='4000';v.get('target-center').emit('input');v.pending[0].resolve({ok:true,blob:async()=>({})});await flush();assert.equal(v.downloads.length,0);assert.equal(v.get('export-button').disabled,true);assert.equal(v.get('target-center').value,'4000');});
test('incomplete numeric draft never submits a stale interval',async()=>{const v=view();v.receive();v.get('start-ms').value='';v.get('start-ms').emit('input');v.get('separate-form').emit('submit');await flush();assert.equal(v.pending.length,0);assert.equal(v.eval('state.analysis.analysis_id'),'accepted');assert.equal(v.get('start-ms').value,'');assert.equal(v.get('export-button').disabled,true);});
function lowRate() {const a=fixture('low-rate');a.sample_rate=48000;a.duration=4096/48000;a.selection.symbol_rate=null;return a;}
test('null-prior import crops and resets without a stale prior',async()=>{const v=view();v.receive(lowRate());assert.equal(v.get('symbol-rate').value,'');v.get('start-ms').value='1';v.get('start-ms').emit('input');v.get('stop-ms').value='20';v.get('stop-ms').emit('input');v.get('apply-selection').click();let body=JSON.parse(v.pending[0].options.body);assert.equal(body.symbol_rate,null);assert.equal(body.start_sample,48);assert.equal(body.stop_sample,960);const crop=lowRate();crop.analysis_id='crop';crop.num_samples=912;crop.selection={start_sample:48,stop_sample:960,target_center:0,symbol_rate:null};v.resolve(crop);await flush();v.get('reset-selection').click();body=JSON.parse(v.pending[1].options.body);assert.equal(body.symbol_rate,null);assert.equal(body.stop_sample,4096);});
test('blank prior remains optional for inspection',async()=>{const v=view();v.receive();v.get('symbol-rate').value='';v.get('symbol-rate').emit('input');v.get('apply-selection').click();assert.equal(JSON.parse(v.pending[0].options.body).symbol_rate,null);});
test('reconstruction still refuses an absent prior',async()=>{const v=view();v.receive(lowRate());v.get('separate-form').emit('submit');await flush();assert.equal(v.pending.length,0);assert.equal(v.eval('state.analysis.analysis_id'),'low-rate');});
test('a valid user prior edited during import survives null response',async()=>{const v=view();v.receive();v.get('import-form').emit('submit');assert.equal(v.pending.length,1);v.get('symbol-rate').value='6000';v.get('symbol-rate').emit('input');v.resolve(lowRate());await flush();assert.equal(v.get('symbol-rate').value,'6000');assert.equal(v.get('export-button').disabled,true);v.get('apply-selection').click();assert.equal(JSON.parse(v.pending[1].options.body).symbol_rate,6000);});
test('untouched prior clears even if another draft field changed during import',async()=>{const v=view();v.receive();v.get('import-form').emit('submit');v.get('start-ms').value='1';v.get('start-ms').emit('input');v.resolve(lowRate());await flush();assert.equal(v.get('symbol-rate').value,'');assert.equal(v.get('start-ms').value,'1');assert.equal(v.get('export-button').disabled,true);});
test('first import prior edit adopts untouched full interval',async()=>{const v=view();v.get('stop-ms').value='0';v.get('import-form').emit('submit');v.get('symbol-rate').value='6000';v.get('symbol-rate').emit('input');v.resolve(lowRate());await flush();assert.equal(v.get('symbol-rate').value,'6000');assert.equal(v.get('start-ms').value,'0');assert.equal(v.eval('readDraft().stop_sample'),4096);v.get('apply-selection').click();const body=JSON.parse(v.pending[1].options.body);assert.equal(body.start_sample,0);assert.equal(body.stop_sample,4096);assert.equal(body.symbol_rate,6000);const applied=lowRate();applied.analysis_id='applied';applied.selection.symbol_rate=6000;v.pending[1].resolve({ok:true,json:async()=>applied});await flush();assert.equal(v.get('symbol-rate').value,'6000');assert.equal(v.eval('state.analysis.analysis_id'),'applied');assert.equal(v.get('export-button').disabled,false);});
test('import time edit preserves only edited interval endpoint',async()=>{const v=view();v.receive();v.get('import-form').emit('submit');v.get('start-ms').value='1';v.get('start-ms').emit('input');v.resolve(lowRate());await flush();assert.equal(v.get('start-ms').value,'1');assert.equal(v.get('symbol-rate').value,'');assert.equal(v.eval('readDraft().stop_sample'),4096);assert.equal(v.eval('readDraft().start_sample'),48);});
test('import method edit preserves offered method and adopts other fields',async()=>{const v=view();v.receive();v.get('import-form').emit('submit');v.get('method').value='notch';v.get('method').emit('change');v.resolve(lowRate());await flush();assert.equal(v.get('method').value,'notch');assert.equal(v.get('symbol-rate').value,'');assert.equal(v.eval('readDraft().stop_sample'),4096);assert.equal(v.get('export-button').disabled,true);});
test('import offset edit adopts untouched full interval and null prior',async()=>{const v=view();v.get('stop-ms').value='0';v.get('import-form').emit('submit');v.get('target-center').value='1000';v.get('target-center').emit('input');v.resolve(lowRate());await flush();assert.equal(v.get('target-center').value,'1000');assert.equal(v.eval('readDraft().stop_sample'),4096);assert.equal(v.get('symbol-rate').value,'');});
test('pointer frequency edit preserves only its frequency during response',async()=>{const v=view();v.receive();v.get('import-form').emit('submit');v.eval('state.drag={x1:.505,x2:.505,y1:.2,y2:.2}');v.get('waterfall').emit('pointerup',{pointerId:1});v.resolve(lowRate());await flush();assert.equal(v.get('target-center').value,'5000');assert.equal(v.eval('readDraft().stop_sample'),4096);assert.equal(v.get('symbol-rate').value,'');assert.equal(v.get('export-button').disabled,true);});
test('pointer time draft remains while untouched prior updates',async()=>{const v=view();v.receive();v.get('import-form').emit('submit');v.eval('state.drag={x1:.5,x2:.5,y1:.25,y2:.5}');v.get('waterfall').emit('pointerup',{pointerId:1});const start=v.get('start-ms').value,stop=v.get('stop-ms').value;v.resolve(lowRate());await flush();assert.equal(v.get('start-ms').value,start);assert.equal(v.get('stop-ms').value,stop);assert.equal(v.get('symbol-rate').value,'');assert.equal(v.get('export-button').disabled,true);});
test('background pointer input revokes completion focus ownership',async()=>{const v=view();v.receive();v.get('separate-form').emit('submit');v.document.activeElement=v.document.body;v.dispatch('pointerdown');v.resolve();await flush();assert.equal(v.document.activeElement,v.document.body);});
test('background keyboard input revokes completion focus ownership',async()=>{const v=view();v.receive();v.get('separate-form').emit('submit');v.document.activeElement=v.document.body;v.dispatch('keydown',{key:'PageDown'});v.resolve();await flush();assert.equal(v.document.activeElement,v.document.body);});
test('initiating pointer event does not revoke its own operation',async()=>{const v=view();v.receive();v.dispatch('pointerdown',{target:v.get('separate-button')});v.get('separate-form').emit('submit');v.document.activeElement=v.document.body;v.resolve();await flush();assert.equal(v.document.activeElement,v.get('result-context'));});
test('initiating keyboard event does not revoke its own operation',async()=>{const v=view();v.receive();v.dispatch('keydown',{key:'Enter',target:v.get('separate-button')});v.get('separate-form').emit('submit');v.document.activeElement=v.document.body;v.resolve();await flush();assert.equal(v.document.activeElement,v.get('result-context'));});

function fieldFixture(rate=1e6) {
 const a=fixture();
 a.sample_rate=rate;
 a.selection={start_sample:1301,stop_sample:14637,target_center:0,symbol_rate:null};
 a.original_num_samples=16384;
 a.num_samples=a.selection.stop_sample-a.selection.start_sample;
 a.duration=a.num_samples/rate;
 a.waterfall={frequency_hz:[-rate/2,-rate/4,0,rate/4],time_s:[.000064,a.duration-.000064],
   power_db:[[-200,-200,-200,-200],[-80,-60,-64,-30]],frames_per_row:2,
   units:'dB (input unit²/Hz)',peak_row:1,peak_frames:[null,{
     start_sample:12123,stop_sample:12379,frequency_hz:rate/4,power_db:-30,
   }]};
 return a;
}
test('full plot drags in both directions preserve a crop and center DC',async()=>{
 for(const reverse of [false,true]){
   const v=view(),a=fieldFixture();
   v.receive(a);
   const el=v.get('waterfall');
   const start={pointerId:1,clientX:0,clientY:0},stop={pointerId:1,clientX:800,clientY:262};
   el.emit('pointerdown',reverse?stop:start);
   // A fast gesture may have no pointermove event.
   el.emit('pointerup',reverse?start:stop);
   assert.equal(v.eval('readDraft().start_sample'),1301);
   assert.equal(v.eval('readDraft().stop_sample'),14637);
   assert.equal(v.eval('readDraft().target_center'),0);
   assert.equal(v.get('export-button').disabled,false);
 }
});
test('exact edge clicks keep the previous target with an actionable warning',async()=>{
 const v=view();v.receive(fieldFixture());
 const el=v.get('waterfall'),event={pointerId:1,clientX:800,clientY:131};
 el.emit('pointerdown',event);el.emit('pointerup',event);
 assert.equal(v.eval('readDraft().target_center'),0);
 assert.match(v.get('message').textContent,/strictly inside/);
});
test('peak window uses original samples and leaves a supplied target offset alone',async()=>{
 const v=view(),a=fieldFixture(48000);
 a.selection.target_center=125.12548256;
 v.receive(a);
 assert.equal(v.get('peak-row').value,'1');
 assert.match(v.get('peak-reading').textContent,/strongest.*12 kHz.*12123, 12379/);
 v.get('peak-row').value='0';v.get('peak-row').emit('input');
 assert.equal(v.get('use-peak').disabled,true);
 assert.match(v.get('peak-reading').textContent,/display floor/);
 v.get('peak-row').value='1';v.get('peak-row').emit('input');
 v.get('use-peak').click();
 assert.equal(v.document.activeElement,v.get('apply-selection'));
 assert.equal(v.get('export-button').disabled,true);
 assert.equal(v.pending.length,0);
 v.get('apply-selection').click();
 const body=JSON.parse(v.pending[0].options.body);
 assert.deepEqual([body.start_sample,body.stop_sample,body.target_center],[12123,12379,125.12548256]);
 assert.equal(v.get('use-peak').disabled,true);
});
test('supported extreme rates reopen without manufacturing a draft',async()=>{
 for(const rate of [1e-9,48000,1e15]){
   const v=view(),a=fieldFixture(rate);
   a.selection.target_center=rate/1234;
   v.receive(a);
   assert.equal(v.get('export-button').disabled,false);
   assert.equal(v.eval('readDraft().target_center'),rate/1234);
   v.get('use-peak').click();
   assert.equal(v.eval('readDraft().start_sample'),12123);
   assert.equal(v.eval('readDraft().stop_sample'),12379);
 }
});
test('short or incomplete drafts cannot submit stale samples or offsets',async()=>{
 for(const [id,value] of [['start-ms','14.6'],['target-center',''],['target-center','500000']]){
   const v=view();v.receive(fieldFixture());
   v.get(id).value=value;v.get(id).emit('input');
   v.get('apply-selection').click();await flush();
   assert.equal(v.pending.length,0);
   assert.equal(v.get('message').getAttribute('role'),'alert');
   assert.equal(v.get('export-button').disabled,true);
   assert.equal(v.eval('state.analysis.selection.start_sample'),1301);
 }
});
test('display edges split only the even Nyquist bin and preserve a sparse peak',async()=>{
 const v=view();v.receive(fieldFixture());
 v.eval(`document.createElement = () => ({
   getContext(){return {
     createImageData:(width,height)=>({data:new Uint8ClampedArray(width*height*4)}),
     putImageData:img=>{this.colors=img.data;}
   };}
 })`);
 for(const n of [64,65,256]){
   const {image,crop}=v.eval(`waterfallRaster({power_db:[Array.from({length:${n}},(_,i)=>i===0?-40:-200)]})`);
   assert.equal(image.width,n+(n%2===0?1:0));
   assert.equal(crop,n%2===0?.5:0);
   const rgba=Array.from(image.colors);
   assert.ok(rgba[0]>rgba[4]);
   if(n%2===0)assert.deepEqual(rgba.slice(-4),rgba.slice(0,4));
   else assert.deepEqual(rgba.slice(-4),rgba.slice(4,8));
 }
});
test('first and last reachable pixels include both edges despite fractional layout origins',async()=>{
 for(const a of [fixture(),fieldFixture()]){
  for(const [left,top,width,height] of [[0,0,800,290],[1.5,20.5,800,290],[12.4,30.8,345.3,240.6]]){
   for(const reverse of [true,false]){
    const v=view();v.receive(a);
    const w=v.get('waterfall');
    w.getBoundingClientRect=()=>({left,top,width,height});
    const start={pointerId:1,clientX:Math.ceil(left),clientY:Math.ceil(top)};
    const end={pointerId:1,clientX:Math.ceil(left+width)-1,clientY:Math.ceil(top+height-28)-1};
    v.get('target-center').value='123';v.get('target-center').emit('input');
    w.emit('pointerdown',reverse?end:start);
    w.emit('pointerup',reverse?start:end);
    assert.equal(v.eval('readDraft().target_center'),0);
    assert.equal(v.eval('readDraft().start_sample'),a.selection.start_sample);
    assert.equal(v.eval('readDraft().stop_sample'),a.selection.stop_sample);
    assert.equal(v.get('export-button').disabled,false);
   }
  }
 }
});

function retuned(start=0, stop=2048) {
 const a=fixture('retuned');
 a.num_samples=stop-start;
 a.selection.start_sample=start;a.selection.stop_sample=stop;
 a.provenance.metadata={captures:[
   {'core:sample_start':0,'core:frequency':100000000},
   {'core:sample_start':2048,'core:frequency':200000000},
 ]};
 return a;
}
test('known retunes refuse crossing Apply and Separate before any network request',async()=>{
 for (const action of ['apply','separate']){
   const v=view();v.receive(retuned());
   assert.equal(v.get('segment-controls').hidden,false);
   v.get('stop-ms').value='3.072';v.get('stop-ms').emit('input');
   assert.match(v.get('selection-summary').textContent,/sample 2048/);
   if(action==='apply')v.get('apply-selection').click();
   else v.get('separate-form').emit('submit');
   await flush();
   assert.equal(v.pending.length,0);
   assert.match(v.get('message').textContent,/sample 2048/);
   assert.equal(v.get('export-button').disabled,true);
   assert.equal(v.eval('state.analysis.selection.stop_sample'),2048);
 }
});
test('segment control drafts exactly one segment and reset stays with the displayed segment',async()=>{
 const v=view();v.receive(retuned());
 v.get('segment').value='1';v.get('segment').emit('change');
 assert.equal(v.pending.length,0);assert.equal(v.get('export-button').disabled,true);
 v.get('apply-selection').click();
 let body=JSON.parse(v.pending[0].options.body);
 assert.deepEqual([body.start_sample,body.stop_sample],[2048,4096]);
 v.resolve(retuned(2048,4096));await flush();
 assert.equal(v.get('segment').value,'1');
 for(const [a,start,stop] of [[retuned(80,2000),0,2048],[retuned(3000,4000),2048,4096]]){
  const view2=view();view2.receive(a);
  view2.get('reset-selection').click();
  body=JSON.parse(view2.pending[0].options.body);
  assert.deepEqual([body.start_sample,body.stop_sample],[start,stop]);
 }
});
(async()=>{let failures=0;for(const [name,fn] of cases){try{await fn();console.log('PASS',name);}catch(error){failures++;console.error('FAIL',name,error.message);}}console.log(`${cases.length-failures}/${cases.length} passed`);process.exitCode=failures?1:0;})();
