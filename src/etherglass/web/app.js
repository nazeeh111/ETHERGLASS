"use strict";

/* All plotted values come from the local analysis API. There are no fixture traces. */
const $ = (id) => document.getElementById(id);
const state = { analysis: null, trace: "mixture", selection: null, drag: null, busy: false, acceptedDraft: null, draftRevision: 0, operationRevision: 0, feedbackRevision: 0, focusRevision: 0, traceRevision: 0, fieldRevisions: {start_sample:0,stop_sample:0,target_center:0,symbol_rate:0,method:0}, operation: null, invalidReceipt: false };
const palette = {ink:"#252c2b",muted:"#5c6259",grid:"#dfdfd4",indigo:"#474b97",teal:"#198a8e",copper:"#a4472a",cream:"#f9f8f3"};

function text(id, value) { $(id).textContent = value == null ? "—" : String(value); }
function finite(value, fallback=0) { const n=Number(value);return Number.isFinite(n)?n:fallback; }
function fmt(value, digits=2) { const n=Number(value);if(!Number.isFinite(n))return "—";return n.toLocaleString(undefined,{maximumFractionDigits:digits}); }
function unit(value, suffix="Hz") { const n=Number(value);if(!Number.isFinite(n))return "—";const a=Math.abs(n);return a>=1e9?`${fmt(n/1e9,3)} G${suffix}`:a>=1e6?`${fmt(n/1e6,3)} M${suffix}`:a>=1e3?`${fmt(n/1e3,2)} k${suffix}`:`${fmt(n,2)} ${suffix}`; }
function compact(value) { const n=Number(value);return Math.abs(n)>=1000?fmt(n/1000,1)+"k":fmt(n,1); }
function showMessage(message, kind="") {const el=$("message");el.textContent=message;el.className="message"+(kind?" "+kind:"");el.hidden=!message;el.setAttribute("role",kind==="error"?"alert":"status");state.feedbackRevision++;}
function inputNumber(id) {const raw=$(id).value.trim();return raw===""?NaN:Number(raw);}
function optionalPrior() {return $("symbol-rate").value.trim()===""?null:Number($("symbol-rate").value);}
function readDraft() {const rate=state.analysis?.sample_rate||1;return {start_sample:Math.round(inputNumber("start-ms")*rate/1000),stop_sample:Math.round(inputNumber("stop-ms")*rate/1000),target_center:inputNumber("target-center"),symbol_rate:optionalPrior(),method:$("method").value};}
function isDraft() {if(!state.analysis||!state.acceptedDraft)return false;const current=readDraft();return Object.keys(current).some(key=>!Object.is(current[key],state.acceptedDraft[key]));}
function syncDraftSelection() {const d=readDraft();state.selection=[d.start_sample,d.stop_sample,d.target_center].every(Number.isFinite)?{start:d.start_sample,stop:d.stop_sample,center:d.target_center}:null;}
function updateControls() {$("separate-button").disabled=state.busy||!state.analysis;$("apply-selection").disabled=state.busy||!state.analysis;$("reset-selection").disabled=state.busy||!state.analysis;$("export-button").disabled=state.busy||!state.analysis||isDraft()||state.invalidReceipt;}
function renderResultContext() {const a=state.analysis,el=$("result-context");el.hidden=!a;if(!a){updateControls();return;}const sel=a.selection||{};const method=a.separation?.method?String(a.separation.method).toUpperCase():"INSPECTION";const prior=sel.symbol_rate==null?"no symbol-rate prior":unit(sel.symbol_rate,"baud");let line=`Analyzed ${fmt(sel.start_sample/a.sample_rate*1000,3)}–${fmt(sel.stop_sample/a.sample_rate*1000,3)} ms · ${method} · offset ${unit(sel.target_center)} · ${prior}.`;if(state.invalidReceipt)line+=" This server result changed or expired. Apply or separate again before export.";else if(state.busy)line+=" Calculation running; the previous result is retained.";else if(isDraft())line+=" Draft changed. Apply or separate before export.";else line+=" Export uses this completed analysis.";el.textContent=line;updateControls();}
function setBusy(busy, message) {state.busy=busy;showPeakRow();document.body.setAttribute("aria-busy",String(busy));document.querySelectorAll("#import-form button,#demo-button").forEach(el=>el.disabled=busy);if(message)showMessage(message,busy?"loading":"");renderResultContext();}
async function responseError(res) {const raw=await res.text();let detail;try{detail=JSON.parse(raw);}catch{detail={detail:raw};}return new Error((typeof detail.detail==="string"?detail.detail:JSON.stringify(detail.detail||detail))||`Request failed (${res.status})`);}
async function request(url, options={}) {const res=await fetch(url,options);if(!res.ok)throw await responseError(res);return res.json();}
async function run(action, message) {if(state.busy)return;const operation={id:++state.operationRevision,draftRevision:state.draftRevision,requestDraft:readDraft(),focusRevision:state.focusRevision,focusOwner:document.activeElement,traceRevision:state.traceRevision,fieldRevisions:{...state.fieldRevisions},received:false};state.operation=operation;setBusy(true,message);operation.feedbackRevision=state.feedbackRevision;let succeeded=false;try{await action(operation);succeeded=true;if(state.operation?.id===operation.id&&state.feedbackRevision===operation.feedbackRevision)showMessage("");}catch(error){if(state.operation?.id===operation.id&&state.feedbackRevision===operation.feedbackRevision)showMessage(error.message||"Analysis failed. Check your recording and metadata.","error");}finally{if(state.operation?.id===operation.id){state.operation=null;setBusy(false);if(succeeded&&operation.received&&!isDraft()&&state.focusRevision===operation.focusRevision&&document.hasFocus()&&(document.activeElement===operation.focusOwner||document.activeElement===document.body))$("result-context").focus();}}}
function reviseDraft(fields) {state.draftRevision++;for(const key of fields)state.fieldRevisions[key]++;syncDraftSelection();renderResultContext();if(state.analysis)showMessage(isDraft()?"Draft controls changed. Apply or separate to update the analysis before export.":"");selectionSummary();drawSpectrum();drawWaterfall();}
function editDraft(event) {const field={"start-ms":"start_sample","stop-ms":"stop_sample","target-center":"target_center","symbol-rate":"symbol_rate",method:"method"}[event?.target?.id];reviseDraft(field?[field]:[]);}

document.addEventListener("focusin",()=>{state.focusRevision++;},true);
// Capture precedes the initiating click/submit; only later input revokes its snapshot.
for(const type of ["pointerdown","keydown"])document.addEventListener(type,()=>{state.focusRevision++;},true);

function dimensions(id) {const canvas=$(id),rect=canvas.getBoundingClientRect(),dpr=Math.min(window.devicePixelRatio||1,2);const w=Math.max(1,rect.width),h=Math.max(1,rect.height);if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}const ctx=canvas.getContext("2d");ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);ctx.lineWidth=1;ctx.font="12px 'SFMono-Regular',Consolas,monospace";return {canvas,ctx,w,h};}
function range(values, fallback=[0,1]) {if(!values?.length)return fallback;let lo=Infinity,hi=-Infinity;for(const v of values){if(Number.isFinite(v)){lo=Math.min(lo,v);hi=Math.max(hi,v);}}if(!Number.isFinite(lo))return fallback;if(lo===hi){lo-=.5;hi+=.5;}return [lo,hi];}
function grid(ctx,w,h,{left=56,right=12,top=12,bottom=28,xRange=[0,1],yRange=[-1,1],xFormat=compact,yFormat=v=>fmt(v,0),vertical=5,horizontal=3}={}) {const box={x:left,y:top,w:Math.max(1,w-left-right),h:Math.max(1,h-top-bottom)};ctx.lineWidth=.6;ctx.strokeStyle=palette.grid;ctx.fillStyle=palette.muted;for(let i=0;i<=vertical;i++){const x=box.x+box.w*i/vertical;ctx.beginPath();ctx.moveTo(x,box.y);ctx.lineTo(x,box.y+box.h);ctx.stroke();ctx.textAlign=i===0?"left":i===vertical?"right":"center";ctx.fillText(xFormat(xRange[0]+(xRange[1]-xRange[0])*i/vertical),x,box.y+box.h+14);}for(let i=0;i<=horizontal;i++){const y=box.y+box.h*i/horizontal;ctx.beginPath();ctx.moveTo(box.x,y);ctx.lineTo(box.x+box.w,y);ctx.stroke();ctx.textAlign="right";ctx.fillText(yFormat(yRange[1]-(yRange[1]-yRange[0])*i/horizontal),box.x-7,y+2);}return box;}
function line(ctx,xs,ys,box,xRange,yRange,color,width=1.3,fill=false) {if(!xs?.length||!ys?.length)return;const px=v=>box.x+(v-xRange[0])/(xRange[1]-xRange[0])*box.w,py=v=>box.y+box.h-(v-yRange[0])/(yRange[1]-yRange[0])*box.h;ctx.save();ctx.beginPath();ctx.rect(box.x,box.y,box.w,box.h);ctx.clip();ctx.beginPath();let started=false;for(let i=0;i<Math.min(xs.length,ys.length);i++){if(!Number.isFinite(xs[i])||!Number.isFinite(ys[i])){started=false;continue;}if(!started){ctx.moveTo(px(xs[i]),py(ys[i]));started=true;}else ctx.lineTo(px(xs[i]),py(ys[i]));}ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();if(fill){ctx.lineTo(px(xs[xs.length-1]),box.y+box.h);ctx.lineTo(px(xs[0]),box.y+box.h);ctx.closePath();const grad=ctx.createLinearGradient(0,box.y,0,box.y+box.h);grad.addColorStop(0,color+"20");grad.addColorStop(1,color+"00");ctx.fillStyle=grad;ctx.fill();}ctx.restore();}
function component() {const a=state.analysis;if(!a)return null;if(state.trace==="mixture")return a;const components=a.separation?.components||[];return components.find(c=>c.name?.toLowerCase().includes(state.trace))||components[state.trace==="target"?0:1]||a;}

function drawSpectrum() {const {ctx,w,h}=dimensions("spectrum"),a=state.analysis;const s=a?.spectrum;const xs=s?.frequency_hz||[],ys=s?.power_db||[];const xr=waterfallBounds().fr,yr=range(ys,[-80,0]);yr[0]=Math.floor((yr[0]-3)/10)*10;yr[1]=Math.ceil((yr[1]+3)/10)*10;const box=grid(ctx,w,h,{xRange:xr,yRange:yr,vertical:w<400?2:6,horizontal:3,xFormat:v=>compact(v)});if(!a)return;line(ctx,xs,ys,box,xr,yr,palette.indigo,1.2,true);const c=component();if(c&&c!==a&&c.spectrum){line(ctx,c.spectrum.frequency_hz,c.spectrum.power_db,box,xr,yr,state.trace==="target"?palette.teal:palette.copper,1.1);}if(state.selection){const cx=box.x+(state.selection.center-xr[0])/(xr[1]-xr[0])*box.w;if(cx>=box.x&&cx<=box.x+box.w){ctx.strokeStyle=palette.copper;ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(cx,box.y);ctx.lineTo(cx,box.y+box.h);ctx.stroke();ctx.setLineDash([]);}}}
function waterfallColor(value) {const stops=[[0,[18,36,47]],[.24,[23,64,81]],[.48,[39,120,140]],[.68,[136,154,124]],[.84,[215,141,77]],[1,[249,232,171]]];let s=0;const t=Math.max(0,Math.min(1,value));while(s<stops.length-2&&t>stops[s+1][0])s++;const p=(t-stops[s][0])/(stops[s+1][0]-stops[s][0]);return stops[s][1].map((v,i)=>Math.round(v+(stops[s+1][1][i]-v)*p));}
function waterfallBounds() {
  const a = state.analysis, rate = a?.sample_rate || 1;
  const first = a?.selection?.start_sample ?? 0;
  const end = a?.selection?.stop_sample ?? a?.num_samples ?? 1;
  return {fr:[-rate/2, rate/2], tr:[first/rate, end/rate]};
}

// Reuse the measured raster while the user moves the selection or row cursor.
const rasters = new WeakMap();
function waterfallRaster(data) {
  if (rasters.has(data)) return rasters.get(data);
  const rows = data.power_db, cols = rows[0].length;
  const all = rows.flat().filter(Number.isFinite).sort((a,b)=>a-b);
  const lo = all[Math.floor(all.length * .04)];
  const upper = all[Math.floor(all.length * .995)];
  const hi = upper > lo + 1 ? upper : Math.max(lo + 1, all.at(-1));
  // Even FFTs place Nyquist at the left edge. Split that periodic bin across
  // the two edges so DC is exactly centered. Odd FFTs need no adjustment.
  const crop = cols % 2 === 0 ? .5 : 0;
  const image = document.createElement("canvas");
  image.width = cols + 2*crop;
  image.height = rows.length;
  const ctx = image.getContext("2d");
  const pixels = ctx.createImageData(image.width, image.height);
  for (let y=0; y<rows.length; y++) {
    for (let x=0; x<image.width; x++) {
      const color = waterfallColor((rows[y][x % cols] - lo)/(hi - lo));
      pixels.data.set([...color, 255], (y*image.width + x)*4);
    }
  }
  ctx.putImageData(pixels,0,0);
  const raster = {image, crop, cols};
  rasters.set(data, raster);
  return raster;
}

function drawWaterfall() {
  const {ctx,w,h} = dimensions("waterfall"), a = state.analysis, data = a?.waterfall;
  if (!data?.power_db?.[0]?.length) {
    ctx.fillStyle="#172c35"; ctx.fillRect(0,0,w,h);
    return;
  }
  const {image,crop,cols} = waterfallRaster(data);
  const bottom = 28, plotH = h-bottom;
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(image,crop,0,cols,image.height,0,0,w,plotH);
  ctx.imageSmoothingEnabled = true;
  ctx.fillStyle="#142a34"; ctx.fillRect(0,plotH,w,bottom);
  const {fr,tr} = waterfallBounds();
  ctx.fillStyle="#b0c5c5";
  ctx.font="12px 'SFMono-Regular',Consolas,monospace";
  for (let i=0,n=w<400?3:6; i<=n; i++) {
    const x = w*i/n;
    ctx.textAlign = i===0?"left":i===n?"right":"center";
    ctx.fillText(compact(fr[0]+(fr[1]-fr[0])*i/n),Math.max(4,Math.min(w-4,x)),h-8);
    ctx.strokeStyle="#d9efed1a"; ctx.lineWidth=.5;
    ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,plotH); ctx.stroke();
  }
  for (let i=0; i<=3; i++) {
    const y=plotH*i/3;
    const label=fmt((tr[0]+(tr[1]-tr[0])*i/3)*1000,2)+" ms";
    ctx.fillStyle="#0c2337dc";
    ctx.fillRect(3,Math.max(3,Math.min(plotH-20,y-1)),ctx.measureText(label).width+8,18);
    ctx.fillStyle="#e3efed"; ctx.textAlign="left";
    ctx.fillText(label,6,Math.max(16,Math.min(plotH-5,y+12)));
  }
  if (data.peak_frames && !state.drag) {
    const y = (Number($("peak-row").value) + .5) * plotH / image.height;
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ffffff";
    ctx.beginPath(); ctx.moveTo(w-22,y); ctx.lineTo(w-8,y); ctx.stroke();
  }
  const sel = state.drag || state.selection;
  if (!sel) return;
  const origin = a.selection.start_sample, length = a.selection.stop_sample-origin;
  const x1 = state.drag ? sel.x1*w : 0, x2 = state.drag ? sel.x2*w : w;
  const clamp = y => Math.max(0,Math.min(1,y))*plotH;
  const y1 = clamp(state.drag ? sel.y1 : (sel.start-origin)/length);
  const y2 = clamp(state.drag ? sel.y2 : (sel.stop-origin)/length);
  ctx.fillStyle="#f6dfb618";
  ctx.fillRect(Math.min(x1,x2),Math.min(y1,y2),Math.abs(x2-x1),Math.max(1,Math.abs(y2-y1)));
  ctx.strokeStyle="#f0c594"; ctx.lineWidth=1; ctx.setLineDash([4,3]);
  ctx.strokeRect(Math.min(x1,x2)+.5,Math.min(y1,y2)+.5,Math.max(1,Math.abs(x2-x1))-1,Math.max(1,Math.abs(y2-y1))-1);
  ctx.setLineDash([]);
  if (!state.drag) {
    const cx=(sel.center-fr[0])/(fr[1]-fr[0])*w;
    ctx.strokeStyle="#f0c594aa";
    ctx.beginPath(); ctx.moveTo(cx,0); ctx.lineTo(cx,plotH); ctx.stroke();
  }
}

function showPeakRow() {
  const data = state.analysis?.waterfall;
  $("peak-review").hidden = !data?.peak_frames;
  if (!data?.peak_frames) return;
  const index = Number($("peak-row").value), peak = data.peak_frames[index];
  const title = `Row ${index+1} of ${data.peak_frames.length}`;
  const short = peak && peak.stop_sample - peak.start_sample < 64;
  const detail = peak
    ? `${unit(peak.frequency_hz)} · ${fmt(peak.power_db,2)} ${data.units} · samples [${peak.start_sample}, ${peak.stop_sample})`
    : "No peak above the −200 dB display floor.";
  text("peak-reading", `${title}${index===data.peak_row?" · strongest":""} · ${detail}${short?" · Select at least 64 samples.":""}`);
  $("peak-row").setAttribute("aria-valuetext", `${title}. ${detail}`);
  $("use-peak").disabled = !peak || short || state.busy;
}

function resetPeakRow(data) {
  $("peak-row").max = String((data?.peak_frames?.length || 1)-1);
  $("peak-row").value = String(data?.peak_row ?? 0);
  if (data?.peak_frames) {
    const count = data.frames_per_row;
    text("peak-note", `Mixture · ${count} overlapping Hann window${count===1?"":"s"} per row. ` +
      (count===1 ? "Each row shows one spectrum." : "Each bin shows its maximum. Peaks in a row can occur at different times.") +
      " Using a window changes only the draft interval.");
  }
  showPeakRow();
}

$("peak-row").addEventListener("input",()=>{showPeakRow();drawWaterfall();});
$("use-peak").addEventListener("click",()=>{
  const peak = state.analysis?.waterfall?.peak_frames?.[Number($("peak-row").value)];
  if (state.busy || !peak || peak.stop_sample - peak.start_sample < 64) return;
  setDraftInterval(peak.start_sample, peak.stop_sample);
  reviseDraft(["start_sample","stop_sample"]);
  $("apply-selection").focus();
});
function drawWaveform() {const {ctx,w,h}=dimensions("waveform"),c=component(),wave=c?.waveform;if(wave)text("waveform-time-caption",`TIME / ms · FIRST ${fmt(wave.displayed_samples||wave.i?.length||0,0)} SAMPLES`);const xs=(wave?.time_s||[]).map(x=>x*1000),i=wave?.i||[],q=wave?.q||[];const xr=range(xs,[0,1]),amp=Math.max(...range([...i,...q],[-1,1]).map(Math.abs),.00001)*1.08,yr=[-amp,amp];const box=grid(ctx,w,h,{xRange:xr,yRange:yr,vertical:w<400?2:5,horizontal:2,left:56,right:12,top:12,bottom:28,xFormat:v=>fmt(v,2),yFormat:v=>fmt(v,2)});line(ctx,xs,i,box,xr,yr,palette.indigo,1);line(ctx,xs,q,box,xr,yr,palette.teal,.9);}
function drawConstellation() {const {ctx,w,h}=dimensions("constellation"),c=component(),points=c?.constellation;const is=points?.i||[],qs=points?.q||[],amp=Math.max(...range([...is,...qs],[-1,1]).map(Math.abs),.00001)*1.08;const size=Math.min(w-84,h-56),box={x:(w-size)/2+8,y:10,w:size,h:size};ctx.strokeStyle=palette.grid;ctx.lineWidth=.7;ctx.fillStyle=palette.muted;ctx.font="12px 'SFMono-Regular',Consolas,monospace";for(let i=0;i<=4;i++){const p=i/4;ctx.beginPath();ctx.moveTo(box.x+p*size,box.y);ctx.lineTo(box.x+p*size,box.y+size);ctx.moveTo(box.x,box.y+p*size);ctx.lineTo(box.x+size,box.y+p*size);ctx.stroke();if(i%2===0){ctx.textAlign="center";ctx.fillText(fmt(-amp+2*amp*p,1),box.x+p*size,box.y+size+17);ctx.textAlign="right";ctx.fillText(fmt(amp-2*amp*p,1),box.x-5,box.y+p*size+2);}}ctx.fillStyle=palette.muted;ctx.textAlign="right";ctx.fillText("I",box.x+size+20,box.y+size/2+2);ctx.fillText("Q",box.x+size/2+2,box.y+size+34);if(!c)return;ctx.save();ctx.beginPath();ctx.rect(box.x,box.y,size,size);ctx.clip();ctx.fillStyle=state.trace==="target"?"#198a8e66":state.trace==="residual"?"#a4472a55":"#474b9755";for(let j=0;j<Math.min(is.length,qs.length);j++){ctx.beginPath();ctx.arc(box.x+(is[j]+amp)/(2*amp)*size,box.y+size-(qs[j]+amp)/(2*amp)*size,1.15,0,Math.PI*2);ctx.fill();}ctx.restore();}
function drawAll() {drawSpectrum();drawWaterfall();drawWaveform();drawConstellation();}

function renderProvenance(a) {const p=a.provenance||{},rows=[["Source",p.source||p.generator||a.name||"Imported capture"],["Sample rate",unit(a.sample_rate)],["RF center",unit(a.center_frequency)],["Encoding",p.datatype||p.encoding||"complex I/Q"],["Samples",fmt(a.num_samples,0)],["License",p.license||"User-supplied / verify rights"]];const hash=a.source_sha256||p.sha256||p.source_sha256;if(hash)rows.push(["SHA-256",hash.slice(0,18)+"…"]);if(p.seed!=null)rows.push(["Seed",p.seed]);$("provenance").replaceChildren(...rows.flatMap(([k,v])=>{const dt=document.createElement("dt"),dd=document.createElement("dd");dt.textContent=k;dd.textContent=typeof v==="object"?JSON.stringify(v):String(v);if(k==="SHA-256")dd.title=hash;return [dt,dd];}));}
function renderClassification(a) {const c=a.classification||{},confidence=Number(c.confidence),status=String(c.status||"unknown").toLowerCase(),known=["known","supported","accepted"].includes(status);text("classification-badge",known?"SUPPORTED":status==="unobserved"?"UNOBSERVED":"ABSTAIN / UNKNOWN");$("classification-badge").className="badge "+(known?"badge-known":"badge-unknown");text("classification-label",c.label||"Unknown signal");text("classification-confidence",Number.isFinite(confidence)?fmt(confidence*100,1)+"%":"—");$("confidence-fill").style.width=Number.isFinite(confidence)?Math.max(0,Math.min(100,confidence*100))+"%":"0";text("classification-reason",c.reason||"Insufficient evidence for a supported waveform family. A forced classification would overstate what this recording establishes.");}
function renderSelectedClassification() {
  const labels={mixture:"ORIGINAL MIXTURE",target:"RECOVERED TARGET",residual:"UNASSIGNED RESIDUAL"};
  text("classification-source",labels[state.trace]||"NO OBSERVATION");
  if(state.trace==="residual") {
    renderClassification({classification:{label:"Unassigned residual",status:"unknown",reason:"Includes interference, noise and reconstruction error. It is not an independently identified transmitter."}});
  } else { renderClassification(component()||{}); }
}
function renderDiagnostics(a) {const separation=a.separation,el=$("diagnostics"),diag=separation?.diagnostics||a.diagnostics||{};text("method-label",separation?String(separation.method||$("method").value).toUpperCase():"DSP OBSERVATION");el.className="";el.replaceChildren();const dl=document.createElement("dl");dl.className="diagnostic-table";for(const [key,value] of Object.entries(diag)){if(value==null||typeof value==="object")continue;const dt=document.createElement("dt"),dd=document.createElement("dd");dt.textContent=key.replaceAll("_"," ");dd.textContent=typeof value==="number"?fmt(value,4):String(value);dl.append(dt,dd);}if(!dl.children.length){const dt=document.createElement("dt"),dd=document.createElement("dd");dt.textContent="Components";dd.textContent=String(separation?.components?.length||0);dl.append(dt,dd);}el.append(dl);if(separation?.uncertainty){const u=separation.uncertainty;const block=document.createElement("div");block.className="uncertainty-note";const title=document.createElement("strong");title.textContent="ENSEMBLE UNCERTAINTY / "+String(u.status||"unavailable").toUpperCase();block.append(title);const details=document.createElement("p");details.textContent=Number.isFinite(u.relative_disagreement_rms)?`Three-seed relative disagreement: ${fmt(u.relative_disagreement_rms*100,2)}%. `:"";if(Number.isFinite(u.waveform_error_rms_upper))details.textContent+=`Synthetic-domain ${fmt(u.nominal_coverage*100,0)}% marginal RMS error bound: ${fmt(u.waveform_error_rms_upper,4)} input units. `;details.textContent+=u.reason||"";block.append(details);el.append(block);}const limits=separation?.limitations||["Input diagnostics describe the samples. They do not identify a transmitter or establish channel parameters."];if(limits.length){const ul=document.createElement("ul");ul.className="limitation-list";for(const limit of limits){const li=document.createElement("li");li.textContent=String(limit);ul.append(li);}el.append(ul);}}
function renderRegions(a) {const regions=a.regions||[];text("region-count",regions.length+" DETECTED");const el=$("regions");el.replaceChildren();if(!regions.length){const p=document.createElement("p");p.textContent="No occupied region exceeds the detector's threshold.";el.append(p);return;}regions.slice(0,12).forEach((r,index)=>{const item=document.createElement("div");item.className="region-item";const label=document.createElement("span");label.textContent="REGION "+String(index+1).padStart(2,"0");const bounds=document.createElement("strong");bounds.style.fontWeight="400";bounds.textContent=unit(r.frequency_low_hz)+" → "+unit(r.frequency_high_hz);item.append(label,bounds);if(Number.isFinite(r.power_db)){const power=document.createElement("small");power.textContent=fmt(r.power_db,1)+" dB";item.append(power);}el.append(item);});}
function tuningSegments(a) {
  const entries = a.provenance?.metadata?.captures;
  const size = a.original_num_samples || a.num_samples;
  if (!entries?.length) return [{start:0, stop:size}];
  return entries.map((item,i)=>({
    start:item["core:sample_start"],
    stop:entries[i+1]?.["core:sample_start"] ?? size,
    frequency:item["core:frequency"],
  }));
}

function showSegments(a) {
  const parts = tuningSegments(a);
  $("segment-controls").hidden = parts.length < 2;
  text("reset-selection", parts.length > 1 ? "Reset segment" : "Reset selection");
  $("segment").replaceChildren(...parts.map(({start,stop,frequency},i)=>{
    const option = document.createElement("option");
    option.value = String(i);
    option.textContent = `[${start}, ${stop})` + (Number.isFinite(frequency) ? " · " + unit(frequency) : "");
    option.disabled = stop - start < 64;
    return option;
  }));
}

function crossingMessage(end) {
  return `Tuning changes at sample ${end}. End the selection there or choose a single segment.`;
}

$("segment").addEventListener("change",event=>{
  if (!state.analysis || event.target.value==="") return;
  const part = tuningSegments(state.analysis)[Number(event.target.value)];
  setDraftInterval(part.start,part.stop);
  reviseDraft(["start_sample","stop_sample"]);
});

function setDraftInterval(start,stop) {
  $("start-ms").value = String(start*1000/state.analysis.sample_rate);
  $("stop-ms").value = String(stop*1000/state.analysis.sample_rate);
}
function selectionSummary() {
  const s = state.selection;
  if (!state.analysis) return;
  const parts = tuningSegments(state.analysis);
  const index = parts.findIndex(p=>s && p.start <= s.start && s.start < p.stop);
  const crossing = index >= 0 && s.stop > parts[index].stop;
  $("segment").value = index < 0 || crossing ? "" : String(index);
  if (crossing) {
    text("selection-summary", crossingMessage(parts[index].stop));
    return;
  }
  text("selection-summary", s
    ? `${isDraft()?"DRAFT · ":""}samples [${s.start}, ${s.stop}) · target ${unit(s.center)}`
    : "Complete the interval and target offset.");
}
function receive(a,{operation=null}={}) {
  if(operation&&state.operation?.id!==operation.id)return false;
  if(!a||!a.capture_id||!a.analysis_id||!a.spectrum)throw new Error("The server returned an incomplete analysis.");
  const previousTrace=state.trace,requested=operation?.requestDraft||readDraft(),sel=a.selection||{};
  const preserve=key=>operation&&state.fieldRevisions[key]!==operation.fieldRevisions[key];
  const accepted={start_sample:finite(sel.start_sample),stop_sample:finite(sel.stop_sample,a.num_samples),target_center:finite(sel.target_center),symbol_rate:sel.symbol_rate==null?null:Number(sel.symbol_rate),method:a.separation?.method||requested.method};
  state.analysis=a;state.drag=null;showSegments(a);resetPeakRow(a.waterfall);state.invalidReceipt=false;state.acceptedDraft=accepted;
  state.trace=operation&&state.traceRevision!==operation.traceRevision?previousTrace:"mixture";
  if(state.trace!=="mixture"&&!a.separation?.components?.length)state.trace="mixture";
  if(!preserve("start_sample"))$("start-ms").value=String(accepted.start_sample*1000/a.sample_rate);
  if(!preserve("stop_sample"))$("stop-ms").value=String(accepted.stop_sample*1000/a.sample_rate);
  if(!preserve("target_center"))$("target-center").value=String(accepted.target_center);
  if(!preserve("symbol_rate"))$("symbol-rate").value=accepted.symbol_rate==null?"":String(accepted.symbol_rate);
  if(!preserve("method")&&a.separation?.method&&Array.from($("method").options||[]).some(option=>option.value===a.separation.method))$("method").value=a.separation.method;
  state.selection={start:accepted.start_sample,stop:accepted.stop_sample,center:accepted.target_center};syncDraftSelection();
  text("capture-name",a.name||a.capture_id);$("capture-name").title=a.name||a.capture_id;$("capture-dot").classList.add("ready");
  text("capture-stats",`${fmt(a.num_samples,0)} SAMPLES / ${unit(a.sample_rate)} / ${fmt(a.duration*1000,3)} ms`);
  ["spectrum-empty","waterfall-empty","waveform-empty","constellation-empty"].forEach(id=>$(id).hidden=true);
  ["start-ms","stop-ms"].forEach(id=>$(id).disabled=false);
  document.querySelectorAll(".trace-button").forEach(b=>{const active=b.dataset.trace===state.trace;b.classList.toggle("active",active);b.setAttribute("aria-pressed",String(active));b.disabled=b.dataset.trace!=="mixture"&&!a.separation?.components?.length;});
  const warnings=a.warnings||[];$("warnings").hidden=!warnings.length;$("warnings").replaceChildren(...warnings.map(w=>{const p=document.createElement("p");p.textContent=String(w);return p;}));
  text("power-caption",a.spectrum.units||"SPECTRAL POWER / dB");renderProvenance(a);renderSelectedClassification();renderDiagnostics(a);renderRegions(a);selectionSummary();renderResultContext();drawAll();
  if(operation)operation.received=true;return true;
}

$("demo-button").addEventListener("click",()=>run(async operation=>{const a=await request("/api/demo");receive(a,{operation});},"Loading the reference recording and calculating its signal views…"));
$("data-file").addEventListener("change",()=>text("file-name",$("data-file").files[0]?.name||"Choose I/Q data"));
$("import-form").addEventListener("submit",event=>{event.preventDefault();run(async operation=>{const form=new FormData($("import-form"));for(const key of ["sample_rate","center_frequency"]){if(!form.get(key))form.delete(key);}if(!$("meta-file").files.length)form.delete("meta_file");receive(await request("/api/import",{method:"POST",body:form}),{operation});},"Reading samples, validating metadata, and estimating occupied regions…");});
function submitSelection({reset=false, separate=false}={}) {
  if (!state.analysis) return;
  const message = separate ? "Reconstructing the selected interval…" :
    reset ? "Restoring the recorded segment…" : "Recalculating views for the selected interval…";
  run(async operation=>{
    const a = state.analysis, size = a.original_num_samples || a.num_samples;
    const {method, ...draft} = readDraft();
    const parts = tuningSegments(a);
    if (reset) {
      const part = parts.find(p=>p.start<=a.selection.start_sample && a.selection.start_sample<p.stop);
      draft.start_sample = part.start;
      draft.stop_sample = part.stop;
    }
    const {start_sample:start, stop_sample:stop, target_center:center, symbol_rate:prior} = draft;
    if (!Number.isFinite(start) || !Number.isFinite(stop) || start < 0 || stop > size || stop-start < 64) {
      throw new Error("Choose at least 64 consecutive samples inside the recording. Stop is exclusive.");
    }
    const boundary = parts.find(p=>start < p.stop && p.stop < stop);
    if (boundary) throw new Error(crossingMessage(boundary.stop));
    if (!Number.isFinite(center) || Math.abs(center) >= a.sample_rate/2) {
      throw new Error("Enter a target offset strictly inside the frequency edges.");
    }
    if (separate && prior === null) {
      throw new Error("Enter the target symbol rate before reconstruction.");
    }
    if (prior !== null && (!Number.isFinite(prior) || prior <= 0 || prior > a.sample_rate/2)) {
      throw new Error("Choose a positive symbol rate no greater than half the sample rate.");
    }
    const body = {capture_id:a.capture_id, ...draft, ...(separate ? {method} : {inspect_only:true})};
    const response = await request("/api/analyze", {
      method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)
    });
    if (!receive(response,{operation}) || !separate) return;
    const target = document.querySelector('[data-trace="target"]');
    if (!target.disabled && state.traceRevision===operation.traceRevision && !isDraft()) target.click();
  }, message);
}
$("separate-form").addEventListener("submit",event=>{event.preventDefault();submitSelection({separate:true});});
$("reset-selection").addEventListener("click",()=>submitSelection({reset:true}));
$("apply-selection").addEventListener("click",()=>submitSelection());
document.querySelectorAll(".trace-button").forEach(button=>button.addEventListener("click",()=>{state.trace=button.dataset.trace;state.traceRevision++;document.querySelectorAll(".trace-button").forEach(b=>{const active=b===button;b.classList.toggle("active",active);b.setAttribute("aria-pressed",String(active));});drawSpectrum();drawWaveform();drawConstellation();renderSelectedClassification();}));
for(const id of ["target-center","symbol-rate","start-ms","stop-ms"])$(id).addEventListener("input",editDraft);
$("method").addEventListener("change",editDraft);
function dragPoint(event) {
  const rect = $("waterfall").getBoundingClientRect();
  // The last hittable CSS pixel lies inside the exclusive right/bottom
  // edge. Snap just the two edge pixels, including fractional origins.
  function fraction(position, size) {
    if (position <= 1) return 0;
    if (position >= size - 1) return 1;
    return position / size;
  }
  return {
    x:fraction(event.clientX - rect.left, rect.width),
    y:fraction(event.clientY - rect.top, rect.height - 28),
  };
}
$("waterfall").addEventListener("pointerdown",event=>{if(!state.analysis||state.busy)return;const p=dragPoint(event);state.drag={x1:p.x,y1:p.y,x2:p.x,y2:p.y};$("waterfall").setPointerCapture(event.pointerId);drawWaterfall();});
$("waterfall").addEventListener("pointermove",event=>{if(!state.drag)return;const p=dragPoint(event);state.drag.x2=p.x;state.drag.y2=p.y;drawWaterfall();});
$("waterfall").addEventListener("pointerup",event=>{
  if (!state.drag) return;
  const d = state.drag, a = state.analysis;
  if (Number.isFinite(event.clientX) && Number.isFinite(event.clientY)) {
    const end = dragPoint(event);
    d.x2 = end.x; d.y2 = end.y;
  }
  state.drag = null;
  $("waterfall").releasePointerCapture(event.pointerId);
  const {fr} = waterfallBounds();
  const center = fr[0] + (d.x1+d.x2)/2 * (fr[1]-fr[0]);
  if (Math.abs(center) >= a.sample_rate/2) {
    drawWaterfall();
    showMessage("Choose an offset strictly inside the frequency edges.","error");
    return;
  }
  $("target-center").value = String(center);
  const fields = ["target_center"];
  if (Math.abs(d.y2-d.y1) >= .01) {
    const {start_sample,stop_sample} = a.selection;
    const edge = y => start_sample+Math.round(y*(stop_sample-start_sample));
    setDraftInterval(edge(Math.min(d.y1,d.y2)),edge(Math.max(d.y1,d.y2)));
    fields.push("start_sample","stop_sample");
  }
  reviseDraft(fields);
});
$("waterfall").addEventListener("pointercancel",()=>{state.drag=null;drawWaterfall();});
$("export-button").addEventListener("click",()=>{const a=state.analysis;if(!a||state.busy||isDraft()||state.invalidReceipt)return;const links=$("export-links");links.replaceChildren();text("export-context",$("result-context").textContent);const components=[{key:"mixture",label:"Selected mixture"}];if(a.separation?.components?.length)components.push({key:"target",label:"Target estimate"},{key:"residual",label:"Unassigned residual"});components.forEach(({key,label})=>{const link=document.createElement("a");link.className="export-link";link.href=`/api/export/${encodeURIComponent(a.capture_id)}?component=${key}&expected_analysis_id=${encodeURIComponent(a.analysis_id)}`;link.setAttribute("download","");const title=document.createElement("span");title.textContent=label;const suffix=document.createElement("span");suffix.textContent="SigMF + report ↓";link.append(title,suffix);link.addEventListener("click",event=>{event.preventDefault();$("export-dialog").close();run(async operation=>{const response=await fetch(link.href);if(!response.ok){if((response.status===409||response.status===404)&&state.analysis?.analysis_id===a.analysis_id)state.invalidReceipt=true;throw await responseError(response);}const blob=await response.blob();if(state.operation?.id!==operation.id||state.draftRevision!==operation.draftRevision)return;const url=URL.createObjectURL(blob),download=document.createElement("a");download.href=url;download.download=`etherglass-${key}-${a.analysis_id.slice(0,8)}.zip`;document.body.append(download);download.click();download.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);},"Preparing samples and the report for the completed analysis…");});links.append(link);});$("export-dialog").showModal();});
$("close-export").addEventListener("click",()=>$("export-dialog").close());
$("export-dialog").addEventListener("click",event=>{if(event.target===$("export-dialog")){const r=$("export-dialog").getBoundingClientRect();if(event.clientX<r.left||event.clientX>r.right||event.clientY<r.top||event.clientY>r.bottom)$("export-dialog").close();}});
let resizeFrame;new ResizeObserver(()=>{cancelAnimationFrame(resizeFrame);resizeFrame=requestAnimationFrame(drawAll);}).observe(document.querySelector(".instrument"));
drawAll();
