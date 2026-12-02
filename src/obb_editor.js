/* Rotated rectangles are saved as four clockwise image-pixel corners. */
(() => {
  const $ = id => document.getElementById(id);
  const colors = {barcode:'#27c5ff', label:'#40e57b', parcel:'#ff6161'};
  const classes = Object.keys(colors), names = Object.keys(initial.records);
  const key = 'obb-review-' + revision;
  let records = structuredClone(initial.records), current = 0, selected = null;
  let mode = 'select', drag = null, undo = [], scale = 1;
  try {
    const saved = JSON.parse(localStorage.getItem(key));
    if (saved && names.every(n => saved[n])) records = saved;
  } catch (_) { $('status').textContent = 'Could not restore local draft.'; }
  const canvas = $('canvas'), ctx = canvas.getContext('2d'), img = $('image');
  names.forEach((name, i) => { const o = document.createElement('option'); o.value = i; o.textContent = `${i+1}: ${records[name].review_id || name}`; $('images').append(o); });
  const rec = () => records[names[current]];
  const point = e => { const r = canvas.getBoundingClientRect(); return [(e.clientX-r.left)/r.width*rec().width, (e.clientY-r.top)/r.height*rec().height]; };
  const points = b => [0,2,4,6].map(i => [b[i], b[i+1]]);
  const flatten = ps => ps.flat().map(v => Math.round(v*100)/100);
  function inside(p, b) {
    const ps = points(b); let sign = 0;
    for (let i=0;i<4;i++) { const a=ps[i], c=ps[(i+1)%4], cross=(c[0]-a[0])*(p[1]-a[1])-(c[1]-a[1])*(p[0]-a[0]); if (Math.abs(cross)>1e-6) { if (sign && Math.sign(cross)!==sign) return false; sign=Math.sign(cross); } }
    return true;
  }
  const dist = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1]);
  // Keep the complete rotated rectangle in the image. Move it first, and only
  // shrink it when its rotated size cannot physically fit in the image.
  function fitRotation(b) {
    let ps=points(b), xs=ps.map(p=>p[0]), ys=ps.map(p=>p[1]);
    let w=Math.max(...xs)-Math.min(...xs), h=Math.max(...ys)-Math.min(...ys);
    const factor=Math.min(1,rec().width/w,rec().height/h);
    if(factor<1){const c=[(ps[0][0]+ps[2][0])/2,(ps[0][1]+ps[2][1])/2];ps=ps.map(p=>[c[0]+(p[0]-c[0])*factor,c[1]+(p[1]-c[1])*factor]);}
    xs=ps.map(p=>p[0]);ys=ps.map(p=>p[1]);
    const dx=Math.max(0,-Math.min(...xs))-Math.max(0,Math.max(...xs)-rec().width);
    const dy=Math.max(0,-Math.min(...ys))-Math.max(0,Math.max(...ys)-rec().height);
    // Clamp rounding errors only; the translation above preserves the shape.
    return ps.flatMap(p=>[Math.max(0,Math.min(rec().width,p[0]+dx)),Math.max(0,Math.min(rec().height,p[1]+dy))]);
  }
  function rotated(b, angle) {
    const ps=points(b), c=[(ps[0][0]+ps[2][0])/2,(ps[0][1]+ps[2][1])/2], co=Math.cos(angle), si=Math.sin(angle);
    return fitRotation(ps.flatMap(q=>[c[0]+(q[0]-c[0])*co-(q[1]-c[1])*si,c[1]+(q[0]-c[0])*si+(q[1]-c[1])*co]));
  }
  function rotHandle(b) { const p=points(b), m=[(p[0][0]+p[1][0])/2,(p[0][1]+p[1][1])/2], c=[(p[0][0]+p[2][0])/2,(p[0][1]+p[2][1])/2], d=dist(m,c)||1; return [m[0]+(m[0]-c[0])/d*28/scale,m[1]+(m[1]-c[1])/d*28/scale]; }
  function save() { try { localStorage.setItem(key,JSON.stringify(records)); $('status').textContent='Draft saved in this browser.'; return true; } catch (_) { $('status').textContent='Could not save locally: export JSON now.'; return false; } }
  function snapshot() { undo.push(JSON.stringify(records)); if (undo.length>20) undo.shift(); }
  function markChanged() { rec().reviewed=false; rec().human_review='pending'; $('reviewed').checked=false; }
  function fit() { const stage=$('stage'); scale=Math.min((stage.clientWidth-16)/rec().width,(stage.clientHeight-16)/rec().height); if (!(scale>0)) return; $('frame').style.width=rec().width*scale+'px'; $('frame').style.height=rec().height*scale+'px'; canvas.width=Math.round(rec().width*scale*devicePixelRatio); canvas.height=Math.round(rec().height*scale*devicePixelRatio); render(); }
  function render() {
    ctx.setTransform(canvas.width/rec().width,0,0,canvas.height/rec().height,0,0); ctx.clearRect(0,0,rec().width,rec().height);
    classes.forEach(cls => rec()[cls].forEach((b,i) => {
      let p=points(b); ctx.strokeStyle=colors[cls]; ctx.lineWidth=2/scale; ctx.beginPath(); ctx.moveTo(...p[0]); p.slice(1).forEach(q=>ctx.lineTo(...q)); ctx.closePath(); ctx.stroke();
      ctx.fillStyle=colors[cls]; ctx.font=`bold ${14/scale}px sans-serif`; ctx.fillText(cls,p[0][0],p[0][1]-4/scale);
      if (selected && selected.cls===cls && selected.i===i) { ctx.fillStyle='white'; p.forEach(q=>{ctx.beginPath();ctx.arc(...q,5/scale,0,Math.PI*2);ctx.fill();}); const h=rotHandle(b),m=[(p[0][0]+p[1][0])/2,(p[0][1]+p[1][1])/2];ctx.beginPath();ctx.moveTo(...m);ctx.lineTo(...h);ctx.stroke();ctx.beginPath();ctx.arc(...h,7/scale,0,Math.PI*2);ctx.fill(); }
    }));
    $('list').replaceChildren(); classes.forEach(cls=>rec()[cls].forEach((b,i)=>{const row=document.createElement('div');row.className='row'+(selected&&selected.cls===cls&&selected.i===i?' selected':'');row.textContent=`${cls} ${i+1}`;row.style.color=colors[cls];row.onclick=()=>{selected={cls,i};mode='select';modeButtons();render();};$('list').append(row);}));
  }
  function modeButtons() { $('select').classList.toggle('active',mode==='select'); $('draw').classList.toggle('active',mode==='draw'); }
  function show() { selected=null; drag=null; $('images').value=current; $('name').textContent=names[current]; $('reviewed').checked=rec().reviewed===true; img.onload=fit; img.src=initial.urls[names[current]]; fit(); }
  canvas.addEventListener('pointerdown',e=>{
    e.preventDefault(); const p=point(e); canvas.setPointerCapture(e.pointerId);
    if (mode==='draw') { snapshot(); const cls=$('class').value;rec()[cls].push([p[0],p[1],p[0],p[1],p[0],p[1],p[0],p[1]]);selected={cls,i:rec()[cls].length-1};drag={kind:'draw',start:p};render();return; }
    if (selected) { const b=rec()[selected.cls][selected.i], ps=points(b), h=rotHandle(b); if (dist(p,h)<12/scale) { snapshot();let c=[(ps[0][0]+ps[2][0])/2,(ps[0][1]+ps[2][1])/2];drag={kind:'rotate',start:p,original:b.slice(),center:c};return; } const i=ps.findIndex(q=>dist(p,q)<12/scale); if(i>=0){snapshot();drag={kind:'resize',corner:i,original:b.slice()};return;} }
    let hit=null, smallest=Infinity; for(const cls of classes){for(let i=0;i<rec()[cls].length;i++){const box=rec()[cls][i], ps=points(box), area=dist(ps[0],ps[1])*dist(ps[1],ps[2]); if(area<smallest && inside(p,box)){hit={cls,i};smallest=area;}}} selected=hit; if(hit){snapshot();drag={kind:'move',start:p,original:rec()[hit.cls][hit.i].slice()};}render();
  });
  canvas.addEventListener('pointermove',e=>{
    if(!drag||!selected)return;const p=point(e), b=drag.original, cls=selected.cls;let result;
    if(drag.kind==='draw'){const a=drag.start, x1=Math.min(a[0],p[0]), y1=Math.min(a[1],p[1]), x2=Math.max(a[0],p[0]), y2=Math.max(a[1],p[1]);result=[x1,y1,x2,y1,x2,y2,x1,y2];}
    if(drag.kind==='move'){const dx=p[0]-drag.start[0],dy=p[1]-drag.start[1];result=b.map((v,i)=>v+(i%2?dy:dx));}
    if(drag.kind==='rotate'){const c=drag.center, d=Math.atan2(p[1]-c[1],p[0]-c[0])-Math.atan2(drag.start[1]-c[1],drag.start[0]-c[0]);result=rotated(b,d);}
    if(drag.kind==='resize'){const ps=points(b), i=drag.corner, opposite=ps[(i+2)%4], prev=ps[(i+3)%4], next=ps[(i+1)%4];const ux=(next[0]-ps[i][0])/dist(next,ps[i]),uy=(next[1]-ps[i][1])/dist(next,ps[i]),vx=(prev[0]-ps[i][0])/dist(prev,ps[i]),vy=(prev[1]-ps[i][1])/dist(prev,ps[i]);const dx=p[0]-opposite[0],dy=p[1]-opposite[1], a=dx*ux+dy*uy, d=dx*vx+dy*vy;if(a>=-2/scale||d>=-2/scale)return;const q=[opposite[0]+a*ux+d*vx,opposite[1]+a*uy+d*vy],n=[opposite[0]+d*vx,opposite[1]+d*vy],pr=[opposite[0]+a*ux,opposite[1]+a*uy];ps[i]=q;ps[(i+1)%4]=n;ps[(i+3)%4]=pr;result=flatten(ps);}
    if(result && result.every((v,i)=>Number.isFinite(v)&&v>=0&&v<=(i%2?rec().height:rec().width))){rec()[cls][selected.i]=result;render();}
  });
  function end() {
    if (!drag) return;
    const corners = points(rec()[selected.cls][selected.i]);
    if (dist(corners[0], corners[1]) < 2 || dist(corners[1], corners[2]) < 2) {
      rec()[selected.cls].splice(selected.i, 1);
      selected = null;
    } else {
      markChanged();
      if (drag.kind === 'draw') {
        mode = 'select';
        modeButtons();
      }
    }
    drag = null;
    save();
    render();
  }
  canvas.addEventListener('pointerup',end);canvas.addEventListener('pointercancel',end);
  $('select').onclick=()=>{mode='select';modeButtons();};$('draw').onclick=()=>{mode='draw';modeButtons();};
  function rotateSelected(degrees) {
    if(!selected){$('status').textContent='Select a box first, then use the rotate buttons.';return;}
    snapshot(); const {cls,i}=selected;
    rec()[cls][i]=rotated(rec()[cls][i],degrees*Math.PI/180);
    markChanged();const saved=save();render();
    if(saved) $('status').textContent='Box rotated. Boxes near an edge may move or shrink to stay inside the image.';
  }
  $('rotate-left').onclick=()=>rotateSelected(-5);
  $('rotate-right').onclick=()=>rotateSelected(5);
  $('delete').onclick=()=>{if(!selected)return;snapshot();rec()[selected.cls].splice(selected.i,1);selected=null;markChanged();save();render();};
  $('undo').onclick=()=>{if(!undo.length)return;records=JSON.parse(undo.pop());selected=null;$('reviewed').checked=rec().reviewed===true;save();render();};
  function setReviewed(checked) {
    if (rec().reviewed !== checked) snapshot();
    rec().reviewed = checked;
    rec().human_review = checked ? 'reviewed' : 'pending';
    $('reviewed').checked = checked;
    return save();
  }
  $('reviewed').onchange = () => setReviewed($('reviewed').checked);
  $('prev').onclick=()=>{current=Math.max(0,current-1);show();};$('next').onclick=()=>{current=Math.min(names.length-1,current+1);show();};$('images').onchange=e=>{current=+e.target.value;show();};

  window.addEventListener('keydown', event => {
    if (event.defaultPrevented || event.repeat || event.isComposing || drag ||
        event.metaKey || event.ctrlKey || event.altKey || event.shiftKey ||
        event.target?.closest?.('select, textarea, input:not([type="checkbox"]), [contenteditable]')) return;

    const reviewAndAdvance = event.key.toLowerCase() === 'r';
    if (!reviewAndAdvance && event.key !== 'ArrowRight') return;
    event.preventDefault();

    // Stay on the current image if its review could not be saved.
    if (reviewAndAdvance && !setReviewed(true)) return;
    $('next').click();
  });
  $('export').onclick=()=>{const blob=new Blob([JSON.stringify(records,null,2)+'\n'],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='annotations.obb.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
  // Imported corners must describe a real rectangle within the same image.
  function validBox(b,w,h) {
    if(!Array.isArray(b)||![4,8].includes(b.length)||!b.every(Number.isFinite)) return false;
    if(b.length===4) return b[0]>=0&&b[1]>=0&&b[2]<=w&&b[3]<=h&&b[0]<b[2]&&b[1]<b[3];
    if(!b.every((v,i)=>v>=0&&v<=(i%2?h:w))) return false;
    const p=points(b), u=[p[1][0]-p[0][0],p[1][1]-p[0][1]], v=[p[3][0]-p[0][0],p[3][1]-p[0][1]];
    const lu=Math.hypot(...u),lv=Math.hypot(...v);
    return lu>=1&&lv>=1&&Math.abs(u[0]*v[0]+u[1]*v[1])<=0.01*lu*lv&&Math.hypot(p[2][0]-(p[1][0]+p[3][0]-p[0][0]),p[2][1]-(p[1][1]+p[3][1]-p[0][1]))<=1;
  }
  function matchingDraft(data) {
    return data && Object.keys(data).length===names.length && names.every(n=>data[n]&&data[n].width===initial.records[n].width&&data[n].height===initial.records[n].height&&classes.every(c=>Array.isArray(data[n][c])&&data[n][c].every(b=>b.length===8&&validBox(b,data[n].width,data[n].height))));
  }
  function listOldDrafts() {
    const select=$('old-drafts'); select.replaceChildren();
    const prompt=document.createElement('option');prompt.value='';prompt.textContent='Choose a draft';select.append(prompt);
    try { for(let i=0;i<localStorage.length;i++) {
      const oldKey=localStorage.key(i); if(!oldKey||!oldKey.startsWith('obb-review-')||oldKey===key)continue;
      try {if(matchingDraft(JSON.parse(localStorage.getItem(oldKey)))){const option=document.createElement('option');option.value=oldKey;option.textContent=oldKey.replace('obb-review-','');select.append(option);}}catch(_){}
    }} catch (_) { $('status').textContent='Could not read saved browser drafts.'; }
  }
  $('restore-draft').onclick=()=>{
    const oldKey=$('old-drafts').value;
    if(!oldKey){$('status').textContent='Choose an earlier browser draft first.';return;}
    try {
      const old=JSON.parse(localStorage.getItem(oldKey));if(!matchingDraft(old))throw Error('Draft does not match these images');
      if(!confirm('Restore this older draft? It will replace the boxes currently shown. A backup of the current draft will be kept in this browser.'))return;
      // Never overwrite either draft without first retaining the current state.
      localStorage.setItem('obb-review-backup-'+Date.now(),JSON.stringify(records));
      snapshot(); records=old;const saved=save();show();listOldDrafts();
      $('status').textContent=saved?'Earlier draft restored. Current boxes were saved as a backup.':'Could not save restored draft locally: export JSON now.';
    } catch(err){$('status').textContent='Could not restore draft: '+err.message;}
  };
  $('import').onchange=async e=>{try{let data=JSON.parse(await e.target.files[0].text()); if(Object.keys(data).length!==names.length || !names.every(n=>data[n]&&data[n].width===initial.records[n].width&&data[n].height===initial.records[n].height&&classes.every(c=>Array.isArray(data[n][c])&&data[n][c].every(b=>validBox(b,data[n].width,data[n].height)))))throw Error('Images, dimensions or rectangle coordinates do not match'); const legacy=names.some(n=>classes.some(c=>data[n][c].some(b=>b.length===4))); for (const n of names) { let converted=legacy; for(const c of classes) data[n][c]=data[n][c].map(b=>{if(b.length===8)return b;converted=true;return [b[0],b[1],b[2],b[1],b[2],b[3],b[0],b[3]];}); if(converted){data[n].reviewed=false;data[n].human_review='pending';} } snapshot();records=data;save();show();}catch(err){alert('Import failed: '+err.message);}e.target.value='';};
  window.addEventListener('resize',fit);listOldDrafts();show();
})();
