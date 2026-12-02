// Run with node tests/test_obb_editor.js. Exercises GUI handlers without a browser.
const fs = require('fs');
const vm = require('vm');
const assert = require('assert');
const elements = {};
const ctx = new Proxy({}, {get: (o,k) => o[k] || (()=>{}), set: (o,k,v)=>(o[k]=v,true)});
function element(id='') { return {id, style:{}, children:[], classList:{toggle(){}}, clientWidth:1016, clientHeight:1016,
  append(x){this.children.push(x)}, replaceChildren(){this.children=[]}, getContext(){return ctx},
  addEventListener(k,fn){this[k]=fn}, getBoundingClientRect(){return {left:0,top:0,width:1000,height:1000}}, setPointerCapture(){} }; }
const document={getElementById:id=>elements[id] ||= element(id), createElement:()=>element()};
const old = {photo:{width:100,height:100,barcode:[],label:[],parcel:[[0,0,80,0,80,40,0,40]],reviewed:false}};
const data={...old, photo:{...old.photo, parcel:[[20,20,80,20,80,70,20,70]]}};
const store = {'obb-review-old':JSON.stringify(old)};
const localStorage={get length(){return Object.keys(store).length},key:i=>Object.keys(store)[i],getItem:k=>store[k]||null,setItem:(k,v)=>store[k]=v};
const sandbox={document,localStorage,initial:{records:data,urls:{photo:'x'}},revision:'new',structuredClone,devicePixelRatio:1,
 window:{addEventListener(){}},confirm:()=>true,console,setTimeout,Blob,URL,alert:()=>{}};
vm.runInNewContext(fs.readFileSync('src/obb_editor.js','utf8'),sandbox);
elements.list.children[0].onclick();
elements['rotate-right'].onclick();
let saved=JSON.parse(store['obb-review-new']);
assert.notStrictEqual(saved.photo.parcel[0][1],20,'button rotates selected box');
assert.strictEqual(saved.photo.reviewed,false);
elements.undo.onclick();
saved=JSON.parse(store['obb-review-new']);
assert.strictEqual(saved.photo.parcel[0][1],20,'undo restores geometry');
elements.list.children[0].onclick();
const event=(x,y)=>({clientX:x,clientY:y,pointerId:1,preventDefault(){}});
elements.canvas.pointerdown(event(500,172));
elements.canvas.pointermove(event(650,250));
elements.canvas.pointerup();
saved=JSON.parse(store['obb-review-new']);
assert.notStrictEqual(saved.photo.parcel[0][3],saved.photo.parcel[0][1],'dragging the circle rotates box');

assert.strictEqual(elements['old-drafts'].children.length,2,'older matching draft is offered');
elements['old-drafts'].value='obb-review-old';elements['restore-draft'].onclick();
assert(Object.keys(store).some(k=>k.startsWith('obb-review-backup-')),'restore preserves current draft');
elements.list.children[0].onclick();elements['rotate-right'].onclick();
saved=JSON.parse(store['obb-review-new']);
const b=saved.photo.parcel[0];
assert.notStrictEqual(b[3],b[1],'edge-touching box rotates');
assert(b.every((v,i)=>v>=0&&v<=100),'rotation stays in image');
// The draft remains in memory on storage failure, and the warning must not be
// replaced with a misleading success message: the user needs to export it.
localStorage.setItem=(k,v)=>{if(k==='obb-review-new')throw Error('storage full');store[k]=v;};
elements['rotate-right'].onclick();
assert.match(elements.status.textContent,/Could not save locally.*export JSON/i,'rotation reports failed save');
elements['old-drafts'].value='obb-review-old';elements['restore-draft'].onclick();
assert.match(elements.status.textContent,/Could not save restored draft.*export JSON/i,'restored draft reports failed save');
console.log('OBB GUI handlers: rotation, undo, edge handling, draft restore and failed saves passed');
