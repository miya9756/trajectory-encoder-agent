// Execute the actual offline report JavaScript with a minimal deterministic DOM.
// No browser, renderer, network, numerical source arrays or encoder is loaded.
'use strict';
const fs=require('fs'),vm=require('vm'),assert=require('assert'),crypto=require('crypto');
const path=process.argv[2],html=fs.readFileSync(path,'utf8');
const data=html.match(/<script id="evidence" type="application\/json">([\s\S]*?)<\/script>/)[1];
const config=html.match(/<script id="config" type="application\/json">([\s\S]*?)<\/script>/)[1];
const js=html.match(/<script>\s*('use strict';[\s\S]*?)<\/script>/)[1];
class Element{
 constructor(tag){this.tag=tag;this.attrs={};this.dataset={};this.style={};this.listeners={};this.children=[];this.innerHTML='';}
 setAttribute(k,v){this.attrs[k]=String(v);if(k.startsWith('data-'))this.dataset[k.slice(5)]=String(v);}
 append(...items){for(const x of items){this.children.push(x);if(typeof x==='object')x.parentElement=this;}}
 replaceChildren(...items){this.children=[];this.append(...items);}
 addEventListener(name,callback){this.listeners[name]=callback;}
 querySelectorAll(){const result=[];const walk=x=>{if(x.attrs?.['data-method'])result.push(x);for(const y of x.children||[])walk(y);};walk(this);return result;}
 getBoundingClientRect(){return {left:0,top:0,width:1000,height:530};}
}
const nodes={};for(const id of ['evidence','config','dataset','transport','rate','all','references','status','legend','chart','tooltip','points','choices','growmin'])nodes[id]=new Element(id);
nodes.evidence.textContent=data;nodes.config.textContent=config;nodes.dataset.value='growfields';nodes.transport.value='plain';nodes.rate.value='bits';nodes.chart.parentElement=new Element('chart-container');
const document={getElementById:id=>{assert(nodes[id],'Unknown DOM id '+id);return nodes[id];},createElement:tag=>new Element(tag),createElementNS:(_,tag)=>new Element(tag)};
vm.runInNewContext(js,{document,console},{timeout:2000});
const rowCount=id=>(nodes[id].innerHTML.match(/<tr\b/g)||[]).length;
const methodElements=()=>nodes.chart.querySelectorAll('[data-method]');
const markers=()=>methodElements().filter(x=>x.tag==='circle'||x.tag==='polygon');
const stateChecks=[];
function check(name,rows,stars){assert.equal(rowCount('points'),rows,name+' table rows');assert.equal(markers().length,rows,name+' measured markers');assert.equal(markers().filter(x=>x.tag==='polygon').length,stars,name+' shipped stars');assert(!nodes.chart.children.some(x=>Object.values(x.attrs).some(v=>v.includes('NaN'))),name+' has invalid SVG numeric attribute');stateChecks.push(name);}
check('GrowFields plain',65,0);
const zeros=markers().filter(x=>x.dataset.method==='lossless');assert.equal(zeros.length,5);assert(zeros.every(x=>x.attrs.cx==='88'),'Lossless must remain at the real zero-axis location');
nodes.transport.value='compact';nodes.transport.listeners.change();check('GrowFields compact',65,0);
nodes.rate.value='megabytes';nodes.rate.listeners.change();check('GrowFields compact MB',65,0);
nodes.dataset.value='cloth';nodes.dataset.listeners.change();assert.equal(nodes.transport.value,'plain');assert.equal(nodes.transport.disabled,true);check('Cloth plain',60,5);
nodes.references.listeners.click();check('Cloth author cores plus shipped',30,5);
nodes.all.listeners.click();check('Cloth all methods restored',60,5);
const input=nodes.legend.children[0].children[0];input.checked=false;input.listeners.change();check('Cloth method checkbox',55,5);
nodes.all.listeners.click();
const marker=markers()[0];marker.listeners.pointerenter({clientX:200,clientY:200});assert.equal(nodes.tooltip.style.display,'block');assert(nodes.tooltip.innerHTML.includes('Absolute RMS:'));assert(nodes.tooltip.innerHTML.includes('Max / ε:'));marker.listeners.pointerleave();assert.equal(nodes.tooltip.style.display,'none');
marker.listeners.focus({});assert.equal(parseFloat(nodes.tooltip.style.top),Math.max(0,Number(marker.attrs.cy)-18));marker.listeners.blur();
nodes.dataset.value='dt4d';nodes.dataset.listeners.change();check('DeformingThings4D plain',60,5);
assert.equal(rowCount('choices'),60);assert.equal(rowCount('growmin'),10);
const remoteDependencies=[...html.matchAll(/<(?:script|img)[^>]+(?:src)="(https?:[^" ]+)/g)].map(m=>m[1]);assert.deepEqual(remoteDependencies,[]);
console.log(JSON.stringify({status:'pass',report_sha256:crypto.createHash('sha256').update(html).digest('hex'),states:stateChecks,mesh_decision_rows:60,grow_minimum_rows:10,true_zero_lossless_markers:5,network_script_or_image_dependencies:0,dom:'minimal deterministic DOM; actual report JavaScript; not a browser-layout test'}));
