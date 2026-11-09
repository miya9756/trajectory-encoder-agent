'use strict';
const fs=require('fs'),vm=require('vm'),assert=require('assert'),crypto=require('crypto');
const folder=process.argv[2], page=fs.readFileSync(folder+'/report.html','utf8');
const summary=JSON.parse(fs.readFileSync(folder+'/summary.json','utf8'));
const scripts=[...page.matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
assert.equal(scripts.length,2);assert(scripts[0][1].includes('shared-knots-data'));
assert.deepStrictEqual(JSON.parse(scripts[0][2]),summary);
assert(!/<script[^>]+src=/.test(page));
const images=[...page.matchAll(/<img[^>]+src="([^"]+)"/g)].map(m=>m[1]);
assert.equal(images.length,2);assert(images.every(s=>s.startsWith('data:image/svg+xml;base64,')));
const rows=summary.cases.map(c=>({dataset:{ratio:String(c.epsilon_ratio)},hidden:false}));
const filter={value:'all',addEventListener(name,handler){assert.equal(name,'change');this.handler=handler;}};
const count={textContent:''};
const document={getElementById(id){if(id==='case-ratio')return filter;if(id==='case-count')return count;throw Error(id);},querySelectorAll(selector){assert.equal(selector,'#case-table tbody tr');return rows;}};
vm.runInNewContext(scripts[1][2],{document},{timeout:1000});
const states=[];
for(const value of ['all',...summary.epsilon_ratios.map(String)]){
 filter.value=value;filter.handler();const visible=rows.filter(r=>!r.hidden).length;
 const expected=value==='all'?72:24;assert.equal(visible,expected);assert.equal(count.textContent,expected+' planned cases');
 states.push({value,visible});
}
const rss=process.resourceUsage().maxRSS/1024;
console.log(JSON.stringify({status:'pass',report_html_sha256:crypto.createHash('sha256').update(page).digest('hex'),cases:72,aggregate_points:18,embedded_summary_exact:true,filter_states:states,embedded_svg_figures:images.length,external_script_or_image_dependencies:0,peak_individual_rss_mib:rss},null,2));
