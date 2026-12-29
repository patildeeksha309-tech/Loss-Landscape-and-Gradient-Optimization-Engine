'use strict';
const E=CropEngine,$=id=>document.getElementById(id),names=Object.keys(E.settings),colors=['#64748b','#e28b39','#3981be','#168959'];
const data=E.dataset(CROP_SOURCES);let states=[],best=null,surface=null,sampleIndex=0,predIndex=0,running=false;
const fmt=n=>n.toFixed(4);
function photo(source){const img=document.createElement('img');img.src=source.url;img.alt=source.crop+' — '+(source.y?'diseased':'healthy')+' (AI-generated illustration)';return img;}
const order=[0,2,4,6,8,10,12,14,1,3,5,7,9,11,13,15];
function sampleCards(){const container=$('samples');container.replaceChildren();for(let i=0;i<8;i++){
 const source=data.all[order[(sampleIndex+i)%order.length]],a=document.createElement('article'),info=document.createElement('div'),name=document.createElement('span'),label=document.createElement('span');
 a.className='sample';info.className='sample-info';name.className='crop-name';name.textContent=source.crop;label.textContent=source.y?'Diseased':'Healthy';label.className='state-tag '+(source.y?'diseased':'healthy');
 info.append(name,label);a.append(photo(source),info);container.append(a);
}}
function hero(){const el=$('heroImage');el.replaceChildren(...[0,6,8,3,5,14].map(i=>photo(data.all[i])));}
function canvas(id){let node=$(id),ratio=window.devicePixelRatio||1,w=node.clientWidth,h=node.clientHeight;node.width=Math.max(1,w*ratio);node.height=Math.max(1,h*ratio);let c=node.getContext('2d');c.scale(ratio,ratio);return {c,w,h};}
function empty(id){let {c,w,h}=canvas(id);c.fillStyle='#8b9b91';c.font='13px system-ui';c.textAlign='center';c.fillText('Training in progress…',w/2,h/2);}
function plot(id,key){
 let {c,w,h}=canvas(id);let l=48,r=15,t=15,b=37,ww=w-l-r,hh=h-t-b;let points=states.flatMap(s=>s[key]);if(!points.length){empty(id);return;}
 const max=Math.max(...points)*1.12||1,min=0,num=Math.max(1,...states.map(s=>s[key].length-1));
 c.font='11px system-ui';c.lineWidth=1;c.textAlign='right';
 for(let i=0;i<=4;i++){let y=t+hh-i*hh/4;c.strokeStyle='#e6ede8';c.beginPath();c.moveTo(l,y);c.lineTo(w-r,y);c.stroke();c.fillStyle='#6b7a72';c.fillText((max*i/4).toFixed(max<.15?3:2),l-7,y+4);}
 c.textAlign='center';for(let i=0;i<=4;i++){let x=l+i*ww/4;c.fillStyle='#6b7a72';c.fillText(String(Math.round(1+i*num/4)),x,h-18);}c.fillText('Epoch',l+ww/2,h-3);
 states.forEach((s,i)=>{if(!s[key].length)return;c.strokeStyle=colors[i];c.lineWidth=2.4;c.beginPath();s[key].forEach((v,j)=>{let x=l+j*ww/num,y=t+hh-(v-min)/(max-min)*hh;j?c.lineTo(x,y):c.moveTo(x,y)});c.stroke();});
}
function bars(){let {c,w,h}=canvas('accuracyChart');let l=44,r=12,t=17,b=38,ww=w-l-r,hh=h-t-b; c.font='11px system-ui';c.textAlign='right';
 for(let i=0;i<=4;i++){let y=t+hh-i*hh/4;c.strokeStyle='#e6ede8';c.beginPath();c.moveTo(l,y);c.lineTo(w-r,y);c.stroke();c.fillStyle='#6b7a72';c.fillText(i*25+'%',l-6,y+4);}
 let gap=ww/4;states.forEach((s,i)=>{if(!s.test)return;let x=l+gap*(i+.5),height=hh*s.test.accuracy/100;c.fillStyle=colors[i];c.fillRect(x-gap*.24,t+hh-height,gap*.48,height);c.textAlign='center';c.fillStyle='#334b3e';c.fillText(s.test.accuracy.toFixed(1)+'%',x,t+hh-height-6);c.fillText(s.name,x,h-17);});
}
function renderCharts(){plot('lossChart','loss');plot('gradientChart','grad');plot('valChart','val');bars();}
function colorAt(t){t=Math.max(0,Math.min(1,t));const a=t<.5?[59,54,127]:[80,169,140],b=t<.5?[80,169,140]:[246,207,90],u=t<.5?t*2:(t-.5)*2;return 'rgb('+a.map((v,i)=>Math.round(v+(b[i]-v)*u)).join(',')+')';}
function drawSurface(){
 if(!surface){empty('surface');return;}const {c,w,h}=canvas('surface'),n=surface.length,mn=Math.min(...surface.flat()),mx=Math.max(...surface.flat()),span=Math.max(mx-mn,1e-9),angle=Number($('rotate').value)*Math.PI/180;
 const L=Math.min(w*.27,h*.55),cx=w*.50,cy=h*.70;
 function p(x,y,z){let a=x*Math.cos(angle)-y*Math.sin(angle),b=x*Math.sin(angle)+y*Math.cos(angle);return [cx+a*L,cy+b*L*.36-(z-mn)/span*h*.43,b];}
 function poly(pts,fill,stroke){c.beginPath();pts.forEach((pt,i)=>i?c.lineTo(pt[0],pt[1]):c.moveTo(pt[0],pt[1]));c.closePath();c.fillStyle=fill;c.fill();c.strokeStyle=stroke;c.lineWidth=.6;c.stroke();}
 let step=2/(n-1),cells=[];poly([p(-1,-1,mn),p(-1,1,mn),p(1,1,mn),p(1,-1,mn)],'#f0f4f0','#b7c8bc');
 for(let j=0;j<n-1;j++)for(let i=0;i<n-1;i++){let x=-1+i*step,y=-1+j*step,z=[surface[j][i],surface[j][i+1],surface[j+1][i+1],surface[j+1][i]];let pts=[p(x,y,z[0]),p(x+step,y,z[1]),p(x+step,y+step,z[2]),p(x,y+step,z[3])];cells.push({pts,depth:pts.reduce((s,v)=>s+v[2],0)/4,z:z.reduce((s,v)=>s+v,0)/4});}
 cells.sort((a,b)=>a.depth-b.depth);for(let item of cells)poly(item.pts,colorAt((item.z-mn)/span),'#ffffff30');
 let center=p(0,0,surface[(n-1)/2][(n-1)/2]);c.beginPath();c.arc(center[0],center[1],5,0,2*Math.PI);c.fillStyle='#fff';c.fill();c.strokeStyle='#153d32';c.lineWidth=2;c.stroke();
 c.font='12px system-ui';c.fillStyle='#405a4e';c.textAlign='center';c.fillText('Weight direction α / β: −1 to +1',w/2,h-9);c.textAlign='left';c.fillText('Loss: '+mn.toFixed(3)+' – '+mx.toFixed(3),12,20);
}
function table(){const t=$('results');t.replaceChildren();for(let s of states){if(!s.test)continue;let tr=document.createElement('tr');if(s===best)tr.className='best';let cols=[s.name+(s===best?' ★':''),E.settings[s.name],fmt(s.loss.at(-1)),fmt(s.val.at(-1)),fmt(s.test.loss),s.test.accuracy.toFixed(2)+'%'];for(let val of cols){let td=document.createElement('td');td.textContent=val;tr.append(td);}t.append(tr);}}
function displayPrediction(item,url,actualText){
 const p=E.forward(best.w,item),is=p>=.5;
 $('predictionImage').src=url; $('predLabel').textContent=is?'Diseased crop':'Healthy crop';$('predLabel').className=is?'diseased':'healthy';
 $('prob').textContent='Model disease score: '+(p*100).toFixed(1)+'%';
 $('actual').textContent=actualText===null?'Uploaded image · actual class unknown. Experimental output only.':actualText+' · '+((is?1:0)===item.y?'Correct':'Incorrect');
}
function predict(label=null){
 if(!best)return;let item;
 for(let i=0;i<data.testOriginals.length;i++){item=data.testOriginals[predIndex++%data.testOriginals.length];if(label===null||label===item.y)break;}
 $('uploadImage').value='';$('uploadNote').textContent='The demonstration model is not validated for real plant disease diagnosis.';
 displayPrediction(item,item.source.url,item.source.crop+' · reference label: '+(item.y?'Diseased':'Healthy'));
}
function prepareUpload(file){
 if(!file||!best)return;
 if(!['image/jpeg','image/png','image/webp'].includes(file.type)){ $('uploadNote').textContent='Choose a JPG, PNG or WebP image.';return; }
 if(file.size>20*1024*1024){$('uploadNote').textContent='Choose an image smaller than 20 MB.';return;}
 const reader=new FileReader();reader.onerror=()=>{$('uploadNote').textContent='Unable to read this file.';};
 reader.onload=()=>{let img=new Image();img.onerror=()=>{$('uploadNote').textContent='Unable to decode this image.';};
 img.onload=()=>{if(!best||running)return;try{
 let can=document.createElement('canvas');can.width=can.height=E.N;let c=can.getContext('2d');
 const side=Math.min(img.naturalWidth,img.naturalHeight);
 c.drawImage(img,(img.naturalWidth-side)/2,(img.naturalHeight-side)/2,side,side,0,0,E.N,E.N);
 const rgba=c.getImageData(0,0,E.N,E.N).data,rgb=new Float32Array(E.N*E.N*3);
 for(let i=0;i<E.N*E.N;i++)for(let j=0;j<3;j++)rgb[i*3+j]=rgba[i*4+j]/255;
 displayPrediction(E.fromRGB(rgb),reader.result,null);
 $('uploadNote').textContent='Processed locally · the score is not a validated diagnosis.';
 }catch(e){$('uploadNote').textContent='Unable to process image: '+e.message;}};
 img.src=reader.result;};reader.readAsDataURL(file);
}
const pause=()=>new Promise(r=>setTimeout(r,0));
async function train(){
 if(running)return;running=true;best=null;surface=null;states=names.map(E.makeState);
 for(let el of ['run','epochs','predict','healthy','diseased','export','uploadImage'])$(el).disabled=true;
 for(let el of ['best','accuracy','loss'])$(el).textContent='—';$('predLabel').textContent='—';$('prob').textContent='Waiting for training';$('actual').textContent='';$('landscapeNote').textContent='Awaiting trained model.';table();renderCharts();drawSurface();const epochs=Number($('epochs').value);
 try{
 for(let i=0;i<states.length;i++){let s=states[i];for(let ep=1;ep<=epochs;ep++){
 $('status').textContent='Training '+s.name+' · epoch '+ep+' of '+epochs;
 $('progressBar').style.width=(100*(i*epochs+ep)/(epochs*states.length+1))+'%';
 E.record(s,data,ep);if(ep%5===0||ep===epochs){renderCharts();await pause();}
 }s.test=E.measure(s.w,data.test);table();renderCharts();await pause();}
 best=states.reduce((a,b)=>a.val.at(-1)<b.val.at(-1)?a:b);$('best').textContent=best.name;$('accuracy').textContent=best.test.accuracy.toFixed(1)+'%';$('loss').textContent=fmt(best.test.loss);
 $('status').textContent='Computing loss surface…';await pause();surface=E.landscape(best.w,data.val);drawSurface();table();predict();$('landscapeNote').textContent=best.name+' · 19 × 19 evaluated points · white marker = trained weights (α = β = 0). The surface is a 2D slice, not the full parameter space.';$('progressBar').style.width='100%';$('status').textContent='Training complete · '+epochs+' epochs × 4 optimizers';
 for(let el of ['predict','healthy','diseased','export','uploadImage'])$(el).disabled=false;
 }catch(err){$('status').textContent='Training failed: '+err.message;console.error(err);}finally{running=false;$('run').disabled=false;$('epochs').disabled=false;}
}
function exportCSV(){if(!best)return;const rows=['Optimizer,Learning Rate,Epoch,Training Loss,Validation Loss,Gradient Norm,Test Loss,Test Accuracy (%)'];for(let s of states)for(let i=0;i<s.loss.length;i++)rows.push([s.name,E.settings[s.name],i+1,s.loss[i],s.val[i],s.grad[i],i===s.loss.length-1?s.test.loss:'',i===s.loss.length-1?s.test.accuracy:''].join(','));const href=URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/csv'}));let a=document.createElement('a');a.href=href;a.download='crop_optimizer_results.csv';a.click();setTimeout(()=>URL.revokeObjectURL(href),1000);}
document.querySelectorAll('.legend').forEach(l=>{names.forEach((n,i)=>{let s=document.createElement('span'),d=document.createElement('i');d.style.background=colors[i];s.append(d,n);l.append(s);});});
$('run').onclick=train;$('refresh').onclick=()=>{sampleIndex+=8;sampleCards();};$('predict').onclick=()=>predict();$('healthy').onclick=()=>predict(0);$('diseased').onclick=()=>predict(1);$('export').onclick=exportCSV;$('rotate').oninput=drawSurface;
window.addEventListener('resize',()=>{renderCharts();drawSurface();});
$('uploadImage').onchange=()=>prepareUpload($('uploadImage').files[0]);hero();sampleCards();$('predictionImage').src=data.testOriginals[0].source.url;setTimeout(train,50);
