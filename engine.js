/* Offline CNN training, backpropagation and numerical loss-landscape analysis. */
(function(root){
'use strict';
const N=16, F=4, K=27, STRIDE=2, POS=7*7, P=F*(K+1)+F+1;
const sigmoid=x=>1/(1+Math.exp(-Math.max(-40,Math.min(40,x))));
const bce=(p,y)=>-(y*Math.log(Math.max(p,1e-12))+(1-y)*Math.log(Math.max(1-p,1e-12)));
function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return s/4294967296;};}
function shuffle(a,r){for(let i=a.length-1;i>0;i--){let j=Math.floor(r()*(i+1));[a[i],a[j]]=[a[j],a[i]];}return a;}
// Convert model-size RGB values into convolution patches.
function fromRGB(rgb,label=null,source=null){
 const patches=new Float32Array(POS*K);let idx=0;
 for(let y=0;y<=N-3;y+=STRIDE)for(let x=0;x<=N-3;x+=STRIDE)
 for(let dy=0;dy<3;dy++)for(let dx=0;dx<3;dx++)for(let c=0;c<3;c++)patches[idx++]=rgb[((y+dy)*N+x+dx)*3+c]-.35;
 return {rgb,patches,y:label,source};
}
// Small brightness, contrast and orientation variations of a single source image.
function augment(source,index,r){
 const input=source.pixels, rgb=new Float32Array(N*N*3), clean=index===0;
 const light=clean?1:.88+r()*.24, contrast=clean?1:.87+r()*.26;
 const flipX=!clean&&r()<.5,flipY=!clean&&r()<.5,rotate=!clean&&r()<.5;
 for(let y=0;y<N;y++)for(let x=0;x<N;x++){
 let px=flipX?N-1-x:x,py=flipY?N-1-y:y;
 if(rotate)[px,py]=[py,N-1-px];
 for(let c=0;c<3;c++){let val=input[(py*N+px)*3+c]/255;
 val=((val-.5)*contrast+.5)*light+(clean?0:(r()-.5)*.025);
 rgb[(y*N+x)*3+c]=Math.max(0,Math.min(1,val));}
 }
 return fromRGB(rgb,source.y,source);
}
function dataset(sources,seed=42){
 const r=rng(seed),train=[],val=[],test=[],testOriginals=[];
 // No original image contributes to more than one split.
 for(let source of sources){
 const target=source.split==='train'?train:source.split==='val'?val:test;
 const n=source.split==='train'?35:15;
 for(let j=0;j<n;j++){let item=augment(source,j,r);target.push(item);if(j===0&&source.split==='test')testOriginals.push(item);}
 }
 return {train:shuffle(train,r),val:shuffle(val,r),test:shuffle(test,r),testOriginals,all:sources};
}
function initial(seed=13){
 const r=rng(seed),w=new Float64Array(P);for(let i=0;i<P;i++)w[i]=(r()-.5)*.35;
 for(let f=0;f<F;f++){w[f*(K+1)+K]=.08;w[F*(K+1)+f]=.15+(r()-.5)*.2;}
 w[P-1]=0;return w;
}
function forward(w,item,grad){
 const v=item.patches, pool=new Float64Array(F), mask=grad?new Uint8Array(F*POS):null;
 for(let f=0;f<F;f++){
 let start=f*(K+1), sum=0;
 for(let q=0;q<POS;q++){
 let z=w[start+K],off=q*K;
 for(let k=0;k<K;k++)z+=w[start+k]*v[off+k];
 if(z>0){sum+=z;if(mask)mask[f*POS+q]=1;}
 }
 pool[f]=sum/POS;
 }
 let z=w[P-1];for(let f=0;f<F;f++)z+=w[F*(K+1)+f]*pool[f];
 let p=sigmoid(z);
 if(grad){
 const e=p-item.y;
 grad[P-1]+=e;
 for(let f=0;f<F;f++){
 let base=f*(K+1),out=F*(K+1)+f;
 grad[out]+=e*pool[f];
 let d=e*w[out]/POS;
 for(let q=0;q<POS;q++)if(mask[f*POS+q]){
 grad[base+K]+=d;let off=q*K;
 for(let k=0;k<K;k++)grad[base+k]+=d*v[off+k];
 }
 }
 }
 return p;
}
function measure(w,data){
 let loss=0,correct=0;for(let s of data){let p=forward(w,s);loss+=bce(p,s.y);correct+=Number((p>=.5?1:0)===s.y);}
 return {loss:loss/data.length,accuracy:100*correct/data.length};
}
const settings={SGD:.15,Momentum:.08,RMSprop:.012,Adam:.018};
function runEpoch(state,train,epoch){
 const {w,m,v,name}=state,lr=settings[name],batch=20, order=shuffle(Array.from({length:train.length},(_,i)=>i),rng(200+epoch));let norm=0,batches=0;
 for(let i=0;i<order.length;i+=batch){
 let g=new Float64Array(P),len=Math.min(batch,order.length-i);
 for(let b=0;b<len;b++)forward(w,train[order[i+b]],g);
 let n=0;state.step++;
 for(let k=0;k<P;k++){g[k]/=len;n+=g[k]*g[k];}
 norm+=Math.sqrt(n);batches++;
 for(let k=0;k<P;k++){
 let d=g[k];
 if(name==='Momentum'){m[k]=.9*m[k]+d;d=m[k];}
 else if(name==='RMSprop'){v[k]=.9*v[k]+.1*d*d;d/=Math.sqrt(v[k])+1e-8;}
 else if(name==='Adam'){m[k]=.9*m[k]+.1*d;v[k]=.999*v[k]+.001*d*d;d=(m[k]/(1-.9**state.step))/(Math.sqrt(v[k]/(1-.999**state.step))+1e-8);}
 w[k]-=lr*d;
 }
 }
 return norm/batches;
}
function makeState(name){return {name,w:initial(),m:new Float64Array(P),v:new Float64Array(P),step:0,loss:[],val:[],acc:[],grad:[]};}
function record(s,data,epoch){
 s.grad.push(runEpoch(s,data.train,epoch));s.loss.push(measure(s.w,data.train).loss);
 const v=measure(s.w,data.val);s.val.push(v.loss);s.acc.push(v.accuracy);
}
function landscape(w,data,steps=19){
 const r=rng(971),a=Array.from(w,()=>r()-.5),b=Array.from(w,()=>r()-.5);
 const norm=x=>Math.hypot(...x);let projection=a.reduce((s,x,i)=>s+x*b[i],0)/a.reduce((s,x)=>s+x*x,0);
 for(let i=0;i<b.length;i++)b[i]-=projection*a[i];
 const scale=Math.max(1,norm(w))*.42,na=norm(a),nb=norm(b);
 const z=[];for(let j=0;j<steps;j++){let row=[];for(let i=0;i<steps;i++){
 let x=-1+2*i/(steps-1),y=-1+2*j/(steps-1);
 let pert=Float64Array.from(w,(v,k)=>v+scale*(x*a[k]/na+y*b[k]/nb));
 row.push(measure(pert,data).loss);
 }z.push(row);}return z;
}
const api={N,F,P,settings,rng,fromRGB,augment,dataset,initial,forward,measure,makeState,record,landscape};
if(typeof module!=='undefined')module.exports=api;else root.CropEngine=api;
})(typeof globalThis!=='undefined'?globalThis:this);
