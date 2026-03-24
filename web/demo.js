/* ══════════════════════════════════════════════════════════════
   demo.js  —  Live Image Reconstruction Race  (enhanced)
   ══════════════════════════════════════════════════════════════ */
const DEMO_OPTS = ['SGD','SGD+Momentum','RMSProp','Adam','L-BFGS','Newton-CG'];
const OPT_COLORS_DEMO = {
  'SGD':'#e74c3c','SGD+Momentum':'#f39c12','RMSProp':'#f1c40f',
  'Adam':'#2ecc71','L-BFGS':'#3498db','Newton-CG':'#a855f7'
};

const dot   = (a,b)=>{let s=0;for(let i=0;i<a.length;i++)s+=a[i]*b[i];return s;};
const norm  = a=>Math.sqrt(dot(a,a));
const clone = a=>Float64Array.from(a);
const axpy  = (alpha,x,y)=>{for(let i=0;i<y.length;i++)y[i]+=alpha*x[i];};
const scale = (alpha,x)=>{const r=new Float64Array(x.length);for(let i=0;i<x.length;i++)r[i]=alpha*x[i];return r;};
const add   = (x,y)=>{const r=new Float64Array(x.length);for(let i=0;i<x.length;i++)r[i]=x[i]+y[i];return r;};
const sub   = (x,y)=>{const r=new Float64Array(x.length);for(let i=0;i<x.length;i++)r[i]=x[i]-y[i];return r;};

function computePSNR(params,target){
  const n=target.length;let mse=0;
  for(let i=0;i<n;i++){const d=params[i]-target[i];mse+=d*d;}
  mse/=n;if(mse===0)return 100;return 10*Math.log10(255*255/mse);
}
function computeSSIM(params,target){
  const n=params.length;let mx=0,my=0;
  for(let i=0;i<n;i++){mx+=params[i];my+=target[i];}
  mx/=n;my/=n;let sx2=0,sy2=0,sxy=0;
  for(let i=0;i<n;i++){const dx=params[i]-mx,dy=target[i]-my;sx2+=dx*dx;sy2+=dy*dy;sxy+=dx*dy;}
  sx2/=n;sy2/=n;sxy/=n;const c1=6.5025,c2=58.5225;
  return((2*mx*my+c1)*(2*sxy+c2))/((mx*mx+my*my+c1)*(sx2+sy2+c2));
}
function computeImageStats(pixels,n){
  let rm=0,gm=0,bm=0;
  for(let i=0,j=0;i<n;i++,j+=3){rm+=pixels[j];gm+=pixels[j+1];bm+=pixels[j+2];}
  rm/=n;gm/=n;bm/=n;
  let rs=0,gs=0,bs=0;
  for(let i=0,j=0;i<n;i++,j+=3){rs+=(pixels[j]-rm)**2;gs+=(pixels[j+1]-gm)**2;bs+=(pixels[j+2]-bm)**2;}
  return{rMean:rm.toFixed(1),gMean:gm.toFixed(1),bMean:bm.toFixed(1),
         rStd:Math.sqrt(rs/n).toFixed(1),gStd:Math.sqrt(gs/n).toFixed(1),bStd:Math.sqrt(bs/n).toFixed(1)};
}

function makeLossGrad(target){
  const n=target.length;
  return{
    loss(params){let s=0;for(let i=0;i<n;i++){const d=params[i]-target[i];s+=d*d;}return s/(2*n);},
    grad(params){const g=new Float64Array(n);for(let i=0;i<n;i++)g[i]=(params[i]-target[i])/n;return g;}
  };
}

class DemoSGD{constructor(lr=3.0){this.lr=lr;}reset(){}step(params,loss,grad){const g=grad(params),p=clone(params);for(let i=0;i<p.length;i++)p[i]-=this.lr*g[i];return{params:p,loss:loss(params)};}}
class DemoMomentum{constructor(lr=3.0,mom=0.9){this.lr=lr;this.mom=mom;this.v=null;}reset(){this.v=null;}step(params,loss,grad){const g=grad(params);if(!this.v)this.v=new Float64Array(params.length);const p=clone(params);for(let i=0;i<p.length;i++){this.v[i]=this.mom*this.v[i]-this.lr*g[i];p[i]+=this.v[i];}return{params:p,loss:loss(params)};}}
class DemoRMSProp{constructor(lr=1.5,decay=0.9,eps=1e-8){this.lr=lr;this.decay=decay;this.eps=eps;this.sq=null;}reset(){this.sq=null;}step(params,loss,grad){const g=grad(params);if(!this.sq)this.sq=new Float64Array(params.length);const p=clone(params);for(let i=0;i<p.length;i++){this.sq[i]=this.decay*this.sq[i]+(1-this.decay)*g[i]*g[i];p[i]-=this.lr*g[i]/(Math.sqrt(this.sq[i])+this.eps);}return{params:p,loss:loss(params)};}}
class DemoAdam{constructor(lr=2.0,b1=0.9,b2=0.999,eps=1e-8){this.lr=lr;this.b1=b1;this.b2=b2;this.eps=eps;this.m=null;this.v=null;this.t=0;}reset(){this.m=null;this.v=null;this.t=0;}step(params,loss,grad){const g=grad(params);if(!this.m){this.m=new Float64Array(params.length);this.v=new Float64Array(params.length);}this.t++;const p=clone(params),bc1=1-Math.pow(this.b1,this.t),bc2=1-Math.pow(this.b2,this.t);for(let i=0;i<p.length;i++){this.m[i]=this.b1*this.m[i]+(1-this.b1)*g[i];this.v[i]=this.b2*this.v[i]+(1-this.b2)*g[i]*g[i];p[i]-=this.lr*(this.m[i]/bc1)/(Math.sqrt(this.v[i]/bc2)+this.eps);}return{params:p,loss:loss(params)};}}
class DemoLBFGS{
  constructor(lr=1.0,m=8){this.lr=lr;this.m=m;this._s=[];this._y=[];this._rho=[];this._prevG=null;this._prevP=null;}
  reset(){this._s=[];this._y=[];this._rho=[];this._prevG=null;this._prevP=null;}
  _twoLoop(g){const k=this._s.length,q=clone(g),alphas=new Float64Array(k);for(let i=k-1;i>=0;i--){alphas[i]=this._rho[i]*dot(this._s[i],q);for(let j=0;j<q.length;j++)q[j]-=alphas[i]*this._y[i][j];}let gamma=1.0;if(k>0)gamma=dot(this._s[k-1],this._y[k-1])/(dot(this._y[k-1],this._y[k-1])+1e-12);const r=scale(gamma,q);for(let i=0;i<k;i++){const beta=this._rho[i]*dot(this._y[i],r);for(let j=0;j<r.length;j++)r[j]+=this._s[i][j]*(alphas[k-1-i]-beta);}return r;}
  _lineSearch(params,lossF,gradF,dir,f0,gd0){let alpha=this.lr;const c1=1e-4,c2=0.9;let alphaLo=0,alphaHi=null,fLo=f0;for(let iter=0;iter<20;iter++){const xNew=add(params,scale(alpha,dir)),fNew=lossF(xNew),gNew=gradF(xNew),gdNew=dot(gNew,dir);if(fNew>f0+c1*alpha*gd0||(alphaHi!==null&&fNew>=fLo)){alphaHi=alpha;}else{if(Math.abs(gdNew)<=-c2*gd0)return{alpha,xNew,fNew};if(gdNew>=0)alphaHi=alpha;alphaLo=alpha;fLo=fNew;}alpha=alphaHi!==null?0.5*(alphaLo+alphaHi):Math.min(alpha*2,50);}return{alpha,xNew:add(params,scale(alpha,dir)),fNew:lossF(add(params,scale(alpha,dir)))};}
  step(params,lossF,gradF){const f0=lossF(params),g=gradF(params);if(this._prevP){const s=sub(params,this._prevP),y=sub(g,this._prevG),sy=dot(s,y);if(sy>1e-12){if(this._s.length===this.m){this._s.shift();this._y.shift();this._rho.shift();}this._s.push(clone(s));this._y.push(clone(y));this._rho.push(1/sy);}}let dir=scale(-1,this._twoLoop(g));const gd=dot(g,dir);if(gd>=0)dir=scale(-1,g);const gd0=dot(g,dir),{xNew}=this._lineSearch(params,lossF,gradF,dir,f0,gd0);this._prevP=clone(params);this._prevG=clone(g);return{params:xNew,loss:f0};}
}
class DemoNewtonCG{
  constructor(lr=1.0,maxCG=20,eps=1e-4){this.lr=lr;this.maxCG=maxCG;this.eps=eps;}
  reset(){}
  _hvp(params,gradF,v){const e=this.eps,gp=gradF(add(params,scale(e,v))),gm=gradF(sub(params,scale(e,v)));return scale(1/(2*e),sub(gp,gm));}
  _cg(params,gradF,b,tol){const p=new Float64Array(b.length),r=scale(-1,b),d=clone(r);let rd=dot(r,r);const tolSq=(tol*norm(b))**2;for(let i=0;i<this.maxCG;i++){if(rd<tolSq)break;const Hd=this._hvp(params,gradF,d),dHd=dot(d,Hd);if(dHd<=0)break;const alpha=rd/dHd;axpy(alpha,d,p);axpy(-alpha,Hd,r);const rdNew=dot(r,r),beta=rdNew/rd;for(let j=0;j<d.length;j++)d[j]=r[j]+beta*d[j];rd=rdNew;}return p;}
  step(params,lossF,gradF){const f0=lossF(params),g=gradF(params),dir=this._cg(params,gradF,g,0.5);let alpha=this.lr;const gd=dot(g,dir);for(let i=0;i<15;i++){const xNew=add(params,scale(alpha,dir));if(lossF(xNew)<f0-1e-4*alpha*Math.abs(gd))break;alpha*=0.5;}return{params:add(params,scale(alpha,dir)),loss:f0};}
}

// ── Demo state ────────────────────────────────────────────────
let demoTarget=null,demoRes=48,demoRunning=false,demoAnimId=null,demoLossChart=null,psnrChart=null,lastLoadedFile=null;
const demoStartTimes={},demoEndTimes={};
const demoOptInstances={
  'SGD':new DemoSGD(3.5),'SGD+Momentum':new DemoMomentum(3.5,0.9),
  'RMSProp':new DemoRMSProp(2.0),'Adam':new DemoAdam(2.5),
  'L-BFGS':new DemoLBFGS(1.0,8),'Newton-CG':new DemoNewtonCG(1.0,15,1e-3)
};
const demoParams={},demoLossHistory={},demoPSNRHistory={},demoSSIMHistory={};

function loadImageToTarget(file){
  lastLoadedFile=file;
  const reader=new FileReader();
  reader.onload=e=>{
    const img=new Image();
    img.onload=()=>{
      demoRes=parseInt(document.getElementById('demoRes').value);
      const off=document.createElement('canvas');off.width=off.height=demoRes;
      const ctx=off.getContext('2d');ctx.drawImage(img,0,0,demoRes,demoRes);
      const pixels=ctx.getImageData(0,0,demoRes,demoRes).data;
      const n=demoRes*demoRes*3;demoTarget=new Float64Array(n);
      for(let i=0,j=0;i<pixels.length;i+=4,j+=3){demoTarget[j]=pixels[i];demoTarget[j+1]=pixels[i+1];demoTarget[j+2]=pixels[i+2];}
      drawTarget();showImageStats();
      document.getElementById('runDemo').disabled=false;
      document.getElementById('runBtnText').textContent='▶  Start Race';
      const zone=document.getElementById('uploadZone');
      zone.classList.add('has-image');
      zone.querySelector('.upload-title').textContent='✓ Image loaded — ready!';
      document.getElementById('analysisPanel').style.display='none';
    };
    img.src=e.target.result;
  };
  reader.readAsDataURL(file);
}

function showImageStats(){
  if(!demoTarget)return;
  const n=demoRes*demoRes,stats=computeImageStats(demoTarget,n);
  const el=document.getElementById('imgStatsBlock');if(!el)return;
  el.style.display='block';
  el.innerHTML=`<div class="istats-title">Image Info</div>
    <div class="istats-grid">
      <div class="istat"><span class="istat-l">Size</span><span class="istat-v">${demoRes}×${demoRes}</span></div>
      <div class="istat"><span class="istat-l">Pixels</span><span class="istat-v">${n.toLocaleString()}</span></div>
      <div class="istat"><span class="istat-l" style="color:#e74c3c">R̄</span><span class="istat-v">${stats.rMean}</span></div>
      <div class="istat"><span class="istat-l" style="color:#2ecc71">Ḡ</span><span class="istat-v">${stats.gMean}</span></div>
      <div class="istat"><span class="istat-l" style="color:#3498db">B̄</span><span class="istat-v">${stats.bMean}</span></div>
      <div class="istat"><span class="istat-l">σ_R</span><span class="istat-v">${stats.rStd}</span></div>
    </div>`;
}

function drawTarget(){
  const canvas=document.getElementById('targetCanvas');
  canvas.width=canvas.height=demoRes;const ctx=canvas.getContext('2d');
  const imgData=ctx.createImageData(demoRes,demoRes);
  for(let i=0,j=0;i<imgData.data.length;i+=4,j+=3){imgData.data[i]=Math.round(demoTarget[j]);imgData.data[i+1]=Math.round(demoTarget[j+1]);imgData.data[i+2]=Math.round(demoTarget[j+2]);imgData.data[i+3]=255;}
  ctx.putImageData(imgData,0,0);
}

function drawOptCanvas(optName,params){
  const canvas=document.getElementById('canvas-'+optName);if(!canvas)return;
  canvas.width=canvas.height=demoRes;const ctx=canvas.getContext('2d');
  const imgData=ctx.createImageData(demoRes,demoRes);
  for(let i=0,j=0;i<imgData.data.length;i+=4,j+=3){imgData.data[i]=Math.max(0,Math.min(255,Math.round(params[j])));imgData.data[i+1]=Math.max(0,Math.min(255,Math.round(params[j+1])));imgData.data[i+2]=Math.max(0,Math.min(255,Math.round(params[j+2])));imgData.data[i+3]=255;}
  ctx.putImageData(imgData,0,0);
}

function updateScoreboard(){
  const scores=DEMO_OPTS.map(opt=>({opt,loss:demoLossHistory[opt]?.at(-1)??Infinity})).sort((a,b)=>a.loss-b.loss);
  const best=scores[0].loss;
  const rows=document.getElementById('scoreRows');rows.innerHTML='';
  scores.forEach((s,rank)=>{
    const pct=best<1e-12?100:Math.min(100,(best/(s.loss+1e-12))*100);
    const psnr=demoPSNRHistory[s.opt]?.at(-1);
    const row=document.createElement('div');row.className='score-row';
    row.innerHTML=`<div class="rank-badge">${rank===0?'🥇':rank===1?'🥈':rank===2?'🥉':(rank+1)}</div>
      <div class="score-dot" style="background:${OPT_COLORS_DEMO[s.opt]}"></div>
      <div class="score-name">${s.opt}</div>
      <div class="score-val" style="color:${OPT_COLORS_DEMO[s.opt]}">${s.loss<0.001?s.loss.toExponential(2):s.loss.toFixed(4)}</div>
      ${psnr!=null?`<div class="score-psnr">${psnr.toFixed(1)}dB</div>`:''}
      <div class="score-bar-wrap"><div class="score-bar" style="width:${pct}%;background:${OPT_COLORS_DEMO[s.opt]}"></div></div>`;
    rows.appendChild(row);
  });
  document.querySelectorAll('.canvas-block').forEach(b=>b.classList.remove('winner'));
  const escapedOpt=scores[0].opt.replace(/[+]/g,'\\+');
  const winEl=document.querySelector(`.canvas-block canvas#canvas-${escapedOpt}`)?.closest('.canvas-block');
  if(winEl)winEl.classList.add('winner');
  DEMO_OPTS.forEach(opt=>{
    const lossEl=document.getElementById('loss-'+opt);if(!lossEl)return;
    const v=demoLossHistory[opt]?.at(-1),p=demoPSNRHistory[opt]?.at(-1);
    lossEl.innerHTML=v!=null?`<span>${v<0.001?v.toExponential(2):v.toFixed(4)}</span>${p!=null?`<span class="psnr-badge">${p.toFixed(1)}dB</span>`:'`'}`:'—';
  });
}

function initDemoChart(){
  const ctx=document.getElementById('demoLossChart').getContext('2d');
  if(demoLossChart)demoLossChart.destroy();
  const datasets=DEMO_OPTS.map(opt=>({label:opt,data:[],borderColor:OPT_COLORS_DEMO[opt],backgroundColor:'transparent',borderWidth:2,pointRadius:0,tension:0.3}));
  demoLossChart=new Chart(ctx,{type:'line',data:{datasets},options:{responsive:true,maintainAspectRatio:false,animation:false,interaction:{mode:'index',intersect:false},scales:{x:{type:'linear',title:{display:true,text:'Iteration',color:'#7a8099',font:{family:'DM Mono',size:11}},grid:{color:'#1e2330'},ticks:{color:'#7a8099',font:{family:'DM Mono',size:10}}},y:{type:'logarithmic',title:{display:true,text:'Loss (log)',color:'#7a8099',font:{family:'DM Mono',size:11}},grid:{color:'#1e2330'},ticks:{color:'#7a8099',font:{family:'DM Mono',size:10},callback:v=>v===0?'0':v.toExponential(0)}}},plugins:{legend:{display:false},tooltip:{backgroundColor:'#181c26',borderColor:'#232836',borderWidth:1,titleColor:'#e8eaf0',bodyColor:'#7a8099',titleFont:{family:'Syne',size:12},bodyFont:{family:'DM Mono',size:11},callbacks:{label:ctx=>` ${ctx.dataset.label}: ${ctx.parsed.y?.toExponential(4)??'—'}`}}}}});
}
function pushChartPoint(iter){if(!demoLossChart)return;DEMO_OPTS.forEach((opt,di)=>{const v=demoLossHistory[opt]?.at(-1);if(v!=null&&v>0&&isFinite(v))demoLossChart.data.datasets[di].data.push({x:iter,y:v});});demoLossChart?.update('active');}
function buildDemoLegend(){const wrap=document.getElementById('demoLegend');if(!wrap||wrap.children.length>0)return;DEMO_OPTS.forEach(opt=>{const item=document.createElement('div');item.className='legend-item';item.innerHTML=`<div class="legend-dot" style="background:${OPT_COLORS_DEMO[opt]}"></div><span>${opt}</span>`;wrap.appendChild(item);});}

function initPSNRChart(){
  const el=document.getElementById('psnrChart');if(!el)return;
  if(psnrChart)psnrChart.destroy();
  const datasets=DEMO_OPTS.map(opt=>({label:opt,data:[],borderColor:OPT_COLORS_DEMO[opt],backgroundColor:'transparent',borderWidth:2,pointRadius:0,tension:0.3}));
  psnrChart=new Chart(el.getContext('2d'),{type:'line',data:{datasets},options:{responsive:true,maintainAspectRatio:false,animation:false,interaction:{mode:'index',intersect:false},scales:{x:{type:'linear',title:{display:true,text:'Iteration',color:'#7a8099',font:{family:'DM Mono',size:10}},grid:{color:'#1e2330'},ticks:{color:'#7a8099',font:{family:'DM Mono',size:9}}},y:{title:{display:true,text:'PSNR (dB)',color:'#7a8099',font:{family:'DM Mono',size:10}},grid:{color:'#1e2330'},ticks:{color:'#7a8099',font:{family:'DM Mono',size:9}}}},plugins:{legend:{display:false},tooltip:{backgroundColor:'#181c26',borderColor:'#232836',borderWidth:1,titleColor:'#e8eaf0',bodyColor:'#7a8099',bodyFont:{family:'DM Mono',size:10}}}}});
}
function pushPSNRPoint(iter){if(!psnrChart)return;DEMO_OPTS.forEach((opt,di)=>{const v=demoPSNRHistory[opt]?.at(-1);if(v!=null&&isFinite(v))psnrChart.data.datasets[di].data.push({x:iter,y:v});});psnrChart.update('none');}

function startDemo(){
  if(!demoTarget)return;demoRunning=true;
  demoRes=parseInt(document.getElementById('demoRes').value);
  const maxIters=parseInt(document.getElementById('demoIters').value),delay=parseInt(document.getElementById('demoSpeed').value);
  drawTarget();
  const n=demoTarget.length;
  DEMO_OPTS.forEach(opt=>{
    demoOptInstances[opt].reset();demoLossHistory[opt]=[];demoPSNRHistory[opt]=[];demoSSIMHistory[opt]=[];
    demoStartTimes[opt]=performance.now();demoEndTimes[opt]=null;
    const p=new Float64Array(n);for(let i=0;i<n;i++)p[i]=Math.random()*255;
    demoParams[opt]=p;drawOptCanvas(opt,p);
  });
  initDemoChart();initPSNRChart();buildDemoLegend();
  document.getElementById('progressWrap').style.display='block';
  document.getElementById('scoreboard').style.display='block';
  document.getElementById('stopDemo').style.display='block';
  document.getElementById('runDemo').style.display='none';
  document.getElementById('analysisPanel').style.display='none';
  const{loss:lossF,grad:gradF}=makeLossGrad(demoTarget);
  let iter=0;
  function tick(){
    if(!demoRunning||iter>=maxIters){finish(maxIters);return;}
    DEMO_OPTS.forEach(opt=>{
      try{
        const result=demoOptInstances[opt].step(demoParams[opt],lossF,gradF);
        for(let i=0;i<result.params.length;i++)result.params[i]=Math.max(0,Math.min(255,result.params[i]));
        demoParams[opt]=result.params;
        const cl=lossF(result.params),psnr=computePSNR(result.params,demoTarget),ssim=computeSSIM(result.params,demoTarget);
        demoLossHistory[opt].push(isFinite(cl)?cl:null);demoPSNRHistory[opt].push(isFinite(psnr)?psnr:null);demoSSIMHistory[opt].push(isFinite(ssim)?ssim:null);
        drawOptCanvas(opt,result.params);
      }catch(e){demoLossHistory[opt].push(null);demoPSNRHistory[opt].push(null);demoSSIMHistory[opt].push(null);}
    });
    iter++;
    const updateFreq=delay===0?5:1;
    if(iter%updateFreq===0){
      const pct=(iter/maxIters*100).toFixed(0);
      document.getElementById('progressFill').style.width=pct+'%';
      document.getElementById('progressPct').textContent=pct+'%';
      document.getElementById('progressOptLabel').textContent=`Iteration ${iter} / ${maxIters}`;
      updateScoreboard();pushChartPoint(iter);pushPSNRPoint(iter);
    }
    if(delay===0){if(iter%5===0)demoAnimId=requestAnimationFrame(tick);else tick();}
    else demoAnimId=setTimeout(tick,delay);
  }
  tick();
}

function stopDemo(){demoRunning=false;if(demoAnimId){clearTimeout(demoAnimId);cancelAnimationFrame(demoAnimId);}finish(parseInt(document.getElementById('demoIters').value));}

function finish(maxIters){
  demoRunning=false;
  DEMO_OPTS.forEach(opt=>{if(!demoEndTimes[opt])demoEndTimes[opt]=performance.now();});
  document.getElementById('stopDemo').style.display='none';
  document.getElementById('runDemo').style.display='block';
  document.getElementById('runBtnText').textContent='▶  Run Again';
  document.getElementById('progressFill').style.width='100%';
  document.getElementById('progressPct').textContent='100%';
  document.getElementById('progressOptLabel').textContent='Done!';
  updateScoreboard();
  pushChartPoint(maxIters);
  if(demoLossChart){
    DEMO_OPTS.forEach((opt,di)=>{
      demoLossHistory[opt]?.forEach((v,i)=>{
        if(v!=null&&v>0&&isFinite(v)){
          while(demoLossChart.data.datasets[di].data.length <= i){
            demoLossChart.data.datasets[di].data.push({x:i+1,y:null});
          }
          demoLossChart.data.datasets[di].data[i]={x:i+1,y:v};
        }
      });
    });
    demoLossChart.update('active');
  }
  pushPSNRPoint(maxIters);
  buildAnalysisPanel();
}

function buildAnalysisPanel(){
  const panel=document.getElementById('analysisPanel');if(!panel)return;
  const results=DEMO_OPTS.map(opt=>({
    opt,loss:demoLossHistory[opt]?.at(-1)??Infinity,
    psnr:demoPSNRHistory[opt]?.at(-1)??0,ssim:demoSSIMHistory[opt]?.at(-1)??0,
    iters:demoLossHistory[opt]?.length??0,
    time:demoEndTimes[opt]&&demoStartTimes[opt]?(demoEndTimes[opt]-demoStartTimes[opt]).toFixed(0):'—'
  })).filter(r=>isFinite(r.loss));
  if(!results.length)return;
  results.sort((a,b)=>a.loss-b.loss);
  const winner=results[0],runnerUp=results[1];
  const slowest=[...results].sort((a,b)=>parseFloat(b.time)-parseFloat(a.time))[0];
  const bestPSNR=[...results].sort((a,b)=>b.psnr-a.psnr)[0];
  const bestSSIM=[...results].sort((a,b)=>b.ssim-a.ssim)[0];
  const secondOrders=results.filter(r=>r.opt==='L-BFGS'||r.opt==='Newton-CG');
  const firstOrders=results.filter(r=>r.opt!=='L-BFGS'&&r.opt!=='Newton-CG');
  const bestFirst=firstOrders.sort((a,b)=>a.loss-b.loss)[0];
  const margin=winner.loss>0?((runnerUp.loss-winner.loss)/runnerUp.loss*100).toFixed(1):0;

  const whyMap={
    'L-BFGS':'L-BFGS exploits curvature via its inverse-Hessian approximation (two-loop recursion + Wolfe line-search), taking large well-directed steps that converge fast on smooth quadratic pixel-MSE.',
    'Newton-CG':'Newton-CG solves the Newton system exactly via CG with finite-difference Hessian-vector products — most accurate when the image is small and the per-pixel Hessian is well-conditioned.',
    'Adam':'Adam\'s bias-corrected adaptive moments tune per-pixel learning rates automatically, handling varied pixel-value distributions better than fixed-rate methods on this image.',
    'SGD+Momentum':'Momentum\'s velocity accumulation dampened gradient oscillations across pixel regions, letting the optimizer exploit consistent descent directions that SGD alone would have missed.',
    'RMSProp':'RMSProp\'s per-pixel RMS scaling matched the contrast variation in the image, reducing effective loss in high-variance regions faster than any fixed step-size could.',
    'SGD':'Despite being the simplest method, SGD\'s fixed step size happened to align well with this image\'s loss landscape scale — though it needed the full iteration budget to compete.'
  };

  const insights=[
    {icon:'🏆',title:`${winner.opt} wins`,text:`Achieved the lowest MSE loss of <strong>${winner.loss.toExponential(3)}</strong> and PSNR of <strong>${winner.psnr.toFixed(1)} dB</strong> — ${margin}% ahead of ${runnerUp?.opt||'—'} in second place.`,color:OPT_COLORS_DEMO[winner.opt]},
    {icon:'🔍',title:'Why it won',text:whyMap[winner.opt]||'The optimizer\'s update rule suited this image\'s pixel distribution best.',color:OPT_COLORS_DEMO[winner.opt]},
  ];
  if(secondOrders.length&&firstOrders.length){
    const so=secondOrders.sort((a,b)=>a.loss-b.loss)[0],fo=bestFirst;
    if(so.loss<fo.loss){const adv=((fo.loss-so.loss)/fo.loss*100).toFixed(1);insights.push({icon:'📐',title:'2nd-order advantage',text:`Second-order methods outperformed first-order — ${so.opt} achieved ${adv}% lower MSE than the best first-order (${fo.opt}), confirming curvature helps on this smooth pixel-MSE objective.`,color:'#3498db'});}
    else{insights.push({icon:'⚡',title:'1st-order surprise',text:`First-order methods held their own — ${fo.opt} matched second-order here. Noisy or high-frequency pixel correlations can defeat quasi-Newton curvature estimates.`,color:'#2ecc71'});}
  }
  insights.push({icon:'👁',title:'Perceptual quality (SSIM)',text:`${bestSSIM.opt} scored the highest structural similarity (SSIM = <strong>${bestSSIM.ssim.toFixed(4)}</strong>), preserving image contrast and local structure best — ${bestSSIM.opt!==winner.opt?'different from the MSE winner, showing that MSE ≠ perceptual quality.':'same as the MSE winner — a consistent result.'}`,color:OPT_COLORS_DEMO[bestSSIM.opt]});
  insights.push({icon:'⏱',title:'Wall-clock cost',text:`${slowest.opt} was slowest at ${slowest.time} ms due to its ${slowest.opt==='Newton-CG'?'per-step CG inner loop with finite-difference Hessian-vector products':'Wolfe line-search function evaluations'}. For real-time use, <strong>${bestFirst?.opt||'Adam'}</strong> offers the best speed/quality trade-off.`,color:OPT_COLORS_DEMO[slowest.opt]});
  insights.push({icon:'📊',title:'PSNR spread',text:`Best PSNR: <strong>${bestPSNR.opt} at ${bestPSNR.psnr.toFixed(1)} dB</strong>. Worst: ${results[results.length-1].psnr.toFixed(1)} dB. A ${(bestPSNR.psnr-results[results.length-1].psnr).toFixed(1)} dB difference is ${(bestPSNR.psnr-results[results.length-1].psnr)>3?'perceptually significant':'subtle to the human eye'}.`,color:OPT_COLORS_DEMO[bestPSNR.opt]});

  const tableRows=[...results].sort((a,b)=>a.loss-b.loss).map((r,i)=>`<tr>
    <td><span style="color:${OPT_COLORS_DEMO[r.opt]};font-weight:600">${i===0?'🥇 ':''} ${r.opt}</span></td>
    <td>${r.loss.toExponential(3)}</td><td>${r.psnr.toFixed(2)} dB</td>
    <td>${r.ssim.toFixed(4)}</td><td>${r.time} ms</td></tr>`).join('');

  panel.style.display='block';
  panel.innerHTML=`
    <div class="analysis-header">
      <div class="section-label" style="margin-bottom:0.5rem">Analysis — Image Results</div>
      <h2 style="margin-bottom:0.5rem">What happened on your image?</h2>
      <p style="color:var(--muted);font-size:0.9rem;margin-bottom:2rem">Dynamic analysis computed from this run — MSE loss, PSNR, SSIM, and wall-clock time are all measured live.</p>
    </div>
    <div class="analysis-insights">
      ${insights.map(n=>`<div class="insight-card" style="border-left:3px solid ${n.color}"><div class="insight-icon">${n.icon}</div><div><div class="insight-title" style="color:${n.color}">${n.title}</div><div class="insight-text">${n.text}</div></div></div>`).join('')}
    </div>
    <div class="analysis-metrics">
      <div class="ametrics-title">Final Metrics</div>
      <div class="table-wrap"><table>
        <thead><tr><th>Optimizer</th><th>MSE Loss</th><th>PSNR ↑</th><th>SSIM ↑</th><th>Time</th></tr></thead>
        <tbody>${tableRows}</tbody>
      </table></div>
    </div>
    <div class="analysis-psnr-chart">
      <div class="ametrics-title">PSNR vs Iteration</div>
      <div style="height:220px;margin-top:0.5rem"><canvas id="psnrChart"></canvas></div>
      <div class="legend-wrap" id="psnrLegend"></div>
    </div>`;

  initPSNRChart();
  DEMO_OPTS.forEach((opt,di)=>{
    demoPSNRHistory[opt]?.forEach((v,i)=>{if(v!=null&&isFinite(v)&&psnrChart)psnrChart.data.datasets[di].data.push({x:i+1,y:v});});
  });
  if(psnrChart)psnrChart.update('none');
  const psnrLeg=document.getElementById('psnrLegend');
  if(psnrLeg){DEMO_OPTS.forEach(opt=>{const item=document.createElement('div');item.className='legend-item';item.innerHTML=`<div class="legend-dot" style="background:${OPT_COLORS_DEMO[opt]}"></div><span>${opt}</span>`;psnrLeg.appendChild(item);});}
  panel.scrollIntoView({behavior:'smooth',block:'start'});
}

document.addEventListener('DOMContentLoaded',()=>{
  const uploadZone=document.getElementById('uploadZone'),imageInput=document.getElementById('imageInput'),runBtn=document.getElementById('runDemo'),stopBtn=document.getElementById('stopDemo');
  uploadZone.addEventListener('click',()=>imageInput.click());
  imageInput.addEventListener('change',e=>{if(e.target.files[0])loadImageToTarget(e.target.files[0]);});
  uploadZone.addEventListener('dragover',e=>{e.preventDefault();uploadZone.classList.add('drag-over');});
  uploadZone.addEventListener('dragleave',()=>uploadZone.classList.remove('drag-over'));
  uploadZone.addEventListener('drop',e=>{e.preventDefault();uploadZone.classList.remove('drag-over');if(e.dataTransfer.files[0])loadImageToTarget(e.dataTransfer.files[0]);});
  document.getElementById('demoRes').addEventListener('change',()=>{if(demoTarget&&lastLoadedFile)loadImageToTarget(lastLoadedFile);});
  runBtn.addEventListener('click',()=>{if(!demoRunning&&demoTarget)startDemo();});
  stopBtn.addEventListener('click',stopDemo);
});
