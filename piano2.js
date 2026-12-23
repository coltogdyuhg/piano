/* Piano note reader: the Transkun 2.0 model (MIT, Yujia Yan) run on the phone */
if(typeof document==='undefined'){
  const HOP=1024,WIN=4096,SEG=16*44100,STEP=12*44100,EDGE=2*44100,T=691,MELS=229,NW=6,BINS=2049,D=256,SYM=90;
  let net,score,attr,win,fb,bands;
  const rev=new Uint16Array(WIN),cos=new Float32Array(WIN/2),sin=new Float32Array(WIN/2);
  for(let i=0;i<WIN;i++){let r=0;for(let b=0;b<12;b++)r|=(i>>b&1)<<(11-b);rev[i]=r}
  for(let i=0;i<WIN/2;i++){cos[i]=Math.cos(-2*Math.PI*i/WIN);sin[i]=Math.sin(-2*Math.PI*i/WIN)}
  function fft(re,im){
    for(let i=0;i<WIN;i++){const j=rev[i];if(j>i){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
    for(let len=2;len<=WIN;len*=2){const half=len/2,step=WIN/len;
      for(let i=0;i<WIN;i+=len)for(let j=0;j<half;j++){const a=i+j,b=a+half,c=cos[j*step],s=sin[j*step],x=re[b]*c-im[b]*s,y=re[b]*s+im[b]*c;re[b]=re[a]-x;im[b]=im[a]-y;re[a]+=x;im[a]+=y}}
  }
  function features(seg){                       // seg: 16 s of sound -> [T, 229 mel bands, 6 windows]
    const frames=new Float32Array(T*WIN);
    for(let t=0;t<T;t++){const s=t*HOP-WIN/2;const a=Math.max(0,-s),b=Math.min(WIN,SEG-s);if(b>a)frames.set(seg.subarray(s+a,s+b),t*WIN+a)}
    let mean=0;for(const v of frames)mean+=v;mean/=frames.length;
    let v2=0;for(const v of frames)v2+=(v-mean)*(v-mean);const sd=Math.sqrt(v2/(frames.length-1))+1e-8;
    for(let i=0;i<frames.length;i++)frames[i]=(frames[i]-mean)/sd;
    const out=new Float32Array(T*MELS*NW),re=new Float32Array(WIN),im=new Float32Array(WIN),pa=new Float32Array(BINS),pb=new Float32Array(BINS);
    const lo=Math.log(1e-5);
    for(let t=0;t<T;t++)for(let w=0;w<NW;w+=2){            // two real windows per complex FFT
      for(let i=0;i<WIN;i++){const x=frames[t*WIN+i];re[i]=x*win[w*WIN+i];im[i]=x*win[(w+1)*WIN+i]}
      fft(re,im);
      for(let k=0;k<BINS;k++){const j=(WIN-k)%WIN,ar=re[k]+re[j],ai=im[k]-im[j],br=im[k]+im[j],bi=re[j]-re[k];pa[k]=(ar*ar+ai*ai)/(4*WIN);pb[k]=(br*br+bi*bi)/(4*WIN)}
      for(let m=0;m<MELS;m++){const[from,to]=bands[m];let a=0,b=0;for(let k=from;k<to;k++){const f=fb[k*MELS+m];a+=f*pa[k];b+=f*pb[k]}
        out[(t*MELS+m)*NW+w]=(Math.log(a+1e-5)-lo)/-lo;out[(t*MELS+m)*NW+w+1]=(Math.log(b+1e-5)-lo)/-lo}
    }
    return out;
  }
  /* best set of non-overlapping notes for one key (Viterbi over begin/end pairs) */
  function decode(S,off,diag,dOff){
    const q=new Float64Array(T),ptr=new Int32Array(T);
    const single=i=>Math.max(0,diag[dOff+i]);
    q[T-1]=single(T-1);
    for(let b=T-2;b>=0;b--){
      let best=q[b+1],sel=-1;
      for(let e=b+1;e<T;e++){const v=q[e]+(e-b)*S[off+e*T+b];if(v>best){best=v;sel=e}}
      q[b]=best+single(b);ptr[b]=sel;
    }
    const out=[];let j=0;
    while(j<T-1){const e=ptr[j];if(diag[dOff+j]>0)out.push([j,j]);if(e<0)j++;else{out.push([j,e]);j=e}}
    if(diag[dOff+T-1]>0)out.push([T-1,T-1]);
    return out;
  }
  async function load(files){
    const base=new URL('.',self.location.href).href;
    const get=async n=>{const r=await fetch(base+n);if(!r.ok)throw new Error('missing '+n);return r.arrayBuffer()};
    importScripts(base+'ort.wasm.min.js');
    ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=base;
    const mel=new Float32Array(await get('mel.bin'));
    win=mel.subarray(0,NW*WIN);fb=mel.subarray(NW*WIN);
    bands=Array.from({length:MELS},(_,m)=>{let a=BINS,b=0;for(let k=0;k<BINS;k++)if(fb[k*MELS+m]>0){a=Math.min(a,k);b=k+1}return[Math.min(a,b),b]});
    net=await ort.InferenceSession.create(await get(files));
    score=await ort.InferenceSession.create(await get('score.onnx'));attr=await ort.InferenceSession.create(await get('attr.onnx'));
  }
  /* average of a continuous Bernoulli, which is how the model says "a little before / after this frame" */
  const shift=l=>{let m;if(Math.abs(l)<1e-3)m=.5+l/12;else{const p=1/(1+Math.exp(-l));m=p/(2*p-1)+1/(2*Math.atanh(1-2*p))}return Math.max(-.5,Math.min(.5,(m-.5)/.99))};
  async function read(audio,progress,STEP=8*44100,EDGE=4*44100){
    const all=[],segs=Math.ceil(audio.length/STEP),SLACK=4*HOP;
    for(let i=0;i<segs;i++){
      const from=i*STEP-EDGE,seg=new Float32Array(SEG);
      const a=Math.max(0,from),b=Math.min(audio.length,from+SEG);seg.set(audio.subarray(a,b),a-from);
      const mel=features(seg);progress((i+.1)/segs);
      const ctx=(await net.run({mel:new ort.Tensor('float32',mel,[1,T,MELS,NW])})).ctx.data;progress((i+.8)/segs);
      const N=8,found=[];
      for(let s=2;s<SYM;s+=N){                                // symbols 0 and 1 are the pedals
        const n=Math.min(N,SYM-s),r=await score.run({ctx:new ort.Tensor('float32',ctx.subarray(s*T*D,(s+n)*T*D),[n,T,D])});
        const S=r.s.data,diag=r.diag.data;
        for(let j=0;j<n;j++)for(const[bg,en]of decode(S,j*T*T,diag,j*T)){
          const mid=bg*HOP;
          if(bg>0&&mid<EDGE+STEP+SLACK&&(mid>=EDGE-SLACK))found.push({y:s+j,bg,en});
        }
        progress((i+.8+.2*(s+n-2)/88)/segs);
      }
      if(!found.length)continue;
      const A=new Float32Array(found.length*D),B=new Float32Array(found.length*D);
      found.forEach((f,q)=>{const o=f.y*T*D;A.set(ctx.subarray(o+f.bg*D,o+f.bg*D+D),q*D);B.set(ctx.subarray(o+f.en*D,o+f.en*D+D),q*D)});
      const r=await attr.run({a:new ort.Tensor('float32',A,[found.length,D]),b:new ort.Tensor('float32',B,[found.length,D])});
      found.forEach((f,q)=>{
        const t0=(from+(f.bg+shift(r.of.data[q*4]))*HOP)/44100,t1=(from+(f.en+shift(r.of.data[q*4+1]))*HOP)/44100;
        all.push({n:21+f.y-2,t:Math.max(0,t0),d:Math.max(.05,t1-t0),v:Math.round(r.vel.data[q])});
      });
    }
    // windows overlap a little so nothing is lost at the joins; keep one copy of each note
    const last=new Map(),notes=[];
    for(const e of all.sort((a,b)=>a.t-b.t)){const l=last.get(e.n);if(l&&e.t-l.t<.05){l.d=Math.max(l.d,e.d);continue}if(l)l.d=Math.min(l.d,e.t-l.t);last.set(e.n,e);notes.push(e)}
    return notes.sort((a,b)=>a.t-b.t||a.n-b.n);
  }
  onmessage=async e=>{
    try{if(!net)await load(e.data.model);postMessage({notes:await read(e.data.audio,p=>postMessage({p}),...(e.data.step||[]))})}
    catch(err){postMessage({error:String(err&&err.message||err)})}
  };
}else{
  const me=document.currentScript.src;
  window.pianoRead=(buffer,progress,model='piano2.onnx',step)=>new Promise((ok,no)=>{
    const w=new Worker(me),audio=buffer.getChannelData(0).slice();
    const end=()=>w.terminate();
    w.onmessage=e=>{if(e.data.notes){end();ok(e.data.notes)}else if(e.data.error){end();no(new Error(e.data.error))}else progress(e.data.p)};
    w.onerror=e=>{end();no(new Error(e.message||'the piano reader stopped'))};
    w.postMessage({audio,model,step},[audio.buffer]);
  });
  /* how far the recording is from normal tuning, in semitones (-.5 to .5) */
  window.tuningOf=buffer=>{
    const x=buffer.getChannelData(0),sr=buffer.sampleRate,W=16384,re=new Float32Array(W),im=new Float32Array(W),mag=new Float32Array(W/2),count=Math.min(60,Math.floor(x.length/W));
    if(count<1)return 0;
    const fft=()=>{for(let i=1,j=0;i<W;i++){let b=W>>1;for(;j&b;b>>=1)j^=b;j^=b;if(i<j){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
      for(let len=2;len<=W;len*=2){const h=len/2,ang=-2*Math.PI/len;for(let j=0;j<h;j++){const c=Math.cos(ang*j),s=Math.sin(ang*j);for(let i=j;i<W;i+=len){const b=i+h,u=re[b]*c-im[b]*s,v=re[b]*s+im[b]*c;re[b]=re[i]-u;im[b]=im[i]-v;re[i]+=u;im[i]+=v}}}};
    const hist=new Float32Array(100);
    for(let f=0;f<count;f++){
      const at=Math.floor((x.length-W)*f/Math.max(1,count-1));
      for(let i=0;i<W;i++){re[i]=x[at+i]*(.5-.5*Math.cos(2*Math.PI*i/W));im[i]=0}
      fft();let top=0;const lo=Math.floor(110*W/sr),hi=Math.floor(1800*W/sr);
      for(let k=lo-1;k<=hi+1;k++){mag[k]=Math.hypot(re[k],im[k]);top=Math.max(top,mag[k])}
      if(top<1e-3)continue;
      for(let k=lo;k<=hi;k++)if(mag[k]>top*.06&&mag[k]>mag[k-1]&&mag[k]>=mag[k+1]){
        const a=Math.log(mag[k-1]+1e-9),b=Math.log(mag[k]),c=Math.log(mag[k+1]+1e-9),p=k+.5*(a-c)/(a-2*b+c),semi=69+12*Math.log2(p*sr/W/440),dev=semi-Math.floor(semi);
        hist[Math.floor(dev*100)%100]+=Math.sqrt(mag[k]/top);
      }
    }
    let best=0,at=0;for(let c=0;c<100;c++){let s=0;for(let d=-8;d<=8;d++)s+=hist[(c+d+100)%100]*(9-Math.abs(d));if(s>best){best=s;at=c}}
    return at>50?(at-100)/100:at/100;
  };
}
