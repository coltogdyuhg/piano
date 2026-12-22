/* Piano note reader: the Transkun 2.0 model (MIT, Yujia Yan) run on the phone */
if(typeof document==='undefined'){
  const HOP=1024,WIN=4096,SEG=16*44100,STEP=12*44100,EDGE=2*44100,T=691,MELS=229,NW=6,BINS=2049,D=256,SYM=90;
  let net,dot,win,fb,bands;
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
    dot=await ort.InferenceSession.create(await get('dot.onnx'));
  }
  async function read(audio,progress){
    const notes=[],segs=Math.ceil(audio.length/STEP);
    for(let i=0;i<segs;i++){
      const from=i*STEP-EDGE,seg=new Float32Array(SEG);
      const a=Math.max(0,from),b=Math.min(audio.length,from+SEG);seg.set(audio.subarray(a,b),a-from);
      const mel=features(seg);progress((i+.15)/segs);
      const o=await net.run({mel:new ort.Tensor('float32',mel,[1,T,MELS,NW])});progress((i+.6)/segs);
      const q=o.q.data,k=o.k.data,diag=o.diag.data,N=8;
      for(let s=2;s<SYM;s+=N){                                // symbols 0 and 1 are the pedals
        const n=Math.min(N,SYM-s),cut=x=>new ort.Tensor('float32',x.subarray(s*T*D,(s+n)*T*D),[n,T,D]);
        const S=(await dot.run({q:cut(q),k:cut(k)})).s.data;
        for(let j=0;j<n;j++)for(const[bg,en]of decode(S,j*T*T,diag,(s+j)*T)){
          const at=(from+bg*HOP)/44100,mid=bg*HOP;
          if(bg>0&&mid<EDGE+STEP&&(mid>=EDGE||i===0&&(from+mid)>=-HOP))notes.push({n:21+s+j-2,t:Math.max(0,at),d:Math.max(.08,(en-bg)*HOP/44100)});
        }
        progress((i+.6+.4*(s+n-2)/88)/segs);
      }
    }
    return notes.sort((a,b)=>a.t-b.t||a.n-b.n);
  }
  onmessage=async e=>{
    try{if(!net)await load(e.data.model);postMessage({notes:await read(e.data.audio,p=>postMessage({p}))})}
    catch(err){postMessage({error:String(err&&err.message||err)})}
  };
}else{
  const me=document.currentScript.src;
  window.pianoRead=(buffer,progress,model='piano.onnx')=>new Promise((ok,no)=>{
    const w=new Worker(me),audio=buffer.getChannelData(0).slice();
    const end=()=>w.terminate();
    w.onmessage=e=>{if(e.data.notes){end();ok(e.data.notes)}else if(e.data.error){end();no(new Error(e.data.error))}else progress(e.data.p)};
    w.onerror=e=>{end();no(new Error(e.message||'the piano reader stopped'))};
    w.postMessage({audio,model},[audio.buffer]);
  });
}
