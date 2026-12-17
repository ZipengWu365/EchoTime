// Reproducible EchoTime examples. Browser scope: complete, nonconstant,
// evenly sampled univariate signals. See tests/lab.py for Python parity.
(() => {
  "use strict";
  const N = 193, TAU = Math.PI * 2, EPS = 1e-12;
  const sum = a => a.reduce((s,x) => s+x, 0);
  const mean = a => sum(a) / a.length;
  const square = x => x*x;
  const sqnorm = a => sum(a.map(square));
  const difference = (a,b) => a.map((x,i) => x-b[i]);
  const clamp = (v,min,max) => Math.min(max,Math.max(min,v));
  const series = f => Array.from({length:N}, (_,i) => f(i));
  function zscore(a) {
    const mu = mean(a), sd = Math.sqrt(mean(a.map(x => square(x-mu))));
    return a.map(x => (x-mu)/sd);
  }
  const initial = {gain:1.35, shift:6, frequency:1, trend:0.4, noise:0.08};
  const neutral = {gain:1, shift:0, frequency:1, trend:0, noise:0};
  const sin = Math.sin, cos = Math.cos;
  function wave(t) {
    const phase = TAU*t/36;
    return (1+0.23*sin(phase*0.47-1.2))*sin(phase-0.32)
      + 0.27*sin(phase*2.1+0.55) + 0.19*sin(phase*0.34-1.2)
      + 0.09*sin(phase*4.2+0.6) + 0.055*cos(phase*6.3);
  }
  let seed = 47291;
  const jitter = series(() => {
    seed = (Math.imul(1664525,seed) + 1013904223) >>> 0;
    return seed / 2147483648 - 1;
  });
  function signals({gain,shift,frequency,trend,noise}, standard) {
    const a = series(wave);
    const b = series(i => gain*wave((i-shift)*frequency) + trend*(i/(N-1)-0.5) + noise*jitter[i]);
    return standard ? [zscore(a),zscore(b)] : [a,b];
  }

  // echotime.similarity_methods.dtw_distance(...,normalize=True).
  // Local L1 cost, unrestricted path, normalization by the two lengths.
  function dtw(a,b) {
    let prev = new Float64Array(b.length+1).fill(Infinity);
    let cur = new Float64Array(b.length+1);
    prev[0]=0;
    for (const x of a) {
      cur[0]=Infinity;
      for (let j=1;j<=b.length;j++) {
        cur[j]=Math.abs(x-b[j-1])+Math.min(prev[j],prev[j-1],cur[j-1]);
      }
      [prev,cur]=[cur,prev];
    }
    return prev[b.length]/(a.length+b.length);
  }
  // Full cross-correlation, fixed global denominator at every lag.
  function shape(a,b) {
    const x = zscore(a), y = zscore(b), norm = Math.sqrt(sqnorm(x)*sqnorm(y));
    let best = -Infinity, lag = 0;
    for(let k=1-y.length;k<x.length;k++) {
      let dot=0;
      for(let j=Math.max(0,-k); j<Math.min(y.length,x.length-k); j++) dot+=x[j+k]*y[j];
      if(dot>best) { best=dot; lag=k; }
    }
    return {sbd:1-clamp(best/norm,-1,1), lag};
  }
  // One-sided squared DFT magnitudes, including DC for periodogram_distance.
  const base = Array.from({length:Math.floor(N/2)+1},(_,k) => ({
    real:series(i => cos(TAU*i*k/N)), imag:series(i => sin(TAU*i*k/N))
  }));
  function power(a) {
    const p = base.map(({real,imag}) => {
      let r=0, im=0;
      for(let i=0; i<N; i++) { r+=a[i]*real[i]; im+=a[i]*imag[i]; }
      return r*r+im*im;
    });
    const total = sum(p);
    return p.map(x=>x/total);
  }
  function distances(a,b) {
    return {
      rmse: Math.sqrt(sqnorm(difference(a,b))/a.length),
      dtw: dtw(a,b), ...shape(a,b),
      spectrum: Math.sqrt(sqnorm(difference(power(a),power(b)).slice(0,32)))
    };
  }

  function r(a,b) {
    const x=zscore(a), y=zscore(b);
    return clamp(mean(x.map((v,i)=>v*y[i])),-1,1);
  }
  // echotime.metrics uses a linearly detrended periodogram, excluding DC.
  // With odd N the common one-sided factor cancels upon normalization.
  function profile(a) {
    const t=series(i=>i-(N-1)/2), mu=mean(a);
    const slope=sum(t.map((v,i)=>v*a[i]))/sqnorm(t);
    const p=power(a.map((x,i)=>x-mu-slope*t[i])).slice(1);
    const lagR = k => r(a.slice(k),a.slice(0,-k));
    let acf=0;
    for(let k=2; k<=Math.floor(N/3); k++) acf=Math.max(acf,lagR(k));
    return {
      ar1_r2:square(lagR(1)),
      linear_trend_r2:square(r(t,a)),
      spectral_peak_ratio:Math.max(...p),
      spectral_flatness:Math.exp(mean(p.map(x=>Math.log(Math.max(EPS,x)))))/mean(p.map(x=>Math.max(EPS,x))),
      acf_periodic_peak:acf,
      spectral_entropy:clamp(-sum(p.map(x=>x*Math.log(x+EPS)))/Math.log(p.length),0,1)
    };
  }

  // Generated with tests/lab.py --print-data. Five separate three-channel datasets.
  const matrix = {"names":["Cycles","Delayed","Drift","Bursts","Noise"],"axes":["sampling_irregularity","noise_contamination","predictability","drift_nonstationarity","trendness","rhythmicity","complexity","nonlinearity_chaoticity","eventness_burstiness","regime_switching","coupling_networkedness","heterogeneity"],"values":[[0.0,0.01211237,0.956174239,0.167332215,0.599288273,0.979599972,0.61310486,0.004391795,0.207341646,0.106102946,0.601623898,0.013521509],[0.0,0.012872645,0.959704615,0.165464852,0.569558328,0.982558319,0.617602338,0.004277872,0.207341646,0.105048673,0.611814825,0.018301556],[0.0,0.208611697,0.541248846,0.259884236,0.570483941,0.521487267,0.625644998,0.000136086,0.212916997,0.224109368,0.684459163,0.016958124],[0.0,0.619735865,0.086934582,0.325144361,0.213746388,0.13386091,0.643640125,0.652986748,0.580513466,0.235700924,0.106310904,0.099148822],[0.0,0.632067074,0.091853154,0.253512824,0.161223533,0.13947803,0.747256013,0.572976562,0.369565836,0.231409549,0.10711973,0.073172803]],"scores":[[1.0,0.995043087,0.881871393,0.614266953,0.633911229],[0.995043087,1.0,0.884881739,0.615937997,0.635582273],[0.881871393,0.884881739,1.0,0.717880397,0.736462771],[0.614266953,0.615937997,0.717880397,1.0,0.952277399],[0.633911229,0.635582273,0.736462771,0.952277399,1.0]]};
  if (typeof module !== "undefined" && module.exports) {
    module.exports={initial,neutral,signals,distances,profile,matrix};
    return;
  }

  const root=document.getElementById("lab");
  if (!root) return;
  const $=id=>document.getElementById("et-"+id);
  const tabs=Array.from(root.querySelectorAll('[role="tab"]'));
  const methods=Array.from(root.querySelectorAll('[data-method]'));
  const sliders=Array.from($("sliders").querySelectorAll("input"));
  const state={
    params:{...initial}, standard:false, tab:"signals",
    method:"sbd", index:96, feature:"acf_periodic_peak", pair:[0,3]
  };
  const fmt=(v,d=3)=>Number(v.toFixed(d)).toFixed(d).replace("-","−");
  const A="#3164d4", B="#d86a36";
  const line=(x,y,X,Y,style="")=>`<line x1="${x}" x2="${X}" y1="${y}" y2="${Y}" ${style}/>`;
  const dot=(x,y,color,r=4)=>`<circle cx="${x}" cy="${y}" r="${r}" fill="${color}" stroke="white" stroke-width="1.5"/>`;
  const text=(x,y,s,align="middle",style="")=>`<text x="${x}" y="${y}" text-anchor="${align}" ${style}>${s}</text>`;
  const svg=(w,h,s)=>`<svg width="100%" viewBox="0 0 ${w} ${h}" aria-hidden="true">${s}</svg>`;
  const poly=(data,x,y,color,width=2.3)=>`<polyline points="${data.map((v,i)=>`${x(i).toFixed(2)},${y(v).toFixed(2)}`).join(" ")}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"/>`;
  let chart;
  const plot=$("plot");
  function plotSignals(a,b) {
    const w=plot.clientWidth, h=plot.clientHeight;
    if (!w || !h) return;
    const left=w<510?39:46, right=w-14, top=12, bottom=h-43;
    const limit=Math.ceil(Math.max(...a.map(Math.abs),...b.map(Math.abs))*2)/2;
    const x=i=>left+i*(right-left)/(N-1);
    const y=v=>top+(limit-v)*(bottom-top)/(2*limit);
    const ticks=w>550?8:4;
    let axes=text((left+right)/2,h-3,"Sample index");
    for (let i=0;i<=ticks;i++) {
      const k=i*(N-1)/ticks;
      axes+=line(x(k),top,x(k),bottom)+text(x(k),bottom+21,k);
    }
    for (let j=-2;j<=2;j++) {
      const v=j*limit/2;
      axes+=line(left,y(v),right,y(v),j===0?'class="et-zero"':"")+text(left-9,y(v)+4,String(v).replace("-","−"),"end");
    }
    const matches=a.every((v,i)=>Math.abs(v-b[i])<EPS);
    plot.innerHTML=svg(w,h,`<g class="et-gridlines">${axes}</g>${poly(a,x,y,A,matches?5:2.45)}${poly(b,x,y,B,matches?2:2.35)}<g id="et-cursor"></g>`);
    chart={a,b,x,y,left,right,top,bottom,w};
    inspect(state.index,document.activeElement===plot);
  }
  function inspect(index,visible=true) {
    if (!chart) return;
    const {a,b,x,y,top,bottom,w}=chart;
    const i=state.index=clamp(index,0,N-1);
    const px=x(i);
    plot.setAttribute("aria-valuenow",i);
    plot.setAttribute("aria-valuetext",`Sample ${i}, A ${fmt(a[i])}, B ${fmt(b[i])}`);
    const tx=px+122>w?px-120:px+12;
    $("cursor").innerHTML=visible?[
      line(px,top,px,bottom,'stroke="#64748b" stroke-dasharray="4 3"'),
      dot(px,y(a[i]),A,5),dot(px,y(b[i]),B,5),
      `<g transform="translate(${tx},${top})"><rect width="108" height="77" rx="6" fill="#fff" stroke="#cdd7e5"/>`,
      text(12,19,`Sample ${i}`,"start"),
      text(12,42,`A   ${fmt(a[i])}`,"start",'fill="#2455bf" font-weight="600"'),
      text(12,62,`B   ${fmt(b[i])}`,"start",'fill="#aa4920" font-weight="600"'),"</g>"
    ].join(""):"";
  }
  function pointer(e) {
    if (!chart) return;
    const offset=e.clientX-plot.getBoundingClientRect().left;
    inspect(Math.round((offset-chart.left)/(chart.right-chart.left)*(N-1)));
  }
  plot.addEventListener("pointermove",pointer);
  plot.addEventListener("pointerdown",pointer);
  plot.addEventListener("pointerleave",()=>inspect(state.index,document.activeElement===plot));
  plot.addEventListener("focus",()=>inspect(state.index));
  plot.addEventListener("blur",()=>inspect(state.index,false));
  plot.addEventListener("keydown",e=>{
    const i=state.index, move={ArrowRight:i+1,ArrowUp:i+1,ArrowLeft:i-1,ArrowDown:i-1,Home:0,End:N-1,PageUp:i+10,PageDown:i-10};
    if (Object.hasOwn(move,e.key)) {
      e.preventDefault();
      inspect(move[e.key]);
    } else if(e.key==="Escape") inspect(i,false);
  });

  function showDistances(a,b) {
    const d=distances(a,b);
    methods.forEach(btn=>{
      const name=btn.dataset.method;
      btn.querySelector("strong").textContent=fmt(d[name]);
      btn.setAttribute("aria-pressed",name===state.method);
    });
    const shift=Math.abs(d.lag);
    const interpretation=d.lag===0?"The strongest match occurs at zero lag.":
      `The strongest match shifts B ${shift} sample${shift===1?"":"s"} ${d.lag<0?"left":"right"}.`;
    const help={
      rmse:"RMSE measures the typical pointwise error. A shift can separate two peaks even when they have the same shape.",
      dtw:"Dynamic time warping allows local shifts. The distance sums absolute differences along an optimal path and divides by both lengths combined.",
      sbd:`${interpretation} Shape distance is one minus the peak normalized cross-correlation.`,
      spectrum:"This distance compares the first 32 normalized power coefficients. A change in timing can leave the spectrum nearly unchanged."
    };
    $("definition").textContent=help[state.method];
  }


  const features={
    ar1_r2:["AR(1) R²","How much variation does a linear regression on the preceding sample explain? A high value can also arise from a slow trend."],
    acf_periodic_peak:["Lag peak","Largest positive correlation at lags 2 to 64. Inspect the curves before inferring a cycle, since smooth trends also give high values."],
    spectral_peak_ratio:["Peak power","Fraction of detrended spectral power in the strongest nonzero bin. A narrow, regular oscillation can concentrate power here."],
    spectral_entropy:["Entropy","Normalized entropy across nonzero frequency bins after detrending. A larger value means the power spreads across more bins."],
    spectral_flatness:["Flatness","Geometric mean divided by arithmetic mean of the detrended power spectrum. A flat spectrum approaches one."],
    linear_trend_r2:["Trend R²","Fraction of variation explained by a straight line fitted against sample index. Rising and falling lines can both score highly."]
  };
  function showStructure(a,b) {
    const x=profile(a), y=profile(b), keys=Object.keys(features);
    const p=(i,v)=>{
      const angle=i*TAU/keys.length;
      return [180+103*v*sin(angle),133-103*v*cos(angle)];
    };
    function shapeAt(values,color,style) {
      const points=keys.map((k,i)=>p(i,values[k]));
      return `<polygon points="${points.join(" ")}" fill="${color}" fill-opacity=".10" stroke="${color}" stroke-width="2.4" ${style}/>`
        + points.map(([cx,cy])=>dot(cx,cy,color,4)).join("");
    }
    const rings=[1,.75,.5,.25].map(v=>`<polygon points="${keys.map((k,i)=>p(i,v)).join(" ")}" stroke="#c6d3e2" fill="none"/>`).join("");
    const axes=keys.map((k,i)=>{
      const [cx,cy]=p(i,1.1);
      const align=cx<178?"end":cx>182?"start":"middle";
      return line(180,133,...p(i,1),'stroke="#dce3eb"')+text(cx,cy+4,features[k][0],align);
    }).join("");
    $("radar").innerHTML=svg(360,266,rings+axes+shapeAt(x,A,"")+shapeAt(y,B,'stroke-dasharray="6 3"'));
    if(!$("features").children.length){
      $("features").innerHTML='<div><span>Feature</span><span>A</span><span>B</span></div>'+
        keys.map(k=>`<button type="button" data-feature="${k}"><span>${features[k][0]}</span><span></span><span></span></button>`).join("");
    }
    for(const button of $("features").querySelectorAll("button")){
      const k=button.dataset.feature;
      button.children[1].textContent=fmt(x[k]);
      button.children[2].textContent=fmt(y[k]);
      button.setAttribute("aria-pressed",k===state.feature);
    }
    $("feature-note").textContent=features[state.feature][1];
  }
  $("features").addEventListener("click",e=>{
    const btn=e.target.closest("button");
    if(btn) { state.feature=btn.dataset.feature; render(); }
  });

  function showMatrix(){
    const {names,values,scores,axes}=matrix;
    const [i,j]=state.pair;
    if(!$("matrix").children.length) {
      $("matrix").innerHTML="<div></div>"+names.map((n,k)=>`<div>${n}</div>`).join("")+
        names.map((n,r)=>`<div>${n}</div>`+scores[r].map((s,c)=>{
          const shade=clamp((s-0.60)/0.4,0,1)**0.60;
          const rgb=[238,244,252].map((v,k)=>Math.round(v+([40,83,180][k]-v)*shade));
          const ink=shade>.75?"white":"#0c1f40";
          return `<button type="button" data-row="${r}" data-col="${c}" aria-label="${n} and ${names[c]}, ${fmt(s)}" style="background:rgb(${rgb.join(",")});color:${ink}">${fmt(s)}</button>`;
        }).join("")).join("");
    }
    for(const cell of $("matrix").querySelectorAll("button")) {
      cell.setAttribute("aria-pressed",Number(cell.dataset.row)===i && Number(cell.dataset.col)===j);
    }
    const gaps=axes.map((key,k)=>[key,Math.abs(values[i][k]-values[j][k])]).sort((a,b)=>b[1]-a[1]);
    const heading=`<div class="et-heading">${names[i]} and ${names[j]}</div><strong>${fmt(scores[i][j])}</strong> profile similarity`;
    $("gaps").innerHTML=heading+(i===j?'<p class="et-caption">A dataset has identical profile values to itself. Choose a cell off the diagonal to compare two datasets.</p>':
      '<div class="et-heading">Largest absolute gaps</div>'+gaps.slice(0,3).map(([key,gap])=>{
        const label=key.split("_").join(" / ");
        return `<div class="et-gap">${label[0].toUpperCase()+label.slice(1)}<span>${fmt(gap)}</span></div><meter min="0" max="1" value="${gap}" aria-label="${label}"></meter>`;
      }).join(""));
  }
  $("matrix").addEventListener("click",e=>{
    const btn=e.target.closest("button");
    if(btn){state.pair=[Number(btn.dataset.row),Number(btn.dataset.col)]; showMatrix();}
  });

  const candidates=[
    ["Reference",{}],["Delayed",{shift:8}],["Amplified",{gain:1.65}],
    ["Faster",{frequency:1.17}],["Drifting",{trend:2.5}],["Noisy",{noise:.55}]
  ];
  function showAnalogs(query) {
    const method=$("rank").value;
    const results=candidates.map(([name,params])=>{
      const candidate=signals({...neutral,...params},state.standard)[1];
      const score=distances(query,candidate)[method];
      return {name,candidate,score};
    }).sort((a,b)=>a.score-b.score);
    const max=Math.max(...query.map(Math.abs),...results.map(r=>Math.max(...r.candidate.map(Math.abs))));
    const spark=(v,color)=>poly(v,i=>2+206*i/(N-1),a=>20-a*18/max,color,1.8);
    $("ranking").innerHTML=results.map(({name,candidate,score},i)=>
      `<div><span>${i+1}</span><span>${name}</span>${svg(210,40,spark(candidate,A)+spark(query,B))}<span>${fmt(score)}</span></div>`
    ).join("");
    const nearest=results.filter(r=>Math.abs(r.score-results[0].score)<EPS);
    const result=nearest.length>1?`${nearest.map(r=>r.name).join(", ")} tie for the closest match.`:`${results[0].name} is the closest match.`;
    $("rank-note").textContent=result+" The orange trace is B. Blue traces are candidates. Smaller distances indicate closer matches.";
  }
  $("rank").addEventListener("change",()=>{state.method=$("rank").value; render();});

  function render() {
    if(state.tab==="datasets"){showMatrix(); return;}
    const [a,b]=signals(state.params,state.standard);
    if(state.tab==="signals") {plotSignals(a,b); showDistances(a,b);}
    if(state.tab==="structure") showStructure(a,b);
    if(state.tab==="analogs") showAnalogs(b);
  }
  function updateInputs() {
    for (const el of sliders) {
      const name=el.id.slice(3);
      const v=state.params[name];
      const suffix={gain:"×",shift:Math.abs(v)===1?" sample":" samples",frequency:"×",trend:"",noise:""}[name];
      const label=(v>0 && ["shift","trend"].includes(name)?"+":"")+fmt(v,name==="shift"?0:2)+suffix;
      el.value=v;
      el.style.setProperty("--filled",`${100*(v-el.min)/(el.max-el.min)}%`);
      el.previousElementSibling.textContent=label;
      el.setAttribute("aria-valuetext",label);
    }
    $("rank").value=state.method;
    $("raw").setAttribute("aria-pressed",!state.standard);
    $("std").setAttribute("aria-pressed",state.standard);
    render();
  }
  sliders.forEach(el=>el.addEventListener("input",()=>{
    state.params[el.id.slice(3)]=Number(el.value);
    updateInputs();
  }));
  methods.forEach(btn=>btn.addEventListener("click",()=>{
    state.method=btn.dataset.method;
    updateInputs();
  }));
  $("reset").addEventListener("click",()=>{
    if(state.tab==="datasets") state.pair=[0,3];
    else Object.assign(state,{params:{...initial},index:96,standard:false,method:"sbd",feature:"acf_periodic_peak"});
    updateInputs();
  });
  $("match").addEventListener("click",()=>{
    state.params={...neutral}; updateInputs();
  });
  $("std").addEventListener("click",()=>{state.standard=true; updateInputs();});
  $("raw").addEventListener("click",()=>{state.standard=false; updateInputs();});

  $("download").addEventListener("click",()=>{
    const [a,b]=signals(state.params,state.standard);
    const csv=["sample,A,B", ...a.map((x,i)=>[i,x,b[i]].join(","))].join("\r\n")+"\r\n";
    const url=URL.createObjectURL(new Blob([csv],{type:"text/csv;charset=utf-8"}));
    const link=document.createElement("a");
    link.download="echotime-signals.csv";
    link.href=url;
    link.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
  });

  function activate(id,writeHash=false) {
    const tab=tabs.find(t=>t.id===id);
    if(!tab) return;
    state.tab=id;
    for(const button of tabs){
      button.setAttribute("aria-selected",button===tab);
      button.tabIndex=button===tab?0:-1;
      $(button.id).hidden=button!==tab;
    }
    root.querySelector(".et-grid").hidden=id==="datasets";
    $("download-panel").hidden=id==="datasets";
    const legend=root.querySelectorAll(".et-legend span");
    legend[0].innerHTML=id==="analogs"?"<i></i>Candidates":"<i></i>A<em>Reference</em>";
    legend[1].innerHTML=id==="analogs"?'<i class="et-b"></i>B<em>Query</em>':'<i class="et-b"></i>B<em>Adjusted</em>';
    if(writeHash){
      const hash=id==="signals"?"#lab":"#"+id;
      try { history.replaceState(null,"",hash); } catch { location.hash=hash; }
    }
    updateInputs();
  }
  tabs.forEach((tab,i)=>{
    tab.addEventListener("click",()=>activate(tab.id,true));
    tab.addEventListener("keydown",e=>{
      const next={ArrowRight:(i+1)%tabs.length,ArrowLeft:(i+tabs.length-1)%tabs.length,Home:0,End:tabs.length-1};
      if(Object.hasOwn(next,e.key)){
        e.preventDefault();
        const t=tabs[next[e.key]];
        t.focus();
        activate(t.id,true);
      }
    });
  });
  function followHash(){
    const key=location.hash.slice(1);
    if(key==="lab" || tabs.some(t=>t.id===key)) activate(key==="lab"?"signals":key);
  }
  window.addEventListener("hashchange",followHash);
  new ResizeObserver(()=>{if(state.tab==="signals") plotSignals(...signals(state.params,state.standard));}).observe(plot);
  updateInputs();
  followHash();
})();
