(() => {
  "use strict";
  const $=id=>document.getElementById(id);
  const {data,arrays}=window.echoStates;
  const vec=ref=>arrays[ref.$array];
  const transform=$('change'), range=$('amount'), panel=$('curves');
  const defaults={warp:'dtw',shift:'sbd',spike:'lcss',phase:'dft',gain:'zrmse',offset:'rmse',reversal:'acf'};
  const names={rmse:'RMSE',zrmse:'Standardized RMSE',pearson:'Pearson r',sbd:'Shape distance',dtw:'Banded DTW',derivative:'First differences',dft:'Fourier magnitudes',acf:'Autocorrelation',paa:'Block means',sax:'SAX lower bound',lcss:'LCSS similarity'};
  let active='dtw';
  data.perturbations.forEach(p=>transform.add(new Option(p.title,p.id)));
  const buttons = data.methods.map(m=>{
    const button=document.createElement('button');
    button.type='button';
    button.innerHTML='<span>'+names[m.id]+(m.direction==='lower'?' ↓':' ↑')+'</span><b></b>';
    button.onclick=()=>{active=m.id;render();};
    $('readings').append(button);
    return button;
  });
  function figure(a,b,axis,label,xlabel,pairs) {
    const series=[...a,...b].filter(Number.isFinite);
    const hi=Math.max(...series),lo=Math.min(...series);
    const width=Math.max(310,panel.clientWidth),height=pairs?234:180;
    const left=48,end=width-18;
    const px=i=>left+i/(a.length-1)*(end-left);
    const py=(value,k)=>15+(hi-value)/Math.max(hi-lo,1e-12)*(pairs?74:height-48)+(pairs?k*107:0);
    let s='<svg viewBox="0 0 '+width+' '+height+'" role="img" aria-label="'+label+'"><title>'+label+'</title>';
    const line=(x,y,X,Y,c)=>'<path stroke="'+c+'" d="M'+x+' '+y+'L'+X+' '+Y+'"/>';
    const text=(x,y,word,anchor)=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+word+'</text>';
    for(let k=0;k<(pairs?2:1);k++){
      for(const v of [hi,(lo+hi)/2,lo]) {
        const y=py(v,k);
        s+=line(left,y,end,y,'#e2e9f0')+text(left-7,y+4,v.toFixed(2),'end');
      }
    }
    for(let i=0;i<=4;i++){
      const j=Math.round((axis.length-1)*i/4);
      s+=text(px(j),height-9,axis[j],'middle');
    }
    if(pairs) for(const [i,j] of pairs) s+=line(px(i),py(a[i],0),px(j),py(b[j],1),'#afbed2');
    for(const [k,v] of [a,b].entries()){
      const points=v.map((x,i)=>Number.isFinite(x)?(i && Number.isFinite(v[i-1])?'L':'M')+px(i)+' '+py(x,k):'').join('');
      s+='<path stroke="'+(k?'#d86a36':'#3164d4')+'" stroke-width="2.4" stroke-linejoin="round" fill="none" d="'+points+'"/>';
    }
    return '<figure><figcaption>'+label+'</figcaption>'+s+'</svg><div>'+xlabel+'</div></figure>';
  }
  function render() {
    const type=transform.value;
    const state=data.states[type][+range.value];
    $('level').value=range.value+' / 20';
    const parameters=state.parameters.label;
    $('transform').textContent={
      offset:'Add a constant to A. Every observation keeps its original time.',
      gain:'Multiply A by a positive constant. The peak times stay fixed.',
      shift:'Move samples to the right. Samples beyond the end wrap to the beginning.',
      warp:'Advance the middle of the recording while keeping both endpoints fixed.',
      spike:'Add a narrow Gaussian pulse centered on sample 44.',
      phase:'Rotate the phases of the interior Fourier bins and reconstruct the signal.',
      reversal:'Mix A with a reversed copy. At full strength the sample order is reversed.'
    }[type]+'  ('+parameters+')';
    const m=data.methods.find(m=>m.id===active), result=state.methods[active];
    buttons.forEach((btn,i)=>{
      const id=data.methods[i].id;
      btn.setAttribute('aria-pressed',String(id===active));
      const value=state.methods[id].value;
      btn.lastElementChild.textContent=(Math.abs(value)<.00005?0:value).toFixed(4);
    });
    const pairs=m.kind==='alignment' ? vec(result.pairs) : null;
    panel.innerHTML='<div class="ex-key"><span>A · Reference</span><span>B · Transformed</span></div>'+
      figure(vec(data.x),vec(state.y),vec(data.methods[0].axis),'Signal amplitude','Sample index')+
      figure(vec(m.a),vec(result.b),vec(m.axis),pairs?'Matched samples · A above B':m.ylabel,m.xlabel,pairs);
    $('observation').textContent={
      offset:'An offset changes every reading by the same amount. Subtracting the mean from each series removes the difference.',
      gain:'Increasing the gain leaves the standardized signals identical. Raw RMSE still measures the difference in their amplitudes.',
      shift:'Samples that pass the end wrap to the beginning. Fourier magnitudes stay fixed. A linear lag can lose matches at the boundaries.',
      warp:'The gray links in the DTW view show which samples match. A time warp can repeat a sample to match a slower passage in the other recording.',
      spike:'A brief pulse can dominate pointwise error. A tolerance rule can leave some samples unmatched.',
      phase:'The frequency magnitudes stay fixed, yet the peaks move. Compare the Fourier row with RMSE as you change the phase.',
      reversal:'At full strength the samples run in reverse order. Fourier magnitudes and autocorrelations agree even when individual readings differ.'
    }[type];
    const caution={
      rmse:'A fixed offset counts as an error at every sample, even if both curves have the same shape.',
      zrmse:'Standardization removes a positive gain and offset. Differences in timing remain. Both series here have nonzero variance.',
      pearson:'The correlation measures association. With population standard deviations, the squared standardized RMSE equals 2(1 − r) up to rounding.',
      sbd:'The lag search pads out-of-range samples with zeros. Fewer samples overlap at large lags, while the denominator still uses both complete signals.',
      dtw:'The result is the square root of the accumulated squared cost. A band of eight samples limits how far any point can move.',
      derivative:'Here RMSE compares first differences at the same sample indices. Narrow events and noise can both increase the error.',
      dft:'Each of the 33 Fourier magnitudes has equal weight. This comparison discards phase and uses no correction for the omitted negative frequencies.',
      acf:'At large lags fewer samples overlap. The adjusted autocorrelation can exceed one in magnitude. A circular shift can change the estimate at the boundaries.',
      paa:'This is Euclidean distance between block means. A lower bound on the original Euclidean distance would also include the square root of the block length.',
      sax:'Adjacent symbol intervals touch, so their minimum separation is zero. Different symbol strings can therefore have zero MINDIST.',
      lcss:'The tolerance is in the original amplitude units. Skipping a brief event can leave the matched fraction high.'
    };
    const definition=$('definition');
    definition.replaceChildren();
    for (const [tag,text] of [['h3',m.title],['code',m.formula],['p',m.parameters.replaceAll('; ', ' · ')],['p',result.detail?.replaceAll('; ', ' · ')],['p',caution[active]]]) {
      if(text){ const node=document.createElement(tag);node.textContent=text;definition.append(node); }
    }
  }
  function setType(type) {
    transform.value=type;
    active=defaults[type];
    render();
  }
  function route() {
    const id=location.hash.slice(1);
    setType(Object.hasOwn(defaults,id)?id:'warp');
  }
  range.oninput=render;
  transform.onchange=()=>{setType(transform.value);location.hash=transform.value;};
  $('save').onclick=()=>{
    const type=transform.value;
    const state=data.states[type][+range.value];
    const payload={provenance:data.provenance,x:data.x,change:data.perturbations.find(p=>p.id===type),definitions:data.methods,state};
    const json=JSON.stringify(payload,(_,v)=>v && v.$array!==undefined?vec(v):v,2);
    const url=URL.createObjectURL(new Blob([json],{type:'application/json'}));
    const a=document.createElement('a');
    a.download='echotime-'+type+'-'+state.level+'.json';a.href=url;a.click();
    setTimeout(()=>URL.revokeObjectURL(url),10000);
  };
  window.addEventListener('resize',render);
  window.addEventListener('hashchange',route);
  route();
})();
