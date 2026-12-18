(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const data = window.echoCatalog.methods;
  const labels = {native:'Report components', 'lock-step':'Pointwise',sliding:'Shifts',elastic:'Elastic','feature-based':'Features','model-based':'Models',kernel:'Kernels',embedding:'Embeddings'};
  const defs = {reference:'Reference example',protocol:'Protocol',echotime:'EchoTime calculation'};
  const panel=$('method-panel'), list=$('methods'), query=$('method-search'), family=$('family'), scope=$('scope');
  const links=Array.from(list.children);
  for(const [value,text] of Object.entries(labels)) family.add(new Option(text,value));
  function el(tag, text, cls) {
    const n=document.createElement(tag);
    if(text) n.textContent=text;
    if(cls) n.className=cls;
    return n;
  }
  function show(i) {
    const m=data[i];
    links.forEach(a=>a.removeAttribute('aria-current'));
    panel.replaceChildren();
    if (!m) {
      panel.append(el('p','No method matches these filters. Try a shorter name or choose another family.'));
      return;
    }
    links[i].setAttribute('aria-current','true');
    const title=el('div',null,'method-label');
    title.append(el('span',labels[m.family]),el('span',defs[m.definition]));
    const figure=el('figure'), img=el('img'), control=el('button','Play steps'), caption=el('figcaption');
    const src = 'assets/method-animations/media/'+m.id;
    img.src=src+'.png';img.width=1000;img.height=650;
    img.alt=m.title+' on synthetic inputs. The steps and computed result follow.';
    control.type='button';
    control.onclick=()=>{
      const play=img.src.endsWith('.png');
      img.src=src+(play?'.gif':'.png');
      control.textContent=play?'Show still figure':'Play steps';
    };
    const score = m.result.value;
    const value=typeof score==='number' ? Number(score.toPrecision(7)) : String(score);
    caption.append(control,el('span',m.result.label+' = '+value));
    figure.append(img,caption);
    panel.append(title,el('h2',m.title),figure);
    const steps=el('ol');
    for(const text of m.steps_en) steps.append(el('li',text));
    const formula=el('p',null,'formula');formula.append(el('code',m.formula));
    panel.append(formula,steps);
    if (m.definition==='echotime') {
      const hint=el('p');
      if (m.family==='native') {
        const group=m.id.endsWith('_similarity')?'component_scores':'reference_metrics';
        hint.append('Read this value from ',el('code','report.'+group+'["'+m.echotime_api+'"]'),'.');
      }
      else {
        const a=el('a','echotime.'+m.echotime_api);
        a.href='api.html#export-'+m.echotime_api;
        hint.append('Python function',document.createTextNode('  '),a);
      }
      panel.append(hint);
    }
    const limits=el('ul');
    for(const text of m.caveats_en) limits.append(el('li',text));
    panel.append(el('h3','Interpretation'),limits);
    const params=el('details'), pre=el('pre', JSON.stringify(m.parameters,null,2));
    params.append(el('summary','Example parameters'),pre);
    const sources=el('ul');
    for(const src of m.sources) {
      const link=el('a',src.label);link.href=src.url;
      const item=el('li');item.append(link);sources.append(item);
    }
    const zh=el('details'), body=el('div'), zhSteps=el('ol');
    body.lang='zh';zhSteps.lang='zh';
    m.steps_zh.forEach(s=>zhSteps.append(el('li',s)));
    const zhTitle=el('summary','中文说明');zhTitle.lang='zh';
    body.append(el('p',m.intro_zh),zhSteps,el('p',m.caveats_zh.join('')));
    zh.append(zhTitle,body);
    panel.append(params,zh,el('h3','Sources'),sources);
  }
  function update(route=false) {
    const term=query.value.trim().toLowerCase().replaceAll('_',' ');
    const visible=[];
    data.forEach((m,i)=>{
      const name=[m.title,m.id,m.echotime_api].join(' ').toLowerCase().replaceAll('_',' ');
      links[i].hidden=!!((family.value && m.family!==family.value) ||
                         (scope.value && m.definition!==scope.value) || !name.includes(term));
      if (!links[i].hidden) visible.push(i);
    });
    $('total').textContent=visible.length+' of '+data.length+' methods';
    const selected=links.findIndex(a=>a.hash===location.hash);
    const index=visible.includes(selected)?selected:visible[0];
    show(index);
    if(route && index!==undefined) list.scrollTop=links[index].offsetTop-list.clientHeight/3;
  }
  function route() {
    const link=links.find(a=>a.hash===location.hash);
    if(link && link.hidden) family.value=scope.value=query.value='';
    update(true);
  }
  for (const input of [query,scope,family]) input.oninput=()=>{list.scrollTop=0;update();};
  window.addEventListener('hashchange',route);
  const params = new URLSearchParams(location.search);
  const initFam = params.get('family');
  if (initFam && Object.hasOwn(labels, initFam)) family.value = initFam;
  const initQ = params.get('q');
  if (initQ) query.value = initQ;
  route();
})();
