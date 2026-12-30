(() => {
  'use strict';
  const $ = s => document.querySelector(s);
  const menu = $('.menu'), mobile = $('#mobile');
  function setMenu(on) {
    mobile.hidden = !on;
    menu.setAttribute('aria-expanded', String(on));
  }
  menu.onclick = () => setMenu(mobile.hidden);
  matchMedia('(max-width:930px)').addEventListener('change',()=>setMenu(false));

  const icon = $('.ti-brand source, .brand source'), heroCanvas = $('#hero-canvas'), motion = $('.motion');
  const preference = matchMedia('(prefers-reduced-motion:reduce)');
  let motionActive = !preference.matches;
  function setMotion(active, broadcast = false) {
    motionActive = active;
    if (document.documentElement) {
      document.documentElement.dataset.motion = active ? 'running' : 'paused';
    }
    if (icon) icon.media = active ? '(prefers-reduced-motion:no-preference)' : 'not all';
    if (motion) {
      motion.textContent = active ? 'Pause motion' : 'Play motion';
      motion.hidden = preference.matches || (!icon && !heroCanvas);
    }
    if (broadcast) {
      window.dispatchEvent(new CustomEvent('echotime-motion', { detail: { active, source: 'footer' } }));
    }
  }
  function loadMotion() {
    let paused = false;
    try { paused = localStorage.getItem('echo-pause') === '1'; } catch {}
    setMotion(!preference.matches && !paused);
  }
  if (motion) {
    motion.onclick = () => {
      const active = !motionActive;
      setMotion(active, true);
      try { localStorage.setItem('echo-pause', active ? '0' : '1'); } catch {}
    };
  }
  window.addEventListener('echotime-motion', (e) => {
    if (e.detail && e.detail.source === 'footer') return;
    setMotion(Boolean(e.detail && e.detail.active), false);
  });
  preference.addEventListener('change', loadMotion);
  loadMotion();

  const dlg = $('#finder'), input = $('.query input'), matches = $('#matches');
  const clean = value => value.toLowerCase().replace(/[_-]/g,' ');
  const index = [...window.echoIndex,
     ['3D decomposition explorer','Interactive','index.html#explore-3d','3d shape trend spectral derivative dtw rolling chiller fouling lag onset heatwave deepseek btc'],
     ['Industrial AssetOps diagnostics','Interactive','index.html#industrial','assetops chiller hydraulic pump motor bearing fouling actuator lag flatline modbus mcp benchmark'],
     ['Compare signals','Interactive','index.html#lab','gain amplitude delay noise'],
     ['Structural features','Interactive','index.html#structure','radar'],
     ['Dataset similarity matrix','Interactive','index.html#datasets','profile heatmap'],
     ['Analog search','Interactive','index.html#analogs','nearest neighbors']];
  function list() {
    matches.replaceChildren();
    const q = clean(input.value).trim();
    const score = ([name,group,,keywords]) => {
      const title = clean(name);
      if (!q) return group === 'Guide' ? 2 : 0;
      if (title === q) return 8;
      if (title.startsWith(q)) return 6;
      if (title.includes(q)) return 4;
      return q.split(/\s+/).every(term => clean(name+' '+group+' '+keywords).includes(term)) ? 1 : 0;
    };
    const hits = index.filter(r=>score(r)>0).sort((a,b)=>score(b)-score(a)).slice(0,25);
    for (const [name,group,url] of hits) {
      const a = document.createElement('a'), kind = document.createElement('span');
      kind.textContent = group;
      a.href=url; a.append(name,kind);
      a.onclick=()=>dlg.close();
      matches.append(a);
    }
    if (!hits.length) matches.innerHTML='<p>No results. Try “lag”, “profile” or “DTW”.</p>';
    matches.scrollTop = 0;
  }
  function show() {
    setMenu(false);
    dlg.showModal(); input.value=''; list(); input.focus();
  }
  $('.find').hidden=false;
  $('.find').onclick=show;
  $('.query button').onclick=()=>dlg.close();
  input.oninput=list;
  dlg.addEventListener('click',e=>{ if(e.target===dlg) dlg.close(); });
  document.addEventListener('keydown', e=>{
    if ((e.metaKey||e.ctrlKey) && e.key.toLowerCase()==='k') {
      e.preventDefault(); if(!dlg.open) show(); else dlg.close(); return;
    }
    if (e.key==='Escape' && !mobile.hidden) { setMenu(false);menu.focus(); }
    if (!dlg.open) return;
    const current = document.activeElement;
    if (e.key==='Enter' && current===input) { e.preventDefault();matches.firstElementChild?.click(); }
    if (e.key==='ArrowDown'||e.key==='ArrowUp') {
      e.preventDefault();
      const options=[input,...matches.querySelectorAll('a')];
      options[(options.indexOf(current)+(e.key==='ArrowDown'?1:-1)+options.length)%options.length].focus();
    }
  });

  function highlight(code) {
    const text = code.textContent, tokens = /(#.*)|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|\b(import|from|as|def|for|in|if|else|True|False|None|return|with|print|assert)\b|(\b\d+\.?\d*\b)|(\b[a-zA-Z_]\w*)(?=\()/g;
    let start=0;
    code.replaceChildren();
    for (const match of text.matchAll(tokens)) {
      const span=document.createElement('span');
      span.className='token-'+['comment','str','key','num','fn'][match.slice(1).findIndex(v=>v!==undefined)];
      span.textContent=match[0];
      code.append(text.slice(start,match.index),span);start=match.index+match[0].length;
    }
    code.append(text.slice(start));
  }
  document.querySelectorAll('pre > code[class^=language-]').forEach(code=>{
    const box=document.createElement('div'), bar=document.createElement('div'), copy=document.createElement('button');
    const pre=code.parentNode, lang=code.className.slice(9), text=code.textContent;
    pre.before(box);box.className='codebox';bar.className='codehead';pre.tabIndex=0;
    bar.append(({python:'Python',bash:'Terminal',bibtex:'BibTeX'})[lang]||lang,copy);
    copy.textContent='Copy';copy.type='button';copy.setAttribute('aria-live','polite');
    box.append(bar,pre);
    if (lang==='python') highlight(code);
    copy.onclick=async()=>{
      try { await navigator.clipboard.writeText(text);copy.textContent='Copied'; }
      catch {
        const range=document.createRange();range.selectNodeContents(code);
        const sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);
        copy.textContent='Press Ctrl/Cmd + C';
        try { if (document.execCommand('copy')) {copy.textContent='Copied';sel.removeAllRanges();} } catch {}
      }
      setTimeout(()=>{copy.textContent='Copy';},2300);
    };
  });
  const filter=$('#apifilter');
  if(filter) {
    const all=[...document.querySelectorAll('.symbols details')];
    filter.oninput=()=>{
      let count=0;
      for (const item of all) {
        item.hidden=!clean(item.id.slice(7)).includes(clean(filter.value.trim()));
        if(!item.hidden) count++;
      }
      $('#api-count').textContent=count+' of '+all.length+' public names';
    };
    function reveal() {
      const node=document.getElementById(location.hash.slice(1));
      if(!node || node.tagName!=='DETAILS') return;
      filter.value='';filter.oninput();node.open=true;node.scrollIntoView();
    }
    window.addEventListener('hashchange',reveal);
    filter.oninput();reveal();
  }
})();
