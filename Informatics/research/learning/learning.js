'use strict';
(() => {
  const source=document.getElementById('learning-data');
  if(!source)return;
  const data=JSON.parse(source.textContent);
  const esc=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt=value=>Number(value).toLocaleString('en',{maximumFractionDigits:2});
  function renderChart(card){
    const study=data.studies.find(s=>s.id===card.dataset.study);
    const metric=study.metrics[Number(card.querySelector('[data-metric]')?.value||0)];
    const values=metric.values;
    const comparison=Number(card.querySelector('[data-comparator]')?.value||0);
    const baseline=values[comparison],last=values[values.length-1];
    let headline,caption;
    if(metric.mode==='reported'){headline='22.3–26.6%';caption='reported average HSCL-25 improvements';}
    else if(metric.mode==='absolute'){headline=fmt(last.value)+' '+metric.unit;caption=metric.label+' · '+last.label;}
    else{const percent=(last.value-baseline.value)/baseline.value*100;headline=(percent>=0?'+':'−')+Math.abs(percent).toFixed(1)+'%';caption=metric.mode==='prepost'?'change from the baseline mean':'difference versus '+baseline.label;}
    const max=Math.max(...values.map(v=>v.value))*1.08;
    const bars=values.map(v=>`<div class="bar-row"><div><span>${esc(v.label)}</span><strong>${fmt(v.value)} <small>${esc(metric.unit)}</small></strong></div><div class="bar-track"><span style="width:${(v.value/max*100).toFixed(3)}%"></span></div></div>`).join('');
    const label=metric.label+': '+values.map(v=>v.label+' '+v.value+' '+metric.unit).join('; ');
    card.querySelector('.chart-output').innerHTML=`<div class="chart-headline">${esc(headline)}</div><p class="chart-caption">${esc(caption)}</p><div class="bars" role="img" aria-label="${esc(label)}">${bars}</div><p class="statistic">${esc(metric.test)}</p><p class="chart-note">${esc(metric.note)}</p>`;
  }
  document.querySelectorAll('[data-metric],[data-comparator]').forEach(select=>select.addEventListener('change',()=>renderChart(select.closest('[data-study]'))));
  document.querySelectorAll('[data-tuning]').forEach(button=>button.addEventListener('click',()=>{
    const value=Number(button.dataset.tuning);
    document.querySelectorAll('[data-tuning]').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
    document.getElementById('a4-value').textContent=value;
    document.getElementById('c5-value').textContent=(value*Math.pow(2,3/12)).toFixed(2);
    document.querySelectorAll('[data-note]').forEach(note=>note.textContent=(value*Math.pow(2,Number(note.dataset.note)/12)).toFixed(2));
  }));
  function filterSystem(id){
    const system=data.systems.find(s=>s.id===id);
    let count=0;
    document.querySelectorAll('[data-study]').forEach(card=>{card.hidden=!!id&&card.dataset.system!==id;if(!card.hidden)count++;});
    document.querySelectorAll('[data-system-filter]').forEach(button=>button.setAttribute('aria-pressed',String(button.dataset.systemFilter===id)));
    document.getElementById('publication-count').textContent=id?`${count} ${count===1?'publication':'publications'} · ${system.title}`:'Showing all 12 publications';
    document.getElementById('atlas-description').innerHTML=system?`<h3>${esc(system.title)}</h3><p>${esc(system.text)}</p>`:'<h3>Follow a question.</h3><p>Explore human observations, cellular experiments, hearing science and research methods within the same twelve-publication collection.</p>';
  }
  document.querySelectorAll('[data-system-filter]').forEach(button=>button.addEventListener('click',()=>filterSystem(button.getAttribute('aria-pressed')==='true'?'':button.dataset.systemFilter)));
  document.getElementById('show-all').addEventListener('click',()=>filterSystem(''));
})();
