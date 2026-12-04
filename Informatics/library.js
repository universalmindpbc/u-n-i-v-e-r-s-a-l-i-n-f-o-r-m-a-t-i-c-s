'use strict';
(() => {
  const $ = selector => document.querySelector(selector);
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const safeURL = value => { try { const url = new URL(value, location.href); return ['https:', 'http:'].includes(url.protocol) ? url.href : '#'; } catch { return '#'; } };
  const normalize = value => String(value ?? '').normalize('NFKC').toLowerCase().replace(/interleukin[\s-]*6|il[\s-]+6/g, 'il6').replace(/oxytocin receptor/g, 'oxtr').replace(/serotonin transporter/g, 'slc6a4').replace(/glucocorticoid receptor/g, 'nr3c1').replace(/[^\p{L}\p{N}+]+/gu, ' ').trim();
  const model = globalThis.UniversalResearchModel;
  const communityModel = globalThis.UniversalResearchCommunities;
  let approvedDV = null, approvedYouth = null;
  let communityData = {taxonomy:[],records:[]};
  let ageData = {taxonomy:[],records:[]};
  let publicationAccess = {}, clinicalConditions = {}, fullTextAccess = {};
  const multi = globalThis.ResearchMultiSelect;
  const params = new URLSearchParams(location.search);
  const collections = ['sound', 'vision', 'language', 'general', 'all'];
  const fields = ['query', 'topic', 'journal', 'category', 'physiology', 'target', 'condition', 'community', 'age', 'kind', 'period', 'trust', 'jadad', 'sort'];
  let collection = collections.includes(params.get('collection')) ? params.get('collection') : ['target','gene','record','query','condition','community','age','calibration'].some(key => params.has(key)) ? 'all' : 'sound';
  let view = params.get('view') === 'search' || !['sound','vision','language','general'].includes(collection) || ['target','gene','query','condition','community','age','calibration'].some(key => params.has(key)) ? 'search' : 'chapters';
  let chapterNumber = Number(params.get('chapter')) || 0;
  let edition, editions = {}, records = [], filtered = [], papers = [], pageIndex = 0, articleOpener, loading = true;
  const PAGE_SIZE = 15;
  if (params.get('embedded') === '1') document.body.classList.add('embedded');
  const targets = ['OXTR','OXT','DRD2','SLC6A4','NR3C1','DOCK2','IL6','NMDA','TERRA','NOS3','NAD+','Telomerase','CD38','COL1A1','NOS1','FKBP5','BDNF','CRHR2','TNF','SNCA','FOXP2'];
  $('#target').innerHTML += targets.map(t => `<option>${esc(t)}</option>`).join('');
  const multiFields = fields.filter(key=>!['query','sort'].includes(key));
  multi.init(multiFields);
  function restoreFilters(p) { for (const key of fields) { if (multiFields.includes(key)) multi.set(key,p.getAll(key)); else $('#'+key).value=p.get(key) || (key==='sort' ? 'genomics' : ''); } if(p.has('gene'))multi.set('target',[...multi.values('target'),...p.getAll('gene')]); $('#include-related').checked=p.get('related')==='1'; }
  restoreFilters(params);

  function crosses(score, labelled = false, scope = 'Subchapter') {
    if (!Number.isInteger(score) || score < 1 || score > 3) return '';
    const icon = '<svg viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="9" r="8" fill="#1468a8" stroke="currentColor" stroke-width=".5"/><path d="M7 3.5h4V7h3.5v4H11v3.5H7V11H3.5V7H7z" fill="#fff"/></svg>';
    const design = {1:'peer-reviewed publication',2:'randomized controlled or verified single-blind study',3:'verified double-blind study'};
    const label = `${scope} Trust Factor: ${score} of 3${scope === 'Paper' ? ' · '+design[score] : ''}`;
    return `<span class="trust-score" role="img" aria-label="${label}" title="${label}">${labelled ? '<span class="trust-label">Trust Factor</span>' : ''}${icon.repeat(score)}</span>`;
  }
  function topicCounts(topic) {
    return `<span class="contents-topic-meta"><span class="paper-count">${(topic.id.startsWith('masked-') || topic.id.startsWith('dock2-') || topic.id.startsWith('oxtr-il6-') || topic.id.startsWith('il6-mental-health-')) ? topic.papers.length+' sources' : paperCount(topic.papers)}</span>${crosses(topic.trustScore)}</span>`;
  }
  $('#trust-key').innerHTML = [[3,'At least 3 verified double-blind studies'],[2,'At least 3 randomized or single-blind studies'],[1,'At least 3 peer-reviewed journal articles']].map(([score,label]) => `<div>${crosses(score)}<span>${label}</span></div>`).join('');
  function route(number = 0, topic = '', destination = collection) {
    const url = new URL(location.href);
    for (const key of [...fields, 'record', 'paper', 'gene', 'view', 'chapter', 'calibration', 'related', 'youth']) url.searchParams.delete(key);
    url.searchParams.set('collection', destination);
    if (number) url.searchParams.set('chapter', number);
    url.hash = topic ? 'topic-' + topic : '';
    return url.href;
  }
  function syncURL(push = false) {
    const url = new URL(location.href);
    url.searchParams.delete('youth');
    url.searchParams.set('collection', collection);
    url.searchParams.delete('gene');
    url.searchParams.delete('calibration'); url.searchParams.delete('related');
    if (view === 'chapters') {
      url.searchParams.delete('view');
      if (chapterNumber) url.searchParams.set('chapter', chapterNumber); else url.searchParams.delete('chapter');
      for (const key of fields) url.searchParams.delete(key);
    } else {
      url.searchParams.set('view', 'search'); url.searchParams.delete('chapter'); url.hash = '';
      if ($('#include-related').checked) url.searchParams.set('related','1');
      for (const key of fields) {
        url.searchParams.delete(key);
        const selected = multiFields.includes(key) ? multi.values(key) : [$('#'+key).value];
        for (const value of selected) if(value && !(key==='sort' && value==='genomics'))url.searchParams.append(key,value);
      }
    }
    history[push ? 'pushState' : 'replaceState'](null, '', url);
  }
  const collectionTitle = value => value.charAt(0).toUpperCase()+value.slice(1);
  const quoteText = quote => quote.map(span => span.text).join('');
  const quoteHTML = quote => quote.map(span => span.emphasis ? `<strong>${esc(span.text)}</strong>` : esc(span.text)).join('');
  function evidenceMarkup(evidence) {
    if (!evidence) return '';
    const values = [['Evidence',evidence.evidenceType],['Intervention',evidence.intervention],['Comparison',evidence.comparator],['Participants',evidence.sample],['Measurement',evidence.measurement],['Timing',evidence.timing],['Genes measured',evidence.measuredGenes?.join(', ')],['Pathways / gene sets',evidence.pathways?.join(', ')],['Trial',evidence.trialId]];
    return `<details class="study-methods"><summary>Study methods and measurements</summary><dl>${values.filter(([,value])=>value).map(([label,value])=>`<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`).join('')}</dl>${evidence.relationshipNote ? `<p>${esc(evidence.relationshipNote)}</p>` : ''}</details>`;
  }
  function bibliographyMarkup(paper) {
    if (!paper.bibliography) return '';
    return `<details class="research-bibliography"><summary>Research bibliography</summary><p class="publication">${esc(paper.bibliographyAttribution)}</p>${paper.bibliographyNote ? `<p>${esc(paper.bibliographyNote)}</p>` : ''}${paper.bibliography.map(block => block.kind==='heading' ? `<h5>${esc(block.text)}</h5>` : `<p class="bibliography-reference">${esc(block.text)}</p>`).join('')}</details>`;
  }
  function journalDisplay(publication) {
    const journal = publication.journalLabel || publication.journal || '';
    const id = publication.recordId || publication.id;
    const family = publication.publisherFamily || publicationAccess[id]?.publisherFamily || records.find(record => record.id === id || record.aliases.includes(id))?.publisherFamily;
    return journal && family === 'nature' && !/\bnature\b/i.test(journal) ? `${journal} (Nature Portfolio)` : journal;
  }
  const sourceStatus = entry => ({'metadata-matched':'Metadata matched','metadata-reconciled':'Metadata reconciled','identifier-resolved':'Patent identifier resolved','identifier-conflict':'Identifier conflict','unresolved':'Identity unresolved','documentary-source':'Documentary source'}[entry.metadataStatus] || entry.metadataStatus);
  function sourceProvenanceMarkup(paper) {
    const record = records.find(r => r.id === (paper.recordId || paper.id) || r.aliases.includes(paper.recordId));
    const refs = paper.sourceReferences || record?.sourceReferences || [];
    if (!refs.length) return '';
    return `<details class="source-provenance"><summary>Bibliography provenance · ${refs.map(e=>esc(e.ref)).join(', ')}</summary>${refs.map(e=>`<p><strong>${esc(e.ref)} · ${esc(sourceStatus(e))}</strong><br>${esc(e.sourceType)} · ${esc(e.claimReview)}</p>${e.corrections.map(c=>`<p>${esc(c)}</p>`).join('')}<p class="original-citation"><span class="eyebrow">Original bibliography wording · not independently appraised</span><br>${esc(e.originalCitation)}</p><p><a href="${esc(safeURL(e.sourceURL))}" target="_blank" rel="noopener noreferrer">Notion source ↗</a>${e.metadataURL ? ` · <a href="${esc(safeURL(e.metadataURL))}" target="_blank" rel="noopener noreferrer">Metadata record ↗</a>` : ''}</p>`).join('')}${record?.relatedVersions?.length ? `<p>Related publication versions: ${record.relatedVersions.map(v=>`<button class="text-button" data-record="${esc(v.recordId)}">${esc(v.ref)}</button>`).join(' · ')}</p>` : ''}</details>`;
  }
  function timelineMarkup(chapter) {
    if (!chapter.timeline) return '';
    return `<details class="technology-history"><summary>Technology timeline · ${chapter.timeline.length} milestones</summary><p>Historical descriptions from the patent bibliography; capability appraisal remains pending.</p><ol class="technology-timeline">${chapter.timeline.map(row=>`<li><span class="timeline-year">${esc(row.year)}</span><div><h4>${esc(row.entity)}</h4><p class="publication">${esc(row.technologyClass)}</p><p>${esc(row.description)}</p>${row.spectralBand ? `<p>${esc(row.spectralBand)}</p>` : ''}${row.correctionNote ? `<p class="summary-limitation">${esc(row.correctionNote)}</p>` : ''}<button class="text-button" data-record="${esc(row.recordId)}">${row.sourceReferences.map(esc).join(' · ')} →</button></div></li>`).join('')}</ol></details>`;
  }
  function sourceRegisterMarkup(chapter) {
    if (!chapter.sourceRegister) return '';
    return `<section class="source-register" id="chapter-source-register" aria-labelledby="source-register-heading"><p class="eyebrow">Complete bibliography</p><h3 id="source-register-heading">Source register</h3><p>229 non-patent entries · 11 patent entries. Repeated citations share publication records. The original numbering ends at 222, includes lettered references and has no NPL-111 entry.</p><p>Source annotations remain attributed bibliography wording. A metadata match confirms identity, not the scientific claim or strength of evidence.</p><p class="register-downloads"><a href="${esc(chapter.registerDownloads.json)}" download>Download JSON ↓</a><a href="${esc(chapter.registerDownloads.csv)}" download>Download CSV ↓</a></p><div class="register-controls"><label>Find a reference<input id="source-register-query" type="search" placeholder="Reference ID, title or author" autocomplete="off"></label><label>Source group<select id="source-register-type"><option value="">All 240 entries</option value="NPL">Non-patent literature</option><option value="PAT">Patents</option><option value="review">Identity review pending</option></select></label></div><p id="source-register-count" role="status">240 entries</p><div class="register-entries">${chapter.sourceRegister.map(e=>`<details data-source-reference="${esc(e.ref)}" data-review="${['unresolved','identifier-conflict'].includes(e.metadataStatus)}" data-search="${esc(normalize([e.ref,e.title,e.originalCitation,e.originalSection].join(' ')))}"><summary><span class="reference-id">${esc(e.ref)}</span> ${esc(e.title)}</summary><p>${esc(e.sourceType)} · ${esc(sourceStatus(e))}<br>${esc(e.claimReview)}</p><p class="publication">${esc(e.originalSection)} · ${esc(e.role)}</p>${e.corrections.map(c=>`<p>${esc(c)}</p>`).join('')}<p class="original-citation"><span class="eyebrow">Original bibliography wording · not independently appraised</span><br>${esc(e.originalCitation)}</p><p><button class="text-button" data-record="${esc(e.recordId)}">Open source details →</button> · <a href="${esc(safeURL(e.publicationURL))}" target="_blank" rel="noopener noreferrer">${['unresolved','identifier-conflict','documentary-source'].includes(e.metadataStatus) ? 'Original source link' : 'Public record'} ↗</a> · <a href="${esc(safeURL(e.sourceURL))}" target="_blank" rel="noopener noreferrer">Notion bibliography ↗</a></p></details>`).join('')}</div></section>`;
  }
  function filterSourceRegister() {
    const query = $('#source-register-query');
    if (!query) return;
    const raw = query.value.trim(), terms = normalize(raw).split(' ').filter(Boolean), type = $('#source-register-type').value;
    const exactRef = /^(?:NPL|PAT)[- ]\d+[a-z]?$/i.test(raw) ? raw.toUpperCase().replace(' ','-') : '';
    let count=0;
    document.querySelectorAll('[data-source-reference]').forEach(row=>{
      const match = (!exactRef || row.dataset.sourceReference.toUpperCase()===exactRef) && (exactRef || terms.every(t=>row.dataset.search.includes(t))) && (!type || type==='review' ? !type || row.dataset.review==='true' : row.dataset.sourceReference.startsWith(type+'-'));
      row.hidden=!match;if(match)count++;
    });
    $('#source-register-count').textContent=`${count} ${count===1 ? 'entry' : 'entries'}`;
  }
  document.addEventListener('input',event=>{if(event.target.id==='source-register-query')filterSourceRegister();});
  document.addEventListener('change',event=>{if(event.target.id==='source-register-type')filterSourceRegister();});
  const ageLabel = id => ageData.taxonomy.find(item=>item.id===id)?.label || id;
  function ageMarkup(record) {
    if(!record?.agePopulation)return '';
    const age=record.agePopulation;
    return `<p class="age-population"><strong>Age groups represented:</strong> ${record.ageGroups.map(id=>esc(ageLabel(id))).join(' · ')}${age.youthScope ? `<br>${age.youthScope==='focus' ? 'Focus on young people' : 'Youth included; a youth focus is not established'}` : ''}${age.reportedAges ? `<br><strong>Reported ages:</strong> ${esc(age.reportedAges)}` : ''}${age.ageFit ? `<br><strong>Fit to ages 16–24:</strong> ${esc(age.ageFit.replaceAll('-',' '))}. ${esc(age.youthSourceNote)} ${esc(age.classificationNote)}` : ''}${age.sourceURL ? ` <a href="${esc(safeURL(age.sourceURL))}" target="_blank" rel="noopener noreferrer">Age source ↗</a>` : ''}</p>`;
  }
  const communityLabel = id => communityData.taxonomy.find(item=>item.id===id)?.label || id;
  function communityBadges(record) {
    if (!record?.communityAssessments?.length) return '';
    const selected = multi.values('community');
    const matches = (record.communityMatches || []).filter(item=>item.relation!=='related' || $('#include-related').checked);
    const unique = [...new Map(matches.map(item=>[item.categoryId+':'+item.relation,item])).values()];
    const relevant = selected.length ? unique.filter(item=>selected.includes(item.categoryId)) : unique;
    if (!relevant.length) return '';
    return `<div class="community-tags">${relevant.map(item=>`<span class="community-tag ${esc(item.relation)}">${esc(communityLabel(item.categoryId))}${item.relation==='direct' ? '' : ` · ${item.relation==='related' ? 'Related · inferred' : 'Context'}`}</span>`).join('')}</div>`;
  }
  function approvalMarkup(paper) {
    if (!paper.publicationApproval) return '';
    return `<p class="publication-approval"><strong>${esc(paper.publicationApproval.assessment)}</strong><br>Source access: ${esc(paper.sourceAccess?.level)}. ${esc(paper.publicationApproval.scope)}</p>`;
  }
  function youthRelevanceMarkup(paper) {
    if (!paper.labRelevance) return '';
    const relation={'direct-response':'Direct response to an identified need','inspired-by':'Inspired by relevant evidence',limits:'Limits and open questions'}[paper.labRelevance.relationship];
    return `<details class="study-methods"><summary>Universal Mind Mobile Lab · ${esc(relation)}</summary><p>${esc(paper.labRelevance.implication)}</p><p>${esc(paper.labRelevance.transferLimit)}</p>${paper.institutions?.length ? `<p>Institutional association: ${paper.institutions.map(esc).join(' · ')}. Association is not endorsement or a confirmed partnership.</p>` : ''}<p>Study family: ${esc(paper.studyFamilyId)}. Linked publications are not independent replications.</p></details>`;
  }
  function maskedContribution(paper) {
    const entry=paper.maskedLanguage;
    if (!entry) return '';
    return `<div class="masked-contribution"><p class="eyebrow">${esc(entry.relevance)} · ${esc(entry.quality)}</p><p><strong>Function in the rationale:</strong> ${esc(entry.function)}</p></div>`;
  }
  function maskedIndexEntry(paper) {
    return `<details class="masked-index-entry"><summary><span class="masked-index-title">${esc(paper.title)}</span> ${crosses(paper.paperTrustAssessment?.score,false,'Paper')}<span class="masked-index-meta">${esc(paper.journal)}${paper.year ? ' · '+paper.year : ''} · ${esc(paper.maskedLanguage.quality)}</span><span class="masked-index-role">${esc(paper.maskedLanguage.function)}</span></summary>${paperMarkup(paper)}</details>`;
  }
  function maskedChapterGuide(chapter) {
    return `<div class="masked-guide"><p class="register-downloads"><a href="library-data/masked-language-expansion.json" download>Complete source register · JSON ↓</a><a href="library-data/masked-language-register.csv" download>Source index · CSV ↓</a></p><details><summary>Mechanisms, terminology and research priorities</summary><h3>From sound to a possible response</h3><ol><li><strong>Acoustic encoding</strong><span>Auditory pathways represent surviving features of a masked voice.</span></li><li><strong>Word recognition</strong><span>Learned language patterns help match incomplete cues to words.</span></li><li><strong>Meaning and association</strong><span>Context, familiarity and personal significance may shape further processing.</span></li><li><strong>Psychological or physiological response</strong><span>A downstream effect is a separate hypothesis to measure.</span></li></ol><p>These steps are supported at different levels and in different experiments; the complete chain has not been established for an I AM mantra recording.</p><p>Editorial order combines relevance, controls, awareness testing and converging measurements. It is separate from the library’s study-design Trust Factor and is not a formal certainty score.</p><p><strong>Masked</strong> describes competing sound. <strong>Unattended</strong> describes attention directed elsewhere. <strong>Subliminal</strong> requires a defined awareness test; inability to repeat a phrase alone does not establish zero awareness. <strong>Sub-audible</strong> is the delivery label used here, not a universal decibel threshold or ultrasonic signal.</p><p>A future I AM study can compare the same music with familiar mantra, unfamiliar or neutral speech, and no speech. Calibrate each listener’s detectability and word identification, conceal track assignment from participants and assessors where feasible, and register the main outcomes in advance. EEG can test tracking and lexical responses; ECG-derived HRV needs concurrent respiration; self-report can assess psychological change. Molecular sampling is a later exploratory endpoint with its own controls.</p><p>Speech-processing research during anaesthesia remains a separate strand for investigating how language representations persist when conscious access changes. Guided meditation also introduces longer sentences and instructions, so comprehension across time needs its own test.</p></details></div>`;
  }
  function researchRegisterLinks(chapter) {
    const register = chapter.researchRegister;
    if (!register) return '';
    return `<p class="register-downloads"><a href="${esc(safeURL(register.json))}" download>Complete source register · JSON</a><a href="${esc(safeURL(register.csv))}" download>Source index · CSV</a><a href="${esc(safeURL(register.reading))}" target="_blank" rel="noopener noreferrer">Read or print the complete chapter</a></p>${chapter.mentalHealthRegister ? `<p class="register-downloads"><a href="${esc(safeURL(chapter.mentalHealthRegister.json))}" download>Mental-health expansion · JSON</a><a href="${esc(safeURL(chapter.mentalHealthRegister.csv))}" download>Mental-health expansion · CSV</a></p>` : ''}`;
  }
  function researchEvidenceOverview(chapter) {
    if (!chapter.evidenceOverview) return '';
    return `<section class="evidence-summary" aria-labelledby="evidence-summary-title"><h3 id="evidence-summary-title">${esc(chapter.evidenceOverviewTitle || 'Evidence summary')}</h3>${chapter.evidenceOverviewIntro ? `<p>${esc(chapter.evidenceOverviewIntro)}</p>` : ''}${chapter.evidenceOverview.map(row=>`<div class="evidence-summary-row"><h4>${esc(row.label)}</h4><p>${esc(row.finding)}</p><p>${esc(row.boundary)}</p></div>`).join('')}<p class="evidence-note">${esc(chapter.evidenceOverviewNote)}</p></section>`;
  }
  function researchParagraphs(topic, chapter) {
    const localPapers = chapter.topics.flatMap(t=>t.papers);
    return (topic.paragraphs || []).map((text,index)=>`<p class="topic-description">${esc(text)}${topic.paragraphSources?.[index]?.length ? `<span class="paragraph-sources">${topic.paragraphSources[index].map(source=>{const paper=localPapers.find(p=>p.recordId===source.recordId);return paper ? `<button class="text-button" data-paper-detail="${esc(paper.id)}">${esc(source.label)}</button>` : '';}).join(' · ')}</span>` : ''}</p>`).join('');
  }
  function researchBiomarkers(topic) {
    if (!topic.biomarkers) return '';
    return `<section class="biomarker-guide" aria-label="Proposed biomarker guide"><h4>Proposed biomarker guide</h4><dl>${topic.biomarkers.map(row=>`<div><dt>${esc(row.marker)}</dt><dd><strong>${esc(row.role)}</strong><p>${esc(row.interpretation)}</p></dd></div>`).join('')}</dl></section>`;
  }
  function paperMarkup(paper, heading = 'h4') {
    const quotes = paper.quotes || [];
    const review = paper.quotationReview;
    const publication = [journalDisplay(paper), paper.year].filter(Boolean).join(' · ');
    const details = [paper.design, paper.citationCount !== null && paper.citationCount !== undefined ? `${paper.citationCount.toLocaleString()} ${paper.citationCount===1 ? 'citation' : 'citations'}` : ''].filter(Boolean).join(' · ');
    const url = safeURL(paper.urls?.[0] || '#');
    return `<article class="paper" id="paper-${esc(paper.id)}" data-paper="${esc(paper.recordId)}">
      <${heading}><a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${esc(paper.title)}</a> ${crosses(paper.paperTrustAssessment?.score,false,'Paper')}</${heading}>
      ${maskedContribution(paper)}${approvalMarkup(paper)}${paper.publicationApproval && paper.evidence?.population?.relation==='related' ? '<p class="community-tag related">Related trauma population · transfer to domestic and family violence populations is not established.</p>' : ''}${publication ? `<p class="publication">${esc(publication)}</p>` : ''}
      ${details ? `<p class="study-details">${esc(details)}</p>` : ''}
      ${quotes.filter((q,index) => index !== review?.index).length ? `<blockquote cite="${esc(url)}">${quotes.map((q,index) => index === review?.index ? '' : `<p>${quoteHTML(q)}</p>`).join('')}</blockquote>` : ''}
      ${paper.summary ? `<div class="study-summary"><p class="eyebrow">Study summary</p><p>${esc(paper.summary)}</p>${paper.limitation ? `<p class="summary-limitation">${esc(paper.limitation)}</p>` : ''}</div>` : ''}

      ${!paper.summary && paper.limitation ? `<p class="summary-limitation">${esc(paper.limitation)}</p>` : ''}${(paper.figures || []).map(figure => `<figure class="research-figure"><img src="${esc(safeURL(figure.src))}" alt="${esc(figure.caption)}" loading="lazy"><figcaption>${esc(figure.caption)}</figcaption></figure>`).join('')}${youthRelevanceMarkup(paper)}${evidenceMarkup(paper.evidence)}${paper.studyDesignAssessment ? `<details class="study-methods design-assessment"><summary>Study design and blinding</summary><p>${esc(paper.studyDesignAssessment.basis)}</p>${paper.studyDesignAssessment.maskingRoles ? `<p><strong>Masking:</strong> ${esc(typeof paper.studyDesignAssessment.maskingRoles==='string' ? paper.studyDesignAssessment.maskingRoles : Object.entries(paper.studyDesignAssessment.maskingRoles).map(([role,value])=>role+': '+value).join('; '))}</p>` : ''}<p>${paper.studyDesignAssessment.sources.map((source,index)=>`<a href="${esc(safeURL(source))}" target="_blank" rel="noopener noreferrer">${source.includes('clinicaltrials.gov') || source.includes('isrctn.com') ? 'Trial register' : `Study source ${index+1}`} ↗</a>`).join(' · ')}</p></details>` : ''}${bibliographyMarkup(paper)}${sourceProvenanceMarkup(paper)}
      <div class="paper-links"><a href="${esc(url)}" target="_blank" rel="noopener noreferrer">${url.includes('web.archive.org/web/') ? 'Read archived publication' : 'Read publication'} ↗</a><button class="text-button" data-paper-detail="${esc(paper.id)}">Citation details</button></div>
    </article>`;
  }
  const paperCount = items => { const count = model.uniqueCount(items); const noun=items.some(p=>p.sourceType) ? 'source' : 'paper'; return `${count.toLocaleString()} ${noun}${count===1 ? '' : 's'}`; };
  function renderStatistics() {
    const stats = model.statistics(records,collection);
    $('#collection-statistics').hidden = false;
    $('#collection-statistics').innerHTML = `<dl><div><dt>Papers &amp; references</dt><dd data-stat="papers">${stats.papers.toLocaleString()}</dd></div><div><dt>Journals</dt><dd data-stat="journals">${stats.journals.toLocaleString()}</dd></div><div><dt>Recorded citations</dt><dd data-stat="citations">${stats.citations.toLocaleString()}</dd></div></dl><p>Each publication and identified journal is counted once. Citation counts are available for ${stats.citationCoverage.toLocaleString()} of ${stats.papers.toLocaleString()} publications; these are historical counts, not live totals.</p>`;
  }
  function populateFilters() {
    const relevant = records.filter(r => collection === 'all' || r.collections.includes(collection));
    for (const [id,label,values] of [
      ['journal','All journals',[...relevant.filter(r=>r.publisherFamily).map(r=>['family:'+r.publisherFamily,r.publisherFamilyLabel+' — all journals']),...relevant.filter(r=>r.journalKey).map(r=>[r.journalKey,journalDisplay(r)])]],
      ['topic','All topics',relevant.flatMap(r=>r.topics.filter(t=>collection==='all'||t.collection===collection).map(t=>[t.key,t.title]))],
      ['community','All communities and contexts',communityData.taxonomy.map(item=>[item.id,item.label])],
      ['age','All age groups',ageData.taxonomy.map(item=>[item.id,item.label])]
    ]) {
      if (['community','age'].includes(id) && $('#'+id).options.length>1) continue;
      const selected = loading ? params.getAll(id) : multi.values(id);
      const options = [...new Map(values).entries()];if(id!=='age')options.sort((a,b)=>a[1].localeCompare(b[1]));
      $('#'+id).innerHTML = `<option value="">${label}</option>`+options.map(([value,title])=>`<option value="${esc(value)}"${id==='community' ? ` data-search-terms="${esc(communityData.taxonomy.find(item=>item.id===value)?.searchTerms.join(' ') || '')}"` : ''}>${esc(title)}</option>`).join('');
      multi.set(id,selected);
    }
  }
  function renderContents() {
    return `${collection==='language' ? `<section class="masked-feature"><p class="eyebrow">MASKED LANGUAGE · EVIDENCE &amp; MECHANISMS</p><h2><a data-chapter="7" href="${esc(route(7))}">Sub-audible mantra</a></h2><p>How can speech beneath music reach word recognition, meaning and physiological responses? Start with five direct mechanism studies, then explore the supporting evidence and its role.</p><a data-chapter="7" href="${esc(route(7))}">Read the research →</a></section>` : ''}${edition.introduction ? `<section class="collection-introduction">${edition.introduction.title ? `<h2>${esc(edition.introduction.title)}</h2>` : ''}${edition.introduction.paragraphs.map(p=>`<p>${esc(p)}</p>`).join('')}</section>` : ''}<div class="edition-intro"><p class="eyebrow">${esc(collectionTitle(collection))} RESEARCH</p><h2>Contents</h2></div><div class="contents-grid">${edition.chapters.map(chapter => `<section class="contents-chapter"><h3><span class="chapter-number">${String(chapter.number).padStart(2,'0')}</span><a data-chapter="${chapter.number}" href="${esc(route(chapter.number))}">${esc(chapter.title)}</a></h3>${crosses(chapter.trustScore,false,'Chapter')}<p class="paper-count">${chapter.maskedLanguage ? '38 sources · 35 research publications · 3 background references' : chapter.researchRegister ? chapter.researchRegister.count+' sources' : paperCount(chapter.topics.flatMap(t=>t.papers))}</p><ol>${chapter.topics.map(topic => `<li><a data-chapter="${chapter.number}" data-topic="${topic.id}" href="${esc(route(chapter.number,topic.id))}">${esc(topic.title)}${topicCounts(topic)}</a></li>`).join('')}</ol></section>`).join('')}</div>`;
  }
  function renderChapter() {
    const chapter = edition.chapters.find(c => c.number === chapterNumber);
    if (!chapter) { chapterNumber = 0; return renderContents(); }
    const rail = `<aside class="contents-rail" aria-label="${esc(collectionTitle(collection))} contents"><a class="contents-home" data-chapter="0" href="${esc(route())}">← ${esc(collectionTitle(collection))} contents</a><ol>${edition.chapters.map(c => `<li><a data-chapter="${c.number}" href="${esc(route(c.number))}" ${c.number === chapterNumber ? 'aria-current="page"' : ''}>${String(c.number).padStart(2,'0')} &nbsp; ${esc(c.title)}<span class="paper-count">${c.maskedLanguage ? '38 sources' : c.researchRegister ? c.researchRegister.count+' sources' : paperCount(c.topics.flatMap(t=>t.papers))}</span></a>${c.number === chapterNumber ? `<ol>${c.topics.map(t => `<li><a data-chapter="${c.number}" data-topic="${t.id}" href="${esc(route(c.number,t.id))}">${esc(t.title)}</a></li>`).join('')}</ol>` : ''}</li>`).join('')}</ol></aside>`;
    const overviewAtTopic = chapter.topics.some(topic=>topic.id==='domestic-family-violence');
    const chapterIndex = edition.chapters.indexOf(chapter);
    const previous = edition.chapters[chapterIndex - 1];
    const next = edition.chapters[chapterIndex + 1];
    return `<div class="narrative-layout">${rail}<div class="chapter-reader"><div class="chapter-opening"><p class="eyebrow">${esc(collectionTitle(collection))} · CHAPTER ${String(chapter.number).padStart(2,'0')}</p><h2>${esc(chapter.title)}</h2>${crosses(chapter.trustScore,true,'Chapter')}<p class="paper-count">${chapter.maskedLanguage ? '38 sources · 35 research publications · 3 background references' : chapter.researchRegister ? chapter.researchRegister.count+' sources' : paperCount(chapter.topics.flatMap(t=>t.papers))}</p>${(overviewAtTopic ? [] : chapter.overview || []).map(p=>`<p class="chapter-overview">${esc(p)}</p>`).join('')}${chapter.geneReference ? `<p class="gene-reference"><a href="${esc(safeURL(chapter.geneReference.url))}" target="_blank" rel="noopener noreferrer">${esc(chapter.geneReference.title)} ↗</a></p>` : ''}${chapter.maskedLanguage ? maskedChapterGuide(chapter) : ''}${researchEvidenceOverview(chapter)}${researchRegisterLinks(chapter)}${chapter.relatedChapters ? `<p class="related-research">Related chapter: ${chapter.relatedChapters.map(c=>`<a data-chapter="${c.number}" href="${esc(route(c.number))}">${esc(c.title)}</a>`).join(" · ")}</p>` : ""}${chapter.sourceRegister ? '<p><a href="#chapter-source-register">Browse all 240 bibliography entries and downloads ↓</a></p>' : ''}</div>${chapter.topics.map(topic => `<section class="topic" id="topic-${topic.id}"><div class="topic-heading"><h3>${esc(topic.title)}</h3>${crosses(topic.trustScore,true)}</div><p class="paper-count">${(topic.id.startsWith('masked-') || topic.id.startsWith('dock2-') || topic.id.startsWith('oxtr-il6-') || topic.id.startsWith('il6-mental-health-')) ? topic.papers.length+' sources' : paperCount(topic.papers)}</p>${topic.description ? `<p class="topic-description">${esc(topic.description)}</p>` : ''}${(topic.id==='domestic-family-violence' ? chapter.overview || [] : []).map(p=>`<p class="topic-description">${esc(p)}</p>`).join('')}${researchParagraphs(topic,chapter)}${researchBiomarkers(topic)}${topic.id==='imaging-evolution' ? timelineMarkup(chapter) : ''}${collection==='sound' && topic.id==='ii' ? '<a class="research-learning-card" href="/informatics/research/learning/528-hz/" target="_top"><span class="learning-card-art" aria-hidden="true">528<small> Hz</small><svg viewBox="0 0 230 100"><path d="M0 50Q28 0 56 50T112 50T168 50T224 50M0 60Q28 10 56 60T112 60T168 60T224 60M0 40Q28 -10 56 40T112 40T168 40T224 40"/></svg></span><span class="learning-card-copy"><span class="eyebrow">Universal Learning / 001</span><strong>Sound &amp; human biology.</strong><span>Explore 12 publications through interactive scientific visualisations.</span><span class="learning-card-link">Explore learning module <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h14m-6-6 6 6-6 6"/></svg></span></span></a>' : ''}${topic.papers.map(p => topic.compactIndex ? maskedIndexEntry(p) : paperMarkup(p)).join('')}</section>`).join('')}${sourceRegisterMarkup(chapter)}<nav class="chapter-pagination" aria-label="Read another chapter">${previous ? `<a data-chapter="${previous.number}" href="${esc(route(previous.number))}">← ${esc(previous.title)}</a>` : `<a data-chapter="0" href="${esc(route())}">← Contents</a>`}${next ? `<a data-chapter="${next.number}" href="${esc(route(next.number))}">${esc(next.title)} →</a>` : `<a data-chapter="0" href="${esc(route())}">Back to contents ↑</a>`}</nav></div></div>`;
  }
  function filter() {
    const q = normalize($('#query').value).split(' ').filter(Boolean);
    const referenceMatch = $('#query').value.trim().match(/^(NPL|PAT)[- ]?(\d+[a-z]?)$/i);
    const referenceQuery = referenceMatch ? `${referenceMatch[1]}-${referenceMatch[2]}`.toUpperCase() : '';
    const chosen = Object.fromEntries(multiFields.map(key=>[key,multi.values(key)]));
    const includeRelated = $('#include-related').checked;
    const matches = (r, except = '') => {
      const any = (key,test) => key===except || !chosen[key].length || chosen[key].some(test);
      return (collection==='all' || r.collections.includes(collection)) &&
      any('topic',v=>r.topics.some(t=>t.key===v)) && any('journal',v=>v.startsWith('family:') ? r.publisherFamily===v.slice(7) : r.journalKey===v) &&
      any('physiology',v=>r.categories.includes(v)) && any('category',v=>r.categories.includes(v)) &&
      any('target',v=>r.targets.includes(v)) && any('condition',v=>r.conditions.includes(v)) &&
      any('community',v=>communityModel.matches(r,v,includeRelated)) && any('age',v=>r.ageGroups.includes(v)) &&
      any('jadad',v=>model.matchesJadad(r,v)) && any('kind',v=>model.matchesStudy(r,v)) &&
      any('period',v=>v==='recent' && r.year>=2022 && r.year<=2026 || v==='older' && r.year && r.year<2022) &&
      any('trust',v=>model.matchesPaperTrust(r,Number(v))) &&
      (referenceQuery ? (r.sourceReferences || []).some(e=>e.ref.toUpperCase()===referenceQuery) : q.every(word=>r._search.includes(word)));
    };
    filtered = records.filter(r=>matches(r));
    const overview=$('#dv-overview');overview.hidden=!chosen.community.includes('domestic-violence');
    if(!overview.hidden)overview.innerHTML=`<h2>Domestic &amp; Family Violence</h2><p>${esc(approvedDV.overview)}</p><p>${esc(approvedDV.limitations)}</p><p>The approved addition sits alongside existing library research. Your selected filters determine the result count below.</p><p>${Object.entries(approvedDV.chapters).map(([c,ch])=>`<a data-chapter="${ch.number}" data-chapter-collection="${c}" href="${esc(route(ch.number,'domestic-family-violence',c))}">${esc(collectionTitle(c))} · ${approvedDV.counts.collections[c]} publications</a>`).join(' · ')}</p>`;
    const youthOverview=$('#youth-overview');
    youthOverview.hidden=!chosen.age.includes('youth') && !chosen.topic.some(t=>Object.values(approvedYouth.chapters).some(c=>c.topics.some(v=>t.endsWith(':'+v.id))));
    if(!youthOverview.hidden)youthOverview.innerHTML=`<h2>Youth research · Ages 16–24 and related evidence</h2><p>${esc(approvedYouth.overview)}</p><p>${esc(approvedYouth.limitations)}</p><p>20 Black Dog Institute publications and 21 Orygen publications are included; institutional groups overlap. The selected filters determine the results below, including existing youth research.</p><p>${Object.entries(approvedYouth.chapters).map(([c,ch])=>`<a data-chapter="${ch.number}" data-chapter-collection="${c}" data-topic="universal-mind-mobile-lab" href="${esc(route(ch.number,'universal-mind-mobile-lab',c))}">${esc(collectionTitle(c))} · ${approvedYouth.counts.collections[c]} publications</a>`).join(' · ')}</p>`;
    // Each option counts papers matching every other filter. Keep this filter's
    // alternatives available because multiple selections within it use OR.
    for (const [id,taxonomy,test] of [
      ['community',communityData.taxonomy,(r,value)=>communityModel.matches(r,value,includeRelated)],
      ['age',ageData.taxonomy,(r,value)=>r.ageGroups.includes(value)]
    ]) {
      const candidates = records.filter(r=>matches(r,id));
      for (const item of taxonomy) {
        const option = [...$('#'+id).options].find(o=>o.value===item.id);
        if (option) option.textContent = `${item.label} (${candidates.filter(r=>test(r,item.id)).length})`;
      }
    }
    const sort = $('#sort').value;
    filtered.sort((a,b) => sort === 'title' ? a.title.localeCompare(b.title) : sort === 'newest' ? (b.year || 0)-(a.year || 0) : a.priority-b.priority || (b.year || 0)-(a.year || 0) || a.title.localeCompare(b.title));
    const active = Object.values(chosen).reduce((sum,values)=>sum+values.length,0);
    $('#active-filter-count').textContent = active ? `· ${active} selected` : '';
    for(const key of multiFields)multi.refresh(key);
    multi.chips($('#selected-filters'),search);
    renderResults();
  }
  function selectedEntry(record) {
    const topics=multi.values('topic');
    const eligible = record.chapterEntries.filter(p => (collection === 'all' || p.collection === collection) && (!topics.length || topics.includes(p.collection+':'+p.topicId)));
    return eligible[0];
  }
  function renderResults() {
    const totalPages = Math.max(1, Math.ceil(filtered.length/PAGE_SIZE));
    pageIndex = Math.min(pageIndex,totalPages-1);
    $('#result-count').textContent = `${filtered.length.toLocaleString()} ${filtered.length === 1 ? 'paper' : 'papers'}${collection === 'all' ? '' : ' in '+collection[0].toUpperCase()+collection.slice(1)}`;
    $('#page-status').textContent = `${pageIndex+1} / ${totalPages}`;
    $('#previous').disabled = pageIndex === 0; $('#next').disabled = pageIndex >= totalPages-1;
    $('#export-json').disabled = !filtered.length;
    $('#export-csv').disabled = !filtered.length;
    $('#results').innerHTML = filtered.slice(pageIndex*PAGE_SIZE,(pageIndex+1)*PAGE_SIZE).map(record => {
      const entry = selectedEntry(record);
      const excerpt = record.quotes[0] || record.summary;
      const trimmed = excerpt.length > 340 ? excerpt.slice(0,337).trim()+'…' : excerpt;
      return `<article class="search-paper" data-id="${esc(record.id)}"><h3><button data-record="${esc(record.id)}">${esc(record.title)}</button> ${crosses(model.paperTrustScore(record),false,'Paper')}</h3><p class="publication">${esc([journalDisplay(record),record.year,record.design].filter(Boolean).join(' · '))}</p>${approvalMarkup(record)}${communityBadges(record)}${multi.values('age').length ? ageMarkup(record) : ''}${trimmed ? record.quotes.length ? `<blockquote>${esc(trimmed)}</blockquote>` : `<p class="finding">${esc(trimmed)}</p>` : ''}${entry ? `<p class="search-context">${esc(collectionTitle(entry.collection))} · ${esc(entry.topicTitle)}</p>` : ''}<div class="search-tags">${record.categories.slice(0,2).map(c=>`<span>${esc(c)}</span>`).join('')}${record.targets.slice(0,5).map(t=>`<span class="gene">${esc(t)}</span>`).join('')}</div><button class="text-button" data-record="${esc(record.id)}">Read paper →</button></article>`;
    }).join('') || '<div class="empty-state"><h2>No matching papers.</h2><p>Try a different term or clear the filters.</p><button data-reset>Clear filters</button></div>';
  }
  function render() {
    if (loading) return;
    window.UniversalResearchTheme?.reset();
    const youth = globalThis.UniversalResearchYouth;
    youth.updateIntro();
    if (youth.render({data:approvedYouth, records, paperMarkup, ageMarkup})) return;
    delete $('#reading-content').dataset.youthTopic;
    edition = editions[collection];
    renderStatistics();
    $('#sound-assessment').hidden = collection !== 'sound';
    $('#language-assessment').hidden = collection !== 'language';
    $('#vision-assessment').hidden = collection !== 'vision';
    populateFilters();
    const reading = !!edition && view === 'chapters';
    $('#view-options').hidden = !edition;
    $('#view-options').setAttribute('aria-label',collectionTitle(collection)+' research view');
    document.querySelectorAll('[data-collection]').forEach(b => b.setAttribute('aria-pressed',String(b.dataset.collection === collection)));
    document.querySelectorAll('[data-view]').forEach(b => b.setAttribute('aria-pressed',String(b.dataset.view === view)));
    $('#reading-content').hidden = !reading; $('#search-view').hidden = reading;
    if (reading) $('#reading-content').innerHTML = chapterNumber ? renderChapter() : renderContents(); else filter();
  }
  function goChapter(number, topic = '', push = true, destination = collection) {
    collection = destination; view = 'chapters'; chapterNumber = number; pageIndex = 0;
    restoreFilters(new URLSearchParams());
    const url = route(number,topic);
    history[push ? 'pushState' : 'replaceState'](null,'',url);
    render();
    requestAnimationFrame(() => {
      const destination = topic ? document.getElementById('topic-'+topic) : $('#reading-content');
      destination?.scrollIntoView({block:'start'});
      if (destination) { destination.tabIndex = -1; destination.focus({preventScroll:true}); }
    });
  }
  function showPaper(paper, opener) {
    window.UniversalResearchTheme?.reset();
    articleOpener = opener || document.activeElement;
    const topic = papers.find(p => p.id === paper.id);
    const record = records.find(r=>r.id===paper.recordId || r.aliases.includes(paper.recordId));
    const jadad = model.jadadStatus(record || {});
    const citations = [Number.isFinite(paper.citationSnapshot?.count) ? `${paper.citationSnapshot.count.toLocaleString()} citations · ${paper.citationSnapshot.source} · checked ${paper.citationSnapshot.retrievedAt}` : '',paper.authors, paper.doi ? 'DOI: '+paper.doi : '', paper.pmid ? 'PMID: '+paper.pmid : ''].filter(Boolean);
    $('#article-body').innerHTML = `${topic ? `<p class="article-chapter-link"><a data-chapter="${topic.chapterNumber}" data-topic="${topic.topicId}" data-chapter-collection="${topic.collection}" href="${esc(route(topic.chapterNumber,topic.topicId,topic.collection))}">${esc(collectionTitle(topic.collection))} · ${esc(topic.topicTitle)} →</a></p>` : ''}${paperMarkup(paper,'h2').replace('<h2>', '<h2 id="article-title">')}${ageMarkup(records.find(r=>r.id===paper.recordId || r.aliases.includes(paper.recordId)))}<div class="citation-details"><p>Jadad: ${jadad.status==='assessed' ? jadad.score+'/5' : jadad.status==='not-applicable' ? 'Not applicable' : 'Not yet assessed'}</p>${citations.map(line => `<p>${esc(line)}</p>`).join('')}${paper.urls?.slice(1).map(url => `<p><a href="${esc(safeURL(url))}" target="_blank" rel="noopener noreferrer">${esc(url)}</a></p>`).join('') || ''}</div>`;
    $('#article-body').querySelector('[data-paper-detail]')?.remove();
    if (!$('#article').open) $('#article').showModal();
    $('#article').scrollTop = 0;
    const url = new URL(location.href); url.searchParams.set('record',paper.recordId); url.searchParams.set('paper',paper.id); history.replaceState(null,'',url); if (window.parent !== window) window.parent.postMessage({type:'informatics:library-selection',href:url.href},location.origin);
  }
  function openRecord(id, opener) {
    const record = records.find(r => r.id === id || r.aliases.includes(id));
    if (!record) return;
    const entry = selectedEntry(record);
    if (entry) return showPaper(entry,opener);
    const paper = {labRelevance:record.labRelevance,institutions:record.institutions,studyFamilyId:record.studyFamilyId,id:record.id,recordId:record.id,title:record.title,journal:record.journal,year:record.year,authors:record.authors,design:record.design,urls:record.urls,quotes:record.quotes.map(text => [{text,emphasis:false}]),summary:record.summary,limitation:record.limitation,citationCount:record.citationSnapshot?.count ?? record.citationCount,citationSnapshot:record.citationSnapshot,studyDesignAssessment:record.studyDesignAssessment,paperTrustAssessment:record.paperTrustAssessment,publicationApproval:record.publicationApproval,sourceAccess:record.sourceAccess,sourcePages:[],sourceReferences:record.sourceReferences,sourceType:record.sourceType,doi:record.doi,pmid:record.pmid,evidence:record.evidence};
    showPaper(paper,opener);
  }
  function buildRecords(data) {
    const aliasToId = new Map();
    for (const paper of papers) for (const alias of paper.aliases || []) aliasToId.set(alias,paper.recordId);
    return model.deduplicate(data.records.filter(r => !aliasToId.has(r.id)).map(r => {
      const chapterEntries = papers.filter(p => p.recordId === r.id);
      const soundEntries = chapterEntries.filter(p=>p.collection==='sound');
      const otherEntries = (r.archiveEntries || []).filter(a => !editions[a.collection]);
      const collections = [...new Set([...(r.collections || []).filter(c => c !== 'sound' || soundEntries.length || ['update','portal'].includes(r.origin)),...chapterEntries.map(p=>p.collection)])];
      if (!collections.length) return null;
      const first = chapterEntries[0];
      const access = publicationAccess[r.id] || {};
      const citationsByCollection = Object.fromEntries(collections.map(c=>[c,model.maximumCount([...chapterEntries.filter(p=>p.collection===c).map(p=>p.citationCount),...otherEntries.filter(a=>a.collection===c).map(a=>a.historicalCitationCount)])]));
      const topics = [...chapterEntries.map(p=>({key:p.collection+':'+p.topicId,title:p.topicTitle,collection:p.collection,trustScore:p.trustScore})),...otherEntries.map(a=>({key:a.collection+':'+a.sectionPage,title:a.section.replace(/^.*?\b[ivxlcdm]+\.\s*/i,''),collection:a.collection,trustScore:a.sectionGrade}))];
      const quotes = first ? first.quotes.filter((q,index) => index !== first.quotationReview?.index).map(quoteText) : otherEntries.flatMap(a => (a.originalNote || '').split('\n\n').filter(Boolean));
      const result = {maskedLanguage:first?.maskedLanguage || r.maskedLanguage,filterEvidence:r.filterEvidence,...(r.labRelevance ? {labRelevance:r.labRelevance,institutions:r.institutions,institutionEvidence:r.institutionEvidence,researchTopics:r.researchTopics,publicationStatus:r.publicationStatus,noticeSummary:r.noticeSummary,randomizedStudyUnitId:r.randomizedStudyUnitId} : {}),publicationApproval:r.publicationApproval,sourceAccess:r.sourceAccess,editorialAudit:r.editorialAudit,studyFamilyId:r.studyFamilyId,familyLinkageUncertain:r.familyLinkageUncertain,approaches:r.approaches,id:r.id,publicationKey:access.publicationKey,aliases:[...new Set([...(r.aliases || []),...(first?.aliases || [])])],...(r.sourceReferences ? {sourceReferences:r.sourceReferences,sourceType:r.sourceType,sourceVerification:r.sourceVerification,sourceCollection:r.sourceCollection,relatedVersions:r.relatedVersions} : {}),title:first?.title || r.title,journal:access.journalLabel || first?.journal || r.journal || '',publisherFamily:access.publisherFamily || r.publisherFamily,publisherFamilyLabel:access.publisherFamilyLabel || r.publisherFamilyLabel,neurotransmitters:r.neurotransmitters || [],year:first?.year || r.year,authors:first?.authors || r.authors || '',design:r.studyDesignAssessment ? r.design : first?.design || r.sourceDesign || r.design || '',kind:r.kind,identityConflict:r.identityConflict || null,doi:access.doi || first?.doi || r.doi,pmid:access.pmid || first?.pmid || r.pmid,urls:access.urls || first?.urls || r.urls,collections,categories:r.categories || [],targets:r.targets || [],priority:r.priority ?? 1,quotes,summary:first?.summary || r.finding || r.portalNotes?.[0]?.finding || '',limitation:first?.limitation || r.limitation || r.portalNotes?.[0]?.limitation || '',citationCount:model.maximumCount(Object.values(citationsByCollection)),citationSnapshot:r.citationSnapshot,studyDesignAssessment:r.studyDesignAssessment,paperTrustAssessment:r.paperTrustAssessment,citationsByCollection,topics,journalKey:access.journalKey ?? model.journalKey(first?.journal || r.journal),journalLabel:access.journalLabel || first?.journal || r.journal || '',topicScores:[...new Set([...chapterEntries.map(p=>p.trustScore),...otherEntries.map(a=>a.sectionGrade)].filter(Boolean))],soundEntries,chapterEntries,evidence:r.evidence,jadad:model.jadadStatus(r)};
      result._search = normalize([result.title,result.sourceCollection,JSON.stringify(result.sourceReferences),result.journal,result.publisherFamilyLabel,...result.neurotransmitters,result.authors,result.design,result.doi,result.pmid,...result.quotes,result.summary,result.limitation,...result.targets,...result.categories,...chapterEntries.map(p=>p.topicTitle+' '+p.quotes.map(quoteText).join(' ')+' '+(p.bibliography || []).map(b=>b.text).join(' ')),...otherEntries.map(a=>a.originalNote),JSON.stringify(r.evidence || {})].join(' '));
      return result;
    }).filter(Boolean));
  }
  function search() { if (loading) return; view = 'search'; pageIndex = 0; syncURL(); render(); }
  function reset() { restoreFilters(new URLSearchParams()); search(); }
  document.addEventListener('click', event => {
    const chapter = event.target.closest('[data-chapter]');
    if (chapter) { if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return; event.preventDefault(); if ($('#article').open) closePaper(); goChapter(Number(chapter.dataset.chapter),chapter.dataset.topic || '',true,chapter.dataset.chapterCollection || collection); return; }
    const button = event.target.closest('button');
    if (!button) return;
    if (button.dataset.collection) { $('#topic').value = ''; $('#journal').value = ''; collection = button.dataset.collection; view = editions[collection] && !$('#query').value && !multi.values('community').length && !multi.values('age').length ? 'chapters' : 'search'; chapterNumber = 0; pageIndex = 0; syncURL(true); render(); }
    if (button.dataset.view) { if (button.dataset.view === 'chapters') goChapter(chapterNumber); else search(); }
    if (button.dataset.record) openRecord(button.dataset.record,button);
    if (button.dataset.paperDetail) { const paper = papers.find(p => p.id === button.dataset.paperDetail); if (paper) showPaper(paper,button); }
    if (button.dataset.close) closePaper();
    if (button.hasAttribute('data-reset')) reset();
  });
  $('#search-form').onsubmit = event => { event.preventDefault(); search(); };
  let searchTimer;
  $('#query').oninput = () => { clearTimeout(searchTimer); searchTimer = setTimeout(search,180); };
  for (const key of fields.filter(key=>key!=='query')) $('#'+key).onchange = search;
  $('#reset').onclick = reset;
  $('#include-related').onchange = search;
  $('#previous').onclick = () => { pageIndex--; renderResults(); $('#results').scrollIntoView(); };
  $('#next').onclick = () => { pageIndex++; renderResults(); $('#results').scrollIntoView(); };
  const exportRecords = () => filtered.map(({_search,soundEntries,topicScores,...record}) => ({...record,topicTrustScores:topicScores,fullText:fullTextAccess[record.id] || {status:'not-indexed',retrievalAvailable:false}}));
  const download = (text,type,name) => {const url=URL.createObjectURL(new Blob([text],{type}));const link=document.createElement('a');link.href=url;link.download=name;link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
  $('#export-json').onclick = () => download(JSON.stringify({title:'Universal Research',schemaVersion:'2026-10-27',records:exportRecords()},null,2)+'\n','application/json','universal-research.json');
  $('#export-csv').onclick = () => {
    const rows=exportRecords();
    const columns=[...new Set(['id','title','journal','year','authors','design','doi','pmid',...rows.flatMap(Object.keys)])];
    const cell=value=>{let text=value==null?'':typeof value==='object'?JSON.stringify(value):String(value);if(/^[=+@\-\t\r]/.test(text))text="'"+text;return '"'+text.replaceAll('"','""')+'"';};
    download('\ufeff'+[columns,...rows.map(r=>columns.map(c=>r[c]))].map(row=>row.map(cell).join(',')).join('\r\n')+'\r\n','text/csv;charset=utf-8','universal-research.csv');
  };
  window.UniversalResearchContext=()=>({collection,chapter:chapterNumber,query:$('#query').value,includeRelated:$('#include-related').checked,filters:Object.fromEntries(multiFields.map(key=>[key,multi.values(key)]))});
  function closePaper() {
    const url = new URL(location.href); url.searchParams.delete('record'); url.searchParams.delete('paper'); history.replaceState(null,'',url); if (window.parent !== window) window.parent.postMessage({type:'informatics:library-selection',href:url.href},location.origin);
    $('#article').close();
  }
  $('#article').addEventListener('close', () => {
    const url = new URL(location.href); url.searchParams.delete('record'); url.searchParams.delete('paper'); history.replaceState(null,'',url); if (window.parent !== window) window.parent.postMessage({type:'informatics:library-selection',href:url.href},location.origin);
    if (articleOpener?.isConnected) articleOpener.focus({preventScroll:true});
  });
  $('#article').addEventListener('click', event => {
    if (event.target !== $('#article')) return;
    const rect = $('#article').getBoundingClientRect();
    if (event.clientX<rect.left || event.clientX>rect.right || event.clientY<rect.top || event.clientY>rect.bottom) closePaper();
  });
  document.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || event.defaultPrevented) return;
    if ($('#article').open) { event.preventDefault(); closePaper(); }
    else if (window.parent !== window) { event.preventDefault(); parent.postMessage({type:'informatics:close-library'},location.origin); }
  });
  window.addEventListener('popstate', () => {
    const p = new URLSearchParams(location.search);
    collection = collections.includes(p.get('collection')) ? p.get('collection') : ['community','age','calibration'].some(key=>p.has(key)) ? 'all' : 'sound';
    view = p.get('view') === 'search' || !['sound','vision','language','general'].includes(collection) || ['community','age','calibration'].some(key=>p.has(key)) ? 'search' : 'chapters';
    chapterNumber = Number(p.get('chapter')) || 0;
    populateFilters();
    restoreFilters(p);
    render();
    if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
  });
  async function load() {
    $('#load-error').hidden = true;
    try {
      const responses = await Promise.all(['sound-edition','library','publication-access','language-edition','general-edition','mindfulness-expansion','vision-edition','vision-expansion','clinical-conditions','nature-expansion','fulltext-availability','fibonacci-expansion','hyperspectral-expansion','domestic-violence-expansion','youth-expansion','community-index','age-index','masked-language-expansion'].map(name=>fetch('library-data/'+name+'.json?v=research-grades-20261128')));
      if (responses.some(response => !response.ok)) throw new Error('Research unavailable');
      const [sound,data,access,language,general,expansion,vision,visionExpansion,conditions,natureExpansion,fulltexts,fibonacciExpansion,hyperspectralExpansion,dvExpansion,youthExpansion,communities,ages,maskedLanguage] = await Promise.all(responses.map(response=>response.json()));
      if (communities.schemaVersion!=='communities-contexts/v2' || communities.records.length!==communities.recordCount) throw new Error('Invalid community classifications');
      communityData=communities;
      approvedDV=dvExpansion; approvedYouth=youthExpansion;
      if (ages.schemaVersion!=='research-age-groups/v1' || ages.records.length!==ages.recordCount) throw new Error('Invalid age classifications');
      ageData=ages;
      fullTextAccess=fulltexts.records;
      if (!Array.isArray(sound.chapters) || !Array.isArray(data.records)) throw new Error('Invalid research data');
      publicationAccess = {...access.records,...visionExpansion.publicationAccess,...dvExpansion.publicationAccess,...youthExpansion.publicationAccess};
      for (const [id,verified] of Object.entries(natureExpansion.publicationAccess)) publicationAccess[id]={...publicationAccess[id],...verified};
      clinicalConditions={...conditions.records,...dvExpansion.conditions,...youthExpansion.conditions};
      $('#condition').innerHTML='<option value="">All conditions and symptoms</option>'+conditions.taxonomy.map(t=>`<option value="${esc(t.id)}">${esc(t.label)}</option>`).join('');
      editions = {sound,language,general,vision};
      for (const [name,chapter] of Object.entries(dvExpansion.chapters)) editions[name].chapters.push(chapter);
      for (const [name,chapter] of Object.entries(youthExpansion.chapters)) editions[name].chapters.push(chapter);
      editions.language.chapters.push(maskedLanguage.chapter);
      editions.general.chapters.sort((a,b)=>a.number-b.number);
      const byId = new Map(data.records.map(r=>[r.id,r]));
      for (const additional of [...expansion.records,...visionExpansion.records,...natureExpansion.records,...fibonacciExpansion.records,...hyperspectralExpansion.records,...dvExpansion.records,...youthExpansion.records]) {
        const existing = byId.get(additional.id);
        byId.set(additional.id,{...existing,...additional,aliases:[...new Set([...(existing?.aliases || []),...(additional.aliases || [])])],collections:[...new Set([...(existing?.collections || []),...additional.collections])],archiveEntries:existing?.archiveEntries || []});
      }
      for (const additional of maskedLanguage.records) {
        const existing = byId.get(additional.id);
        if (!existing) byId.set(additional.id,additional);
        else {
          existing.collections=[...new Set([...existing.collections,'language'])];
          existing.categories=[...new Set([...(existing.categories || []),...additional.categories])];
          existing.targets=[...new Set([...(existing.targets || []),...additional.targets])];
          existing.maskedLanguage=additional.maskedLanguage;
          if ((additional.paperTrustAssessment.score || 0)>(existing.paperTrustAssessment?.score || 0)) existing.paperTrustAssessment=additional.paperTrustAssessment;
        }
        for (const id of additional.filterEvidence.conditions) {
          const list=clinicalConditions[additional.id] ||= [];
          if (!list.some(item=>item.id===id)) list.push({id,evidence:[{field:'curated publication review',text:additional.summary,sourceURL:additional.urls[0]}]});
        }
        if (additional.filterEvidence.communities.length && !communityData.records.some(row=>row.recordId===additional.id)) communityData.records.push({recordId:additional.id,matches:additional.filterEvidence.communities.map(categoryId=>({categoryId,relation:'direct',basis:additional.design,sourceURL:additional.urls[0]}))});
        if (!ageData.records.some(row=>row.recordId===additional.id)) ageData.records.push({recordId:additional.id,groups:additional.filterEvidence.ageGroups,reportedAges:additional.id==='masked-language-egermann2006' ? 'Adults 19–30 years; children 7–11 years' : null,sourceURL:additional.urls[0],basisType:'curated publication review'});
      }
      data.records = [...byId.values()];
      for (const [name,book] of Object.entries(editions)) for (const chapter of book.chapters) for (const topic of chapter.topics) for (const paper of topic.papers) {
        const approved = byId.get(paper.recordId);
        if (approved?.publicationApproval && !['dock2-trauma-ptsd','oxtr-il6-inflammation','il6-mental-health'].includes(chapter.id)) {
          const id=paper.id, recordId=paper.recordId;
          Object.assign(paper,approved,{id,recordId});
        }
        const resolved = publicationAccess[paper.recordId];
        if (resolved?.journalLabel) paper.journal = resolved.journalLabel;
        if (resolved?.urls) paper.urls = resolved.urls;
        if (resolved?.doi) paper.doi = resolved.doi;
        if (resolved?.pmid) paper.pmid = resolved.pmid;
        if (resolved?.publicationKey) paper.publicationKey = resolved.publicationKey;
      }
      papers = Object.entries(editions).flatMap(([collection,book])=>book.chapters.flatMap(chapter=>chapter.topics.flatMap(topic=>topic.papers.map(p=>({...p,collection,chapterNumber:chapter.number,topicId:topic.id,topicTitle:topic.title,trustScore:topic.trustScore,paperTrustAssessment:byId.get(p.recordId)?.paperTrustAssessment || p.paperTrustAssessment,evidence:collection==='sound' ? p.evidence : byId.get(p.recordId)?.evidence || p.evidence})))));
      const allTargets=[...new Set([...targets,...data.records.flatMap(r=>r.targets || [])])].sort();
      $('#target').innerHTML='<option value="">All targets</option>'+allTargets.map(t=>`<option>${esc(t)}</option>`).join('');
      restoreFilters(params);
      records = buildRecords(data);
      const ageById=new Map(ageData.records.map(row=>[row.recordId,row]));
      for (const record of data.records.filter(row=>row.dock2Research || row.oxtrIl6Research || row.il6MentalHealthResearch)) {
        if (!ageById.has(record.id)) ageById.set(record.id,{recordId:record.id,groups:['not-specified'],reportedAges:null,youthScope:null,sourceURL:record.urls?.[0],basisType:'Age range not separately classified in this evidence review; see the study description'});
      }
      for(const record of records){const age=ageById.get(record.id);if(!age)throw new Error('Missing age classification');record.ageGroups=age.groups;record.agePopulation=age;record.conditionEvidence=[record.id,...record.aliases].flatMap(id=>clinicalConditions[id] || []);record.conditions=[...new Set(record.conditionEvidence.map(c=>c.id))];communityModel.attach(record,communityData);}
      populateFilters(); loading = false; render();
      if (location.hash) document.getElementById(location.hash.slice(1))?.scrollIntoView();
      if (params.get('paper') && papers.some(p=>p.id===params.get('paper'))) showPaper(papers.find(p=>p.id===params.get('paper')));
      else if (params.get('record')) openRecord(params.get('record'));
    } catch (error) {
      console.error('Research library load failed',error);
      $('#load-error').hidden = false; $('#reading-content').innerHTML = ''; $('#search-view').hidden = true;
    }
  }
  $('#retry').onclick = load;
  load();
})();
