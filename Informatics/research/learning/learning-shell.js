// Register before links render, even while the film SDK or images are loading.
(() => {
  if(parent===window)return;
  let owner;
  try {if(parent.PortalRoutes&&parent.document.querySelector('#experience'))owner=parent;}catch{}
  if(!owner)return;
  document.documentElement.classList.add('learning-embedded');
  document.addEventListener('click',event=>{
    const link=event.target.closest('a[href]');
    if(!link||event.defaultPrevented||event.metaKey||event.ctrlKey||event.shiftKey||event.altKey||link.target==='_blank'||link.hasAttribute('download')||link.getAttribute('href').startsWith('#'))return;
    const route=owner.PortalRoutes.resolve(link.href);
    if(route?.portal!=='informatics')return;
    event.preventDefault();event.stopImmediatePropagation();
    owner.document.dispatchEvent(new owner.CustomEvent('atlas:route',{detail:{route,mode:'push'}}));
  },true);
})();
