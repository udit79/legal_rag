'use strict';

const article = document.getElementById('article');
let files = [];
let titles = {};
const folderState = new Map();
const pageTitle = path => titles[path] || path.split('/').at(-1).replace(/\.md$/, '');
let requestVersion = 0;
let diagramLibrary;
let diagramQueue = Promise.resolve();
let diagramVersion = 0;
let diagramId = 0;
let outlineSections = [];
let outlineFrame = 0;
const pageUrl = (path, anchor = '') => `/documentation?page=${encodeURIComponent(path)}${anchor}`;
const currentPage = () => new URLSearchParams(location.search).get('page') || 'README.md';

function setTheme(dark) {
  document.documentElement.classList.toggle('light', !dark);
  document.documentElement.classList.toggle('dark', dark);
  document.getElementById('theme').textContent = dark ? '☼ Light mode' : '☾ Dark mode';
  renderDiagrams();
}

function renderDiagrams() {
  const version = ++diagramVersion;
  const blocks = [...article.querySelectorAll('pre > code.language-mermaid')];
  if (!blocks.length) return Promise.resolve();
  // Serialize renders because Mermaid configuration is shared across diagrams.
  diagramQueue = diagramQueue.then(async () => {
    if (version !== diagramVersion) return;
    try {
      diagramLibrary ||= import('https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs');
      const { default: mermaid } = await diagramLibrary;
      await document.fonts.ready;
      if (version !== diagramVersion) return;
      const dark = document.documentElement.classList.contains('dark');
      mermaid.initialize({
        startOnLoad: false,
        securityLevel: 'strict',
        suppressErrorRendering: true,
        theme: 'base',
        fontFamily: 'Plus Jakarta Sans, system-ui, sans-serif',
        themeVariables: {
          darkMode: dark,
          primaryColor: dark ? '#242044' : '#ede9fe',
          primaryTextColor: dark ? '#f8fafc' : '#0f172a',
          primaryBorderColor: dark ? '#a78bfa' : '#7c3aed',
          lineColor: dark ? '#a5b4fc' : '#6366f1',
          secondaryColor: dark ? '#122c40' : '#e0f2fe',
          tertiaryColor: dark ? '#171c38' : '#eef2ff',
        },
        flowchart: { htmlLabels: false, useMaxWidth: false },
      });
      for (const code of blocks) {
        if (version !== diagramVersion || !code.isConnected) return;
        const pre = code.parentElement;
        let diagram = pre.nextElementSibling;
        if (!diagram?.classList.contains('reader-diagram')) {
          diagram = document.createElement('div');
          diagram.className = 'reader-diagram';
          pre.after(diagram);
        }
        try {
          const { svg } = await mermaid.render(`docs-diagram-${++diagramId}`, code.textContent);
          if (version !== diagramVersion || !code.isConnected) return;
          diagram.innerHTML = svg;
          diagram.setAttribute('role', 'img');
          diagram.setAttribute('aria-label', 'Documentation flowchart');
          pre.hidden = true;
        } catch {
          pre.hidden = false;
          diagram.textContent = 'This diagram could not be rendered. Its source is shown above.';
        }
      }
    } catch {
      diagramLibrary = undefined;
      for (const code of blocks) {
        if (!code.isConnected) continue;
        code.parentElement.hidden = false;
        code.parentElement.title = 'Diagram renderer unavailable. Check your internet connection and refresh.';
      }
    }
  });
  return diagramQueue;
}
setTheme(localStorage.getItem('reg_theme') !== 'light');
document.getElementById('theme').onclick = () => {
  const dark = !document.documentElement.classList.contains('dark');
  localStorage.setItem('reg_theme', dark ? 'dark' : 'light');
  setTheme(dark);
};
window.addEventListener('storage', event => {
  if (event.key === 'reg_theme') setTheme(event.newValue !== 'light');
});

function link(path, label) {
  const element = document.createElement('a');
  element.href = pageUrl(path);
  element.textContent = label;
  if (path === currentPage()) element.setAttribute('aria-current', 'page');
  return element;
}

function renderTree() {
  const query = document.getElementById('search').value.trim().toLowerCase();
  const tree = document.getElementById('tree');
  tree.replaceChildren();
  const folders = new Map([['', tree]]);
  const matching = files.filter(path => `${path} ${pageTitle(path)}`.toLowerCase().includes(query));
  for (const path of matching) {
    const parts = path.split('/');
    let prefix = '';
    let parent = tree;
    for (const part of parts.slice(0, -1)) {
      prefix += `${part}/`;
      if (!folders.has(prefix)) {
        const folder = document.createElement('details');
        const folderPath = prefix;
        folder.open = query ? true : (folderState.get(folderPath) ?? true);
        folder.addEventListener('toggle', () => {
          if (!query && folder.isConnected) folderState.set(folderPath, folder.open);
        });
        const title = document.createElement('summary');
        title.textContent = part;
        const children = document.createElement('div');
        folder.append(title, children);
        parent.append(folder);
        folders.set(prefix, children);
      }
      parent = folders.get(prefix);
    }
    const pageLink = link(path, pageTitle(path));
    pageLink.title = path;
    parent.append(pageLink);
    if (path === currentPage()) {
      for (let folder = parent.closest('details'); folder; folder = folder.parentElement.closest('details')) folder.open = true;
    }
  }
  document.getElementById('tree-status').textContent = matching.length ? `${matching.length} documentation pages` : 'No matching pages.';
}

function buildOutline() {
  const outline = document.getElementById('outline');
  outline.replaceChildren();
  outlineSections = [];
  const counts = new Map();
  for (const heading of article.querySelectorAll('h1, h2, h3, h4')) {
    const slug = heading.textContent.toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, '').trim().replace(/\s+/g, '-') || 'section';
    const count = counts.get(slug) || 0;
    counts.set(slug, count + 1);
    heading.id = count ? `${slug}-${count}` : slug;
    if (heading.tagName === 'H1') continue;
    const anchor = document.createElement('a');
    anchor.href = `#${heading.id}`;
    anchor.textContent = heading.textContent;
    anchor.classList.toggle('outline-nested', heading.tagName !== 'H2');
    outline.append(anchor);
    outlineSections.push({ heading, anchor });
  }
  scheduleOutlineUpdate();
}

function scheduleOutlineUpdate() {
  if (outlineFrame) return;
  outlineFrame = requestAnimationFrame(() => {
    outlineFrame = 0;
    if (!outlineSections.length) return;
    // Keep the section active until the next heading reaches the reading position.
    let active = outlineSections[0];
    for (const section of outlineSections) {
      if (section.heading.getBoundingClientRect().top <= 100) active = section;
      else break;
    }
    const root = document.documentElement;
    if (window.scrollY > 0 && window.scrollY + window.innerHeight >= root.scrollHeight - 2) {
      active = outlineSections.at(-1);
    }
    for (const section of outlineSections) {
      if (section === active) section.anchor.setAttribute('aria-current', 'location');
      else section.anchor.removeAttribute('aria-current');
    }
  });
}

window.addEventListener('scroll', scheduleOutlineUpdate, { passive: true });
window.addEventListener('resize', scheduleOutlineUpdate);
window.addEventListener('hashchange', scheduleOutlineUpdate);
// Fonts and asynchronously rendered diagrams can move headings without a scroll.
new ResizeObserver(scheduleOutlineUpdate).observe(article);

function rewriteLinks(path) {
  const base = new URL(path, 'https://repository.invalid/');
  for (const anchor of article.querySelectorAll('a[href]')) {
    const href = anchor.getAttribute('href');
    if (href.startsWith('#')) continue;
    const resolved = new URL(href, base);
    if (resolved.origin === base.origin) {
      const target = decodeURIComponent(resolved.pathname.slice(1));
      anchor.href = files.includes(target)
        ? pageUrl(target, resolved.hash)
        : `https://github.com/udit79/legal_rag/blob/main/${resolved.pathname.slice(1)}${resolved.hash}`;
    } else {
      anchor.href = resolved.href;
    }
    if (anchor.origin !== location.origin) {
      anchor.target = '_blank';
      anchor.rel = 'noopener noreferrer';
      anchor.title = 'Opens in a new tab';
    }
  }
  // Documents are text-only here; avoid requesting arbitrary image URLs from Markdown.
  for (const image of article.querySelectorAll('img')) image.replaceWith(document.createTextNode(image.alt));
}

async function showPage() {
  const version = ++requestVersion;
  const path = currentPage();
  article.textContent = 'Loading documentation…';
  outlineSections = [];
  document.getElementById('outline').replaceChildren();
  document.getElementById('pagination').replaceChildren();
  const breadcrumbs = document.getElementById('breadcrumbs');
  breadcrumbs.replaceChildren(link('README.md', 'Documentation'), document.createTextNode(` / ${pageTitle(path)}`));
  renderTree();
  try {
    const response = await fetch(`/api/documentation/page?path=${encodeURIComponent(path)}`);
    if (!response.ok) throw new Error(response.status === 404 ? 'This documentation page was not found. Choose a page from the sidebar.' : 'Could not load this page. Please try again.');
    const data = await response.json();
    if (version !== requestVersion) return;
    // HTML is generated by MarkdownIt with raw HTML disabled on the server.
    const template = document.createElement('template');
    template.innerHTML = data.html;
    for (const image of template.content.querySelectorAll('img')) image.replaceWith(document.createTextNode(image.alt));
    article.replaceChildren(template.content);
    rewriteLinks(path);
    buildOutline();
    renderDiagrams().then(() => {
      if (version === requestVersion && location.hash) {
        document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
      }
    });
    document.title = `${article.querySelector('h1')?.textContent || path} — RegGraph AI Docs`;
    const index = files.indexOf(path);
    for (const [offset, label] of [[-1, '← Previous'], [1, 'Next →']]) {
      const next = files[index + offset];
      if (!next) continue;
      const anchor = link(next, pageTitle(next));
      anchor.className = offset < 0 ? 'previous-page' : 'next-page';
      const caption = document.createElement('small');
      caption.textContent = label;
      anchor.prepend(caption);
      document.getElementById('pagination').append(anchor);
    }
    if (location.hash) document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView();
  } catch (error) {
    if (version === requestVersion) article.textContent = error.message;
  }
}

document.getElementById('search').addEventListener('input', renderTree);
document.addEventListener('click', event => {
  const anchor = event.target.closest('a');
  if (!anchor || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
  const target = new URL(anchor.href);
  if (target.origin !== location.origin || target.pathname !== '/documentation' || anchor.getAttribute('href').startsWith('#')) return;
  event.preventDefault();
  if ((target.searchParams.get('page') || 'README.md') === currentPage() && target.hash) {
    history.pushState(null, '', target);
    document.getElementById(decodeURIComponent(target.hash.slice(1)))?.scrollIntoView();
    scheduleOutlineUpdate();
    return;
  }
  history.pushState(null, '', target);
  window.scrollTo(0, 0);
  showPage();
});
window.addEventListener('popstate', showPage);

(async () => {
  try {
    const response = await fetch('/api/documentation');
    if (!response.ok) throw new Error('Could not load documentation. Refresh to retry.');
    const index = await response.json();
    files = index.files;
    titles = index.titles || {};
    await showPage();
  } catch (error) {
    article.textContent = error.message;
  }
})();
