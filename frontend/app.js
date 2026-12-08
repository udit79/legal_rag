const App = {
  isDark: true,
  currentView: 'initial', // 'initial' (upload first screen) | 'dashboard'
  physicsEnabled: true,
  hoveredNode: null,
  draggedNode: null,
  nodes: [],
  edges: [],
  graphLoaded: false,
  graphVisualAssets: [],
  stagedDocName: '',
  // Configuration & Settings State
  apiBaseUrl: (() => {
    const saved = localStorage.getItem('reg_api_url');
    const isOldDemoServer = saved && /^(https?:\/\/)(localhost|127\.0\.0\.1):3000\/?$/.test(saved);
    return (!saved || isOldDemoServer)
      ? (window.REGGRAPH_API_BASE_URL || 'http://127.0.0.1:8000')
      : saved;
  })(),
  apiMode: localStorage.getItem('reg_api_mode') || 'auto', // 'auto' | 'live' | 'standalone'
  apiToken: localStorage.getItem('reg_api_token') || '',
  openAiKey: localStorage.getItem('reg_openai_key') || '',
  graphSource: localStorage.getItem('reg_graph_source') || 'hybrid', // 'neo4j' | 'd3' | 'hybrid'
  physicsParams: {
    repulsion: parseInt(localStorage.getItem('reg_phys_repulsion') || '-240', 10),
    springLength: parseInt(localStorage.getItem('reg_phys_distance') || '80', 10),
    collision: parseInt(localStorage.getItem('reg_phys_collision') || '18', 10)
  },
  ragConfidenceMin: parseFloat(localStorage.getItem('reg_rag_conf') || '0.70'),
  isChatExpanded: false,
  chatHistory: [],
  chatConversationId: localStorage.getItem('legal_chat_conversation_id') || null,
  chatDocuments: [],
  pendingSkillHint: null,
  analysisInFlight: false,
  analysisRequestId: 0,
  analysisAbortController: null,
  activeRedlines: {},
  demoDocumentMeta: null,
  demoSummaryData: null,
  demoRiskData: null,
  // Graph & Risk Sparkline Curves (synced dynamically to loaded Neo4j / API graph data)
  entitiesDataNormalized: [0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14],
  flaggedDataNormalized: [0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14]
};

function apiBaseUrl() {
  const configured = (App.apiBaseUrl || window.REGGRAPH_API_BASE_URL || 'http://127.0.0.1:8000').trim();
  return configured.replace(/\/+$/, '');
}

function apiUrl(path) {
  return `${apiBaseUrl()}${path.startsWith('/') ? path : `/${path}`}`;
}

function demoUrl(path) {
  const base = (window.location.protocol === 'file:' ? 'http://127.0.0.1:3000' : window.location.origin).replace(/\/+$/, '');
  return `${base}${path.startsWith('/') ? path : `/${path}`}`;
}

function effectiveOpenAiKey() {
  const direct = (App.openAiKey || '').trim();
  if (direct) return direct;
  const fallbackTok = (App.apiToken || '').trim();
  return fallbackTok.startsWith('sk-') ? fallbackTok : '';
}

function apiHeaders() {
  const tok = (App.apiToken || '').trim();
  return (tok && !tok.startsWith('sk-')) ? { 'Authorization': `Bearer ${tok}` } : {};
}

function demoHeaders() {
  const key = effectiveOpenAiKey();
  return key ? { 'X-OpenAI-API-Key': key } : {};
}

function apiErrorMessage(payload, statusCode) {
  const detail = payload && payload.detail;
  if (typeof detail === 'string') return detail;
  if (detail) return JSON.stringify(detail);
  return `API request failed with HTTP ${statusCode}`;
}

// ------------------------------------------------------------------
// 1. FLOW SWITCHER: INITIAL UPLOAD (NO SIDEBAR) VS DASHBOARD
// ------------------------------------------------------------------
function returnToUploadFirstScreen() {
  App.currentView = 'initial';
  document.getElementById('screenInitialUpload').style.display = 'flex';
  document.getElementById('screenDashboardAnalytics').style.display = 'none';

  // Reset staged / processing states
  document.getElementById('initialStagedRow').style.display = 'none';
  document.getElementById('initialTriggerBtnWrapper').style.display = 'none';
  document.getElementById('initialProcessingScan').style.display = 'none';
}

function enterDashboardAnalyticsScreen() {
  App.currentView = 'dashboard';
  document.getElementById('screenInitialUpload').style.display = 'none';
  document.getElementById('screenDashboardAnalytics').style.display = 'flex';

  const nameEl = document.getElementById('docProfileFileName');
  if (nameEl) nameEl.textContent = App.stagedDocName;
  const sizeEl = document.getElementById('docProfileFileSize');
  if (sizeEl) {
    if (App.demoDocumentMeta?.size_str) {
      sizeEl.textContent = App.demoDocumentMeta.size_str;
    } else if (stagedFileObject && Number.isFinite(stagedFileObject.size)) {
      const mb = stagedFileObject.size / (1024 * 1024);
      sizeEl.textContent = mb >= 0.1 ? `${mb.toFixed(1)} MB` : `${Math.max(1, Math.round(stagedFileObject.size / 1024))} KB`;
    } else {
      sizeEl.textContent = 'Graph Corpus';
    }
  }

  switchWorkspaceTab('qa');

  // Initialize graph canvas & real-data live floating waves
  setTimeout(() => {
    initGraph();
    startRealDataLiveWaves();
    reloadGraphWithCurrentSettings();
  }, 40);
}

// ------------------------------------------------------------------
// 2. INITIAL UPLOAD ACTIONS
// ------------------------------------------------------------------
const initialDropZone = document.getElementById('initialDropZone');
const mainPdfFileInput = document.getElementById('mainPdfFileInput');
let stagedFileObject = null;

initialDropZone.addEventListener('dragover', (e) => {
  e.preventDefault();
  initialDropZone.classList.add('drag-active');
});
initialDropZone.addEventListener('dragleave', () => initialDropZone.classList.remove('drag-active'));
initialDropZone.addEventListener('drop', (e) => {
  e.preventDefault();
  initialDropZone.classList.remove('drag-active');
  if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
    const file = e.dataTransfer.files[0];
    onFileSelected(file.name, file);
    executeDocumentAnalyticsFlow();
  }
});

mainPdfFileInput.addEventListener('change', (e) => {
  if (e.target.files.length > 0) {
    const file = e.target.files[0];
    onFileSelected(file.name, file);
    executeDocumentAnalyticsFlow();
    e.target.value = '';
  }
});

function stageSampleDocument() {
  openExistingKnowledgeGraph();
}

function openExistingKnowledgeGraph() {
  stagedFileObject = null;
  App.stagedDocName = 'Current Neo4j corpus';
  App.demoDocumentMeta = null;
  App.demoSummaryData = null;
  App.demoRiskData = null;
  resetAnalysisPanels();
  resetChatThreadForDocument(App.stagedDocName);
  enterDashboardAnalyticsScreen();
}

function onFileSelected(filename, fileObj = null) {
  stagedFileObject = fileObj;
  App.stagedDocName = filename;
  document.getElementById('initialStagedName').textContent = filename;
  document.getElementById('initialStagedRow').style.display = 'flex';
  document.getElementById('initialTriggerBtnWrapper').style.display = 'block';
}

function unstageDocument() {
  stagedFileObject = null;
  document.getElementById('initialStagedRow').style.display = 'none';
  document.getElementById('initialTriggerBtnWrapper').style.display = 'none';
  document.getElementById('initialProcessingScan').style.display = 'none';
}

function createIngestionProgressId() {
  if (window.crypto?.randomUUID) return window.crypto.randomUUID();
  const bytes = new Uint8Array(16);
  if (window.crypto?.getRandomValues) {
    window.crypto.getRandomValues(bytes);
  } else {
    for (let index = 0; index < bytes.length; index += 1) {
      bytes[index] = Math.floor(Math.random() * 256);
    }
  }
  return Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('');
}

function uploadPdfWithProgress(file, progressId, onUploadProgress) {
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    formData.append('file', file);
    const xhr = new XMLHttpRequest();
    xhr.open('POST', apiUrl('/ingestion'));
    Object.entries(apiHeaders()).forEach(([name, value]) => {
      xhr.setRequestHeader(name, value);
    });
    xhr.setRequestHeader('X-Ingestion-Progress-ID', progressId);
    xhr.upload.addEventListener('progress', event => {
      if (event.lengthComputable) {
        onUploadProgress(event.loaded, event.total);
      }
    });
    xhr.onload = () => {
      if (!xhr.status) {
        reject(new Error('The ingestion API connection was interrupted.'));
        return;
      }
      let payload = {};
      try {
        payload = JSON.parse(xhr.responseText || '{}');
      } catch {
        payload = {};
      }
      resolve({
        ok: xhr.status >= 200 && xhr.status < 300,
        status: xhr.status,
        payload
      });
    };
    xhr.onerror = () => reject(new Error('The ingestion API could not be reached.'));
    xhr.onabort = () => reject(new Error('The PDF upload was interrupted.'));
    xhr.send(formData);
  });
}

function startIngestionProgressPolling(progressId, onProgress) {
  let stopped = false;
  let activeController = null;
  let warningLogged = false;
  const pollingTask = (async () => {
    while (!stopped) {
      activeController = new AbortController();
      try {
        const response = await fetch(
          apiUrl(`/ingestion/progress/${encodeURIComponent(progressId)}`),
          { headers: apiHeaders(), signal: activeController.signal }
        );
        if (response.ok) {
          onProgress(await response.json());
        } else if (response.status !== 404) {
          throw new Error(`Progress endpoint returned HTTP ${response.status}`);
        }
      } catch (error) {
        if (!stopped && !warningLogged) {
          console.warn('Live ingestion progress is temporarily unavailable.', error);
          warningLogged = true;
        }
      } finally {
        activeController = null;
      }
      if (!stopped) await new Promise(resolve => setTimeout(resolve, 450));
    }
  })();
  return async () => {
    stopped = true;
    activeController?.abort();
    await pollingTask;
  };
}

async function executeDocumentAnalyticsFlow() {
  if (App.apiMode === 'standalone') {
    const scan = document.getElementById('initialProcessingScan');
    scan.style.display = 'flex';
    document.getElementById('initialProcTitle').textContent = 'Live ingestion is disabled in offline demo mode';
    document.getElementById('initialProcSub').textContent = 'Select Live API in Settings to upload this PDF to the backend.';
    document.getElementById('initialTriggerBtnWrapper').style.display = 'block';
    return;
  }
  resetAnalysisPanels();
  if (!stagedFileObject) {
    openExistingKnowledgeGraph();
    return;
  }
  document.getElementById('initialTriggerBtnWrapper').style.display = 'none';
  const scan = document.getElementById('initialProcessingScan');
  scan.style.display = 'flex';

  const pBar = document.getElementById('initialProcBar');
  const pNum = document.getElementById('initialProcNum');
  const pTitle = document.getElementById('initialProcTitle');
  const pSub = document.getElementById('initialProcSub');

  let displayedPercent = 0;
  const updateProgress = (percent, title, subtitle, numberLabel) => {
    displayedPercent = Math.max(displayedPercent, Math.min(100, percent));
    if (pBar) pBar.style.width = `${displayedPercent}%`;
    if (pNum) pNum.textContent = numberLabel || `${displayedPercent}%`;
    if (pTitle) pTitle.textContent = title;
    if (pSub) pSub.textContent = subtitle;
  };
  updateProgress(0, 'Uploading PDF…', 'Preparing upload to the ingestion API.', '0%');
  const progressId = createIngestionProgressId();
  const stopProgressPolling = startIngestionProgressPolling(progressId, progress => {
    const failed = progress.status === 'failed';
    const completed = progress.status === 'succeeded';
    updateProgress(
      progress.percent,
      failed ? 'Ingestion failed' : completed ? 'Ingestion completed' : progress.message,
      progress.error_code || progress.message,
      completed ? 'Done' : `Stage ${progress.step}/${progress.total_steps}`
    );
  });

  try {
    let payload;
    let usedDemo = false;
    let liveResponse;
    try {
      liveResponse = await uploadPdfWithProgress(
        stagedFileObject,
        progressId,
        (loaded, total) => {
          const fraction = total > 0 ? loaded / total : 0;
          const uploadPercent = Math.round(fraction * 10);
          updateProgress(
            uploadPercent,
            'Uploading PDF…',
            `${Math.round(fraction * 100)}% of the file uploaded.`,
            `${Math.round(fraction * 100)}%`
          );
        }
      );
    } catch (liveErr) {
      if (App.apiMode === 'live') throw liveErr;
      usedDemo = true;
      const formData = new FormData();
      formData.append('file', stagedFileObject);
      const demoResponse = await fetch(demoUrl('/api/upload'), {
        method: 'POST', headers: demoHeaders(), body: formData
      });
      payload = await demoResponse.json().catch(() => ({}));
      if (!demoResponse.ok) {
        throw new Error(apiErrorMessage(payload, demoResponse.status));
      }
    }
    if (!usedDemo) {
      payload = liveResponse.payload;
      if (!liveResponse.ok) {
        throw new Error(apiErrorMessage(payload, liveResponse.status));
      }
    }
    if (usedDemo && payload.graph) {
      const normalized = normalizeNeo4jGraph({
        nodes: (payload.graph.nodes || []).map(n => ({ ...n, labels: [n.role || 'ENTITY'], properties: { ...n, name: n.label } })),
        relationships: payload.graph.edges || []
      });
      App.backendNodes = normalized.nodes;
      App.backendEdges = normalized.edges;
      App.graphLoaded = true;
      App.demoActive = true;
      App.demoDocumentMeta = payload.document || null;
      App.demoSummaryData = payload.summary || null;
      App.demoRiskData = payload.risks || null;
      if (payload.document?.name) App.stagedDocName = payload.document.name;
      renderSummaryAndRisksFromPayload(payload);
      resetChatThreadForDocument(App.stagedDocName, payload.document?.page_count);
    } else {
      App.demoDocumentMeta = {
        name: App.stagedDocName,
        size_str: stagedFileObject ? `${Math.max(1, Math.round(stagedFileObject.size / 1024))} KB` : 'PDF'
      };
      App.demoSummaryData = null;
      App.demoRiskData = null;
      resetChatThreadForDocument(App.stagedDocName);
    }
    updateProgress(
      100,
      '✓ Ingestion completed',
      usedDemo
        ? `Parsed ${payload.document?.name || stagedFileObject.name} via local server.`
        : 'Ingestion and Neo4j graph indexing completed. Refreshing the graph.',
      'Done'
    );
    await new Promise(resolve => setTimeout(resolve, 400));
    finishProcessingAndEnterDashboard();
  } catch (error) {
    updateProgress(
      displayedPercent,
      'Ingestion failed',
      error.message || 'The ingestion API could not be reached.',
      'Error'
    );
    document.getElementById('initialTriggerBtnWrapper').style.display = 'block';
  } finally {
    await stopProgressPolling();
  }
}

function finishProcessingAndEnterDashboard() {
  enterDashboardAnalyticsScreen();
}

// ------------------------------------------------------------------
// 3. THEME TOGGLE (LIGHT & DARK MODE WITH PERSISTENCE)
// ------------------------------------------------------------------
function applyThemeState(isDark) {
  App.isDark = isDark;
  document.documentElement.classList.toggle('light', !isDark);
  document.documentElement.classList.toggle('dark', isDark);
  localStorage.setItem('reg_theme', isDark ? 'dark' : 'light');

  document.querySelectorAll('.theme-label-slot').forEach(el => {
    el.textContent = isDark ? 'Light' : 'Dark';
  });
  document.querySelectorAll('.theme-icon-orb').forEach(el => {
    el.textContent = isDark ? '☼' : '🌙';
  });
  document.querySelectorAll('.analysis-markdown').forEach(renderAnalysisDiagrams);
}

function toggleTheme() {
  applyThemeState(!App.isDark);
}

// ------------------------------------------------------------------
// 4. REAL DATA LIVE SPARKLINE WAVES (SYNCED TO GRAPH & BACKEND DATA)
// ------------------------------------------------------------------
let liveWaveTimerId = null;
let waveBreathTime = 0;
const waveDimsByCanvas = {};

function updateWaveCanvasDimensions() {
  const dpr = window.devicePixelRatio || 1;
  ['cyanWaveCanvas', 'redWaveCanvas'].forEach(id => {
    const c = document.getElementById(id);
    if (c) {
      const w = c.clientWidth || 82;
      const h = c.clientHeight || 28;
      if (c.width !== Math.floor(w * dpr) || c.height !== Math.floor(h * dpr)) {
        c.width = Math.floor(w * dpr);
        c.height = Math.floor(h * dpr);
      }
      waveDimsByCanvas[id] = { w, h, dpr };
    }
  });
}

function syncWavesFromGraph(nodes, edges) {
  const nList = Array.isArray(nodes) ? nodes : [];
  const eList = Array.isArray(edges) ? edges : [];
  const nodeDeltaEl = document.getElementById('graphNodeDelta');
  const edgeDeltaEl = document.getElementById('graphEdgeDelta');
  const cyanCanvas = document.getElementById('cyanWaveCanvas');
  const redCanvas = document.getElementById('redWaveCanvas');

  if (nList.length === 0) {
    App.entitiesDataNormalized = [0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14];
    App.flaggedDataNormalized = [0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14, 0.14];
    if (nodeDeltaEl) nodeDeltaEl.textContent = '0 types';
    if (edgeDeltaEl) edgeDeltaEl.textContent = '0 risk';
    if (cyanCanvas) cyanCanvas.title = 'No graph nodes loaded yet';
    if (redCanvas) redCanvas.title = 'No graph relationships loaded yet';
    updateWaveCanvasDimensions();
    return;
  }

  // Degree map per node ID
  const degree = {};
  nList.forEach(n => { degree[n.id] = 0; });
  eList.forEach(e => {
    degree[e.s] = (degree[e.s] || 0) + 1;
    degree[e.t] = (degree[e.t] || 0) + 1;
  });

  // Bucket 8 real distribution slices from loaded graph nodes & relationships
  const entRaw = [];
  const relRaw = [];
  const bucketCount = 8;
  for (let b = 0; b < bucketCount; b++) {
    const startIdx = Math.floor((b * nList.length) / bucketCount);
    const endIdx = Math.max(startIdx + 1, Math.floor(((b + 1) * nList.length) / bucketCount));
    const slice = nList.slice(startIdx, endIdx);
    const totalDeg = slice.reduce((acc, nd) => acc + (degree[nd.id] || 0), 0);
    const riskScore = slice.reduce((acc, nd) => {
      const lbl = ((nd.labels && nd.labels[0]) || nd.type || '').toUpperCase();
      const boost = (lbl.includes('RISK') || lbl.includes('FINDING')) ? 2.5 : (lbl.includes('OBLIGATION') ? 1.2 : 0.4);
      return acc + boost + (degree[nd.id] || 0) * 0.35;
    }, 0);
    entRaw.push(slice.length + totalDeg * 0.35);
    relRaw.push(riskScore);
  }

  const minE = Math.min(...entRaw), maxE = Math.max(...entRaw);
  const spanE = Math.max(1e-6, maxE - minE);
  App.entitiesDataNormalized = entRaw.map(v => Number((0.18 + 0.76 * ((v - minE) / spanE)).toFixed(2)));

  const minR = Math.min(...relRaw), maxR = Math.max(...relRaw);
  const spanR = Math.max(1e-6, maxR - minR);
  App.flaggedDataNormalized = relRaw.map(v => Number((0.16 + 0.78 * ((v - minR) / spanR)).toFixed(2)));

  const distinctLabels = new Set(nList.map(n => ((n.labels && n.labels[0]) || n.type || 'ENTITY').toUpperCase())).size;
  const riskNodeCount = nList.filter(n => {
    const lbl = ((n.labels && n.labels[0]) || n.type || '').toUpperCase();
    return lbl.includes('RISK') || lbl.includes('FINDING');
  }).length;
  if (nodeDeltaEl) nodeDeltaEl.textContent = `${distinctLabels} type${distinctLabels === 1 ? '' : 's'}`;
  if (edgeDeltaEl) edgeDeltaEl.textContent = `${riskNodeCount} risk${riskNodeCount === 1 ? '' : 's'}`;
  if (cyanCanvas) {
    cyanCanvas.title = `Graph density across ${nList.length} Neo4j nodes (${distinctLabels} types): ${App.entitiesDataNormalized.map(v => Math.round(v * 100) + '%').join(' → ')}`;
  }
  if (redCanvas) {
    redCanvas.title = `Relationship & risk weight across ${eList.length} edges (${riskNodeCount} risk/finding nodes): ${App.flaggedDataNormalized.map(v => Math.round(v * 100) + '%').join(' → ')}`;
  }
  updateWaveCanvasDimensions();
}

function startRealDataLiveWaves() {
  if (liveWaveTimerId) cancelAnimationFrame(liveWaveTimerId);
  updateWaveCanvasDimensions();
  if (!window._waveResizeBound) {
    window._waveResizeBound = true;
    window.addEventListener('resize', updateWaveCanvasDimensions, { passive: true });
  }

  function renderWaveLoop() {
    waveBreathTime += 0.04;

    const cyanStroke = App.isDark ? '#38bdf8' : '#0284c7';
    const cyanGradTop = App.isDark ? 'rgba(56, 189, 248, 0.38)' : 'rgba(2, 132, 199, 0.25)';
    const cyanGradBottom = App.isDark ? 'rgba(56, 189, 248, 0.0)' : 'rgba(2, 132, 199, 0.0)';
    drawFastBezierRealWave('cyanWaveCanvas', App.entitiesDataNormalized, waveBreathTime, cyanStroke, cyanGradTop, cyanGradBottom);

    const redStroke = App.isDark ? '#f43f5e' : '#e11d48';
    const redGradTop = App.isDark ? 'rgba(244, 63, 94, 0.38)' : 'rgba(225, 29, 72, 0.25)';
    const redGradBottom = App.isDark ? 'rgba(244, 63, 94, 0.0)' : 'rgba(225, 29, 72, 0.0)';
    drawFastBezierRealWave('redWaveCanvas', App.flaggedDataNormalized, waveBreathTime * 1.1 + 1.2, redStroke, redGradTop, redGradBottom);

    liveWaveTimerId = requestAnimationFrame(renderWaveLoop);
  }

  renderWaveLoop();
}

// Smooth Catmull-Rom Bezier Spline faithfully plotting real graph/DB milestone values
function drawFastBezierRealWave(canvasId, normalizedData, time, strokeColor, gradTop, gradBottom) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !Array.isArray(normalizedData) || normalizedData.length < 2) return;

  const dims = waveDimsByCanvas[canvasId] || { w: canvas.clientWidth || 180, h: canvas.clientHeight || 44, dpr: window.devicePixelRatio || 1 };
  const w = dims.w;
  const h = dims.h;
  const dpr = dims.dpr;

  const ctx = canvas.getContext('2d');
  ctx.save();
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const n = normalizedData.length;
  const padX = 4;
  const usableW = Math.max(10, w - padX * 2);
  const stepX = usableW / (n - 1);

  const pts = [];
  for (let i = 0; i < n; i++) {
    const x = padX + i * stepX;
    const baseNorm = Math.max(0.05, Math.min(1.0, Number(normalizedData[i]) || 0.14));
    const y = Math.max(4, Math.min(h - 4, h - (baseNorm * (h - 9) + 4)));
    pts.push({ x, y });
  }

  ctx.beginPath();
  ctx.moveTo(pts[0].x, h);
  ctx.lineTo(pts[0].x, pts[0].y);

  for (let i = 0; i < n - 1; i++) {
    const p0 = pts[Math.max(0, i - 1)];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[Math.min(n - 1, i + 2)];

    const cp1x = p1.x + (p2.x - p0.x) / 6.0;
    const cp1y = Math.max(2, Math.min(h - 2, p1.y + (p2.y - p0.y) / 6.0));
    const cp2x = p2.x - (p3.x - p1.x) / 6.0;
    const cp2y = Math.max(2, Math.min(h - 2, p2.y - (p3.y - p1.y) / 6.0));

    ctx.bezierCurveTo(cp1x, cp1y, cp2x, cp2y, p2.x, p2.y);
  }
  ctx.lineTo(pts[n - 1].x, h);
  ctx.closePath();

  const grad = ctx.createLinearGradient(0, 0, 0, h);
  grad.addColorStop(0, gradTop);
  grad.addColorStop(1, gradBottom);
  ctx.fillStyle = grad;
  ctx.fill();

  ctx.beginPath();
  ctx.moveTo(pts[0].x, pts[0].y);
  for (let i = 0; i < n - 1; i++) {
    const p0 = pts[Math.max(0, i - 1)];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = pts[Math.min(n - 1, i + 2)];

    const cp1x = p1.x + (p2.x - p0.x) / 6.0;
    const cp1y = Math.max(2, Math.min(h - 2, p1.y + (p2.y - p0.y) / 6.0));
    const cp2x = p2.x - (p3.x - p1.x) / 6.0;
    const cp2y = Math.max(2, Math.min(h - 2, p2.y - (p3.y - p1.y) / 6.0));

    ctx.bezierCurveTo(cp1x, cp1y, cp2x, cp2y, p2.x, p2.y);
  }
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = 2.2;
  ctx.lineCap = 'round';
  ctx.stroke();

  pts.forEach((pt, idx) => {
    if (idx > 0 && idx < n - 1) {
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 1.5, 0, Math.PI * 2);
      ctx.fillStyle = strokeColor;
      ctx.fill();
    }
  });

  const last = pts[n - 1];
  const haloR = 3.5 + (Math.sin(time * 1.6) + 1) * 1.2;
  ctx.beginPath();
  ctx.arc(last.x, last.y, haloR, 0, Math.PI * 2);
  ctx.fillStyle = gradTop;
  ctx.fill();

  ctx.beginPath();
  ctx.arc(last.x, last.y, 2.8, 0, Math.PI * 2);
  ctx.fillStyle = strokeColor;
  ctx.fill();

  ctx.restore();
}

let graphAnimId = null;
let graphListenersAttached = false;
let activeGraphResizeHandler = null;

function initGraph() {
  const canvas = document.getElementById('graphRendererCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const box = document.getElementById('canvasBox');
  const dpr = window.devicePixelRatio || 1;

  let width = box.clientWidth || 600;
  let height = box.clientHeight || 410;
  canvas.width = Math.floor(width * dpr);
  canvas.height = Math.floor(height * dpr);
  canvas.style.width = width + 'px';
  canvas.style.height = height + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  function getOrbitGeometry(w, h) {
    const cx = w * 0.50;
    const cy = h * 0.455;
    const safeRx = Math.max(105, w * 0.50 - 94);
    const safeRy = Math.max(96, Math.min(cy - 34, h - cy - 78));
    const outerR = Math.min(safeRx, safeRy);
    const innerR = Math.max(70, outerR * 0.56);
    const midR = outerR * 0.78;
    return { cx, cy, innerR, midR, outerR };
  }

  let geom = getOrbitGeometry(width, height);

  const sourceNodes = App.backendNodes || [];
  let orderedNodes = [];
  if (sourceNodes.length > 0) {
    const hubIdx = Math.max(0, sourceNodes.findIndex(n => n.type === 'hub'));
    orderedNodes = [
      sourceNodes[hubIdx],
      ...sourceNodes.filter((_, i) => i !== hubIdx)
    ];
  }

  const satCount = Math.max(0, orderedNodes.length - 1);
  const useThreeRings = satCount > 12;
  const innerCount = satCount <= 3 ? satCount : (useThreeRings ? Math.min(6, Math.max(4, Math.round(satCount * 0.2))) : Math.min(4, Math.max(3, Math.round(satCount * 0.34))));
  const midCount = useThreeRings ? Math.max(0, Math.round((satCount - innerCount) * 0.42)) : 0;
  const outerCount = Math.max(0, satCount - innerCount - midCount);

  function assignNodeHome(n, satIdx, currentGeom) {
    if (satIdx < 0) {
      n.homeX = currentGeom.cx;
      n.homeY = currentGeom.cy;
      return;
    }
    let ringR = currentGeom.innerR;
    let angle = -Math.PI / 2;
    if (satIdx < innerCount) {
      ringR = currentGeom.innerR;
      angle = -Math.PI / 2 + (satIdx * Math.PI * 2) / Math.max(1, innerCount);
    } else if (midCount > 0 && satIdx < innerCount + midCount) {
      const mIdx = satIdx - innerCount;
      ringR = currentGeom.midR;
      angle = -Math.PI / 2 + (Math.PI / Math.max(1, midCount)) + (mIdx * Math.PI * 2) / Math.max(1, midCount);
    } else {
      const outerIdx = satIdx - innerCount - midCount;
      ringR = currentGeom.outerR;
      angle = -Math.PI / 2 + (Math.PI / Math.max(1, outerCount)) + (outerIdx * Math.PI * 2) / Math.max(1, outerCount);
    }
    n.homeX = currentGeom.cx + Math.cos(angle) * ringR;
    n.homeY = currentGeom.cy + Math.sin(angle) * ringR;
  }

  const nodes = orderedNodes.map((n, idx) => {
    const nodeCopy = { ...n, vx: 0, vy: 0, satIdx: idx - 1, userPinned: false };
    assignNodeHome(nodeCopy, idx - 1, geom);
    nodeCopy.x = nodeCopy.homeX;
    nodeCopy.y = nodeCopy.homeY;
    return nodeCopy;
  });

  const edges = App.graphLoaded ? (App.backendEdges || []) : [];
  App.nodes = nodes;
  App.edges = edges;

  function stepPhysics() {
    if (!App.physicsEnabled) return;
    const repulsion = Math.abs(App.physicsParams.repulsion || -240) * 1.4;
    const springK = 0.0014;
    const springLength = App.physicsParams.springLength || 80;
    const friction = 0.82;
    const collisionPad = (App.physicsParams.collision || 18) + 20;

    nodes.forEach((n, idx) => {
      if (n === App.draggedNode || n.userPinned) return;
      const homeK = idx === 0 ? 0.085 : 0.042;
      n.vx += (n.homeX - n.x) * homeK;
      n.vy += (n.homeY - n.y) * homeK;
    });

    for (let i = 0; i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        const dx = nodes[j].x - nodes[i].x;
        const dy = nodes[j].y - nodes[i].y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        let f = Math.min(0.6, repulsion / (dist * dist));
        const minDist = nodes[i].r + nodes[j].r + collisionPad;
        if (dist < minDist) {
          f += (minDist - dist) * 0.035;
        }
        const fx = (dx / dist) * f;
        const fy = (dy / dist) * f;

        if (nodes[i] !== App.draggedNode && !nodes[i].userPinned) { nodes[i].vx -= fx; nodes[i].vy -= fy; }
        if (nodes[j] !== App.draggedNode && !nodes[j].userPinned) { nodes[j].vx += fx; nodes[j].vy += fy; }
      }
    }

    edges.forEach(e => {
      const a = nodes.find(n => n.id === e.s);
      const b = nodes.find(n => n.id === e.t);
      if (!a || !b) return;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dist = Math.sqrt(dx * dx + dy * dy) || 1;
      const f = (dist - springLength) * springK;
      const fx = (dx / dist) * f;
      const fy = (dy / dist) * f;

      if (a !== App.draggedNode && !a.userPinned) { a.vx += fx; a.vy += fy; }
      if (b !== App.draggedNode && !b.userPinned) { b.vx -= fx; b.vy -= fy; }
      e.pulse = (e.pulse + 0.007) % 1;
    });

    nodes.forEach(n => {
      if (n === App.draggedNode) return;
      if (n.userPinned) {
        n.x = n.homeX;
        n.y = n.homeY;
        n.vx = 0;
        n.vy = 0;
        return;
      }
      n.vx *= friction;
      n.vy *= friction;
      n.x += n.vx;
      n.y += n.vy;

      n.x = Math.max(n.r + 56, Math.min(width - n.r - 56, n.x));
      n.y = Math.max(n.r + 28, Math.min(height - n.r - 68, n.y));
    });
  }

  function renderFrame() {
    ctx.clearRect(0, 0, width, height);
    const isDark = App.isDark;

    // Aligned Concentric Orbit Circles centered at hub
    ctx.save();
    ctx.translate(geom.cx, geom.cy);

    const orbitColor1 = isDark ? 'rgba(6, 182, 212, 0.16)' : 'rgba(99, 102, 241, 0.18)';
    const orbitColor2 = isDark ? 'rgba(168, 85, 247, 0.10)' : 'rgba(6, 182, 212, 0.13)';
    const orbitColor3 = isDark ? 'rgba(99, 102, 241, 0.18)' : 'rgba(168, 85, 247, 0.20)';

    ctx.beginPath();
    ctx.arc(0, 0, geom.outerR, 0, Math.PI * 2);
    ctx.strokeStyle = orbitColor1;
    ctx.lineWidth = 1.25;
    ctx.stroke();

    ctx.beginPath();
    ctx.setLineDash([4, 6]);
    ctx.arc(0, 0, geom.midR, 0, Math.PI * 2);
    ctx.strokeStyle = orbitColor2;
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.beginPath();
    ctx.arc(0, 0, geom.innerR, 0, Math.PI * 2);
    ctx.strokeStyle = orbitColor3;
    ctx.lineWidth = 1.15;
    ctx.stroke();

    ctx.restore();

    // Laser Edges
    const edgeBaseColor = isDark ? 'rgba(99, 102, 241, 0.28)' : 'rgba(99, 102, 241, 0.25)';
    const edgePulseColor = isDark ? '#c084fc' : '#6366f1';

    edges.forEach(e => {
      const a = nodes.find(n => n.id === e.s);
      const b = nodes.find(n => n.id === e.t);
      if (!a || !b) return;

      const isHovered = (App.hoveredNode && (App.hoveredNode === a || App.hoveredNode === b));

      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.strokeStyle = isHovered ? (isDark ? '#818cf8' : '#4338ca') : edgeBaseColor;
      ctx.lineWidth = isHovered ? 2.5 : 1.3;
      ctx.stroke();

      const px = a.x + (b.x - a.x) * e.pulse;
      const py = a.y + (b.y - a.y) * e.pulse;
      ctx.beginPath();
      ctx.arc(px, py, 2.5, 0, Math.PI * 2);
      ctx.fillStyle = edgePulseColor;
      ctx.fill();
    });

    // Nodes (Adaptive High-Contrast Rendering)
    nodes.forEach(n => {
      const isHover = (App.hoveredNode === n);

      // Glow Halo
      const glow = ctx.createRadialGradient(n.x, n.y, n.r * 0.3, n.x, n.y, n.r + 20);
      glow.addColorStop(0, n.color + (isDark ? '66' : '33'));
      glow.addColorStop(1, 'transparent');
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r + 20, 0, Math.PI * 2);
      ctx.fillStyle = glow;
      ctx.fill();

      // Node Body Circle
      ctx.beginPath();
      ctx.arc(n.x, n.y, n.r + (isHover ? 3 : 0), 0, Math.PI * 2);
      ctx.fillStyle = isDark ? 'rgba(8, 12, 32, 0.92)' : '#ffffff';
      ctx.fill();

      // Outer Stroke Ring
      ctx.strokeStyle = n.color;
      ctx.lineWidth = isHover ? 3 : 2.2;
      ctx.stroke();

      // Inner Icon Glyph
      ctx.font = '13px "Plus Jakarta Sans", sans-serif';
      ctx.fillStyle = isDark ? '#ffffff' : (n.color === '#ef4444' ? '#dc2626' : (n.color === '#10b981' ? '#059669' : '#3730a3'));
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(n.icon, n.x, n.y);

      // Node Label (Measure BOTH primary label & sublabel so pill NEVER clips text)
      ctx.font = '600 11px "Plus Jakarta Sans", sans-serif';
      const labelWidth = ctx.measureText(n.label || '').width;
      let subWidth = 0;
      if (n.sub) {
        ctx.font = '500 9.5px "Plus Jakarta Sans", sans-serif';
        subWidth = ctx.measureText(n.sub).width;
      }
      const textWidth = Math.max(labelWidth, subWidth);

      const pillW = textWidth + 18;
      let pillX = n.x - pillW / 2;
      pillX = Math.max(8, Math.min(width - pillW - 8, pillX));
      const textX = pillX + pillW / 2;

      // If node is close to bottom, flip the label pill ABOVE the node
      const placeAbove = (n.y > height - 74);
      const pillH = n.sub ? 33 : 19;
      let pillY = placeAbove ? (n.y - n.r - pillH - 6) : (n.y + n.r + 6);
      pillY = Math.max(6, Math.min(height - pillH - 6, pillY));

      ctx.beginPath();
      if (ctx.roundRect) {
        ctx.roundRect(pillX, pillY, pillW, pillH, 6);
      } else {
        ctx.rect(pillX, pillY, pillW, pillH);
      }
      ctx.fillStyle = isDark ? 'rgba(3, 6, 20, 0.90)' : 'rgba(255, 255, 255, 0.96)';
      ctx.fill();
      ctx.strokeStyle = isDark ? 'rgba(255, 255, 255, 0.16)' : 'rgba(99, 102, 241, 0.22)';
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.font = '600 11px "Plus Jakarta Sans", sans-serif';
      ctx.fillStyle = isDark ? '#ffffff' : '#090d20';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(n.label || '', textX, pillY + 3.5);

      if (n.sub) {
        ctx.font = '500 9.5px "Plus Jakarta Sans", sans-serif';
        ctx.fillStyle = isDark ? 'rgba(255, 255, 255, 0.68)' : '#64748b';
        ctx.fillText(n.sub, textX, pillY + 18);
      }
    });

    stepPhysics();
    graphAnimId = requestAnimationFrame(renderFrame);
  }

  if (graphAnimId) cancelAnimationFrame(graphAnimId);

  function findNodeAt(mx, my) {
    const list = App.nodes || [];
    for (let i = list.length - 1; i >= 0; i--) {
      const n = list[i];
      const dx = n.x - mx;
      const dy = n.y - my;
      const distSq = dx * dx + dy * dy;
      // Generous 26px extra hit target around node core
      const grabR = n.r + 26;
      if (distSq <= grabR * grabR) return n;
      // Also check the pill label region
      if (mx >= n.x - 70 && mx <= n.x + 70 && my >= n.y - n.r - 20 && my <= n.y + n.r + 55) {
        return n;
      }
    }
    return null;
  }

  function handleGraphResize() {
    if (!box || !canvas) return;
    const newW = box.clientWidth || 600;
    const newH = box.clientHeight || 410;
    if (newW !== width || newH !== height) {
      const prevW = width || newW;
      const prevH = height || newH;
      width = newW;
      height = newH;
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = width + 'px';
      canvas.style.height = height + 'px';
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      geom = getOrbitGeometry(width, height);
      (App.nodes || []).forEach(n => {
        if (n.userPinned) {
          n.homeX = Math.max(n.r + 15, Math.min(width - n.r - 15, (n.homeX / prevW) * width));
          n.homeY = Math.max(n.r + 15, Math.min(height - n.r - 25, (n.homeY / prevH) * height));
          n.x = n.homeX;
          n.y = n.homeY;
        } else {
          assignNodeHome(n, n.satIdx ?? -1, geom);
          n.x = n.homeX;
          n.y = n.homeY;
          n.vx = 0;
          n.vy = 0;
        }
      });
    }
  }

  function moveDraggedNode(clientX, clientY) {
    if (!App.draggedNode) return;
    const rect = canvas.getBoundingClientRect();
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    const w = canvas.clientWidth || 600;
    const h = canvas.clientHeight || 450;
    const nx = Math.max(App.draggedNode.r + 15, Math.min(w - App.draggedNode.r - 15, mx));
    const ny = Math.max(App.draggedNode.r + 15, Math.min(h - App.draggedNode.r - 25, my));
    App.draggedNode.x = nx;
    App.draggedNode.y = ny;
    App.draggedNode.homeX = nx;
    App.draggedNode.homeY = ny;
    App.draggedNode.userPinned = true;
    App.draggedNode.vx = 0;
    App.draggedNode.vy = 0;
  }

  function releaseDraggedNode() {
    if (!App.draggedNode) return;
    App.draggedNode.homeX = App.draggedNode.x;
    App.draggedNode.homeY = App.draggedNode.y;
    App.draggedNode.userPinned = true;
    App.draggedNode.vx = 0;
    App.draggedNode.vy = 0;
    App.draggedNode = null;
    canvas.style.cursor = 'grab';
    document.body.style.cursor = '';
  }

  if (activeGraphResizeHandler) {
    window.removeEventListener('resize', activeGraphResizeHandler);
  }
  activeGraphResizeHandler = handleGraphResize;
  window.addEventListener('resize', activeGraphResizeHandler, { passive: true });

  if (!graphListenersAttached) {
    graphListenersAttached = true;

    canvas.addEventListener('mousedown', (e) => {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const target = findNodeAt(mx, my);
      if (target) {
        App.draggedNode = target;
        target.vx = 0;
        target.vy = 0;
        canvas.style.cursor = 'grabbing';
        document.body.style.cursor = 'grabbing';
      }
    });

    window.addEventListener('mousemove', (e) => {
      moveDraggedNode(e.clientX, e.clientY);
    });

    canvas.addEventListener('mousemove', (e) => {
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const tooltip = document.getElementById('neuralNodeTooltip');

      if (App.draggedNode) {
        if (tooltip) tooltip.style.display = 'none';
        return;
      }

      const found = findNodeAt(mx, my);
      App.hoveredNode = found;

      if (found) {
        canvas.style.cursor = 'grab';
        if (tooltip) {
          tooltip.style.left = (mx + 16) + 'px';
          tooltip.style.top = (my + 10) + 'px';
          tooltip.innerHTML = `
            <div style="font-size: 12.5px; font-weight: 700; color: var(--text-main); margin-bottom: 2px;">${found.label}</div>
            <div style="font-size: 10px; text-transform: uppercase; color: ${found.color}; font-weight: 700;">${found.type}</div>
          `;
          tooltip.style.display = 'block';
        }
      } else {
        canvas.style.cursor = 'default';
        if (tooltip) tooltip.style.display = 'none';
      }
    });

    canvas.addEventListener('mouseleave', () => {
      if (!App.draggedNode) {
        App.hoveredNode = null;
        const tooltip = document.getElementById('neuralNodeTooltip');
        if (tooltip) tooltip.style.display = 'none';
        canvas.style.cursor = 'default';
      }
    });

    window.addEventListener('mouseup', () => {
      releaseDraggedNode();
    });

    canvas.addEventListener('touchstart', (e) => {
      if (e.touches.length > 0) {
        const t = e.touches[0];
        const rect = canvas.getBoundingClientRect();
        const mx = t.clientX - rect.left;
        const my = t.clientY - rect.top;
        const target = findNodeAt(mx, my);
        if (target) {
          App.draggedNode = target;
          target.vx = 0;
          target.vy = 0;
          e.preventDefault();
        }
      }
    }, { passive: false });

    window.addEventListener('touchmove', (e) => {
      if (App.draggedNode && e.touches.length > 0) {
        const t = e.touches[0];
        moveDraggedNode(t.clientX, t.clientY);
        e.preventDefault();
      }
    }, { passive: false });

    window.addEventListener('touchend', () => {
      releaseDraggedNode();
    });
  }

  renderFrame();
}

function toggleGraphPhysics() {
  App.physicsEnabled = !App.physicsEnabled;
  const icon = document.getElementById('physicsIcon');
  const text = document.getElementById('physicsBtnText');
  if (icon) icon.textContent = App.physicsEnabled ? '⏸' : '▶';
  if (text) text.textContent = App.physicsEnabled ? 'Pause Animation' : 'Resume Animation';
}

function recenterGraph() {
  initGraph();
}

function toggleFullScreenCanvas() {
  const box = document.getElementById('canvasBox');
  if (!document.fullscreenElement) {
    box.requestFullscreen().catch(() => {});
  } else {
    document.exitFullscreen().catch(() => {});
  }
}

// ------------------------------------------------------------------
// 6. INSTANTANEOUS, ULTRA-FAST TAB SWITCHING (0ms LAG)
// ------------------------------------------------------------------
function switchWorkspaceTab(tabId) {
  // 0ms Instantaneous synchronous state switch - ZERO DELAY
  const views = {
    qa: document.getElementById('viewQA'),
    summary: document.getElementById('viewSummary'),
    risk: document.getElementById('viewRisk')
  };

  for (const key in views) {
    if (views[key]) {
      views[key].style.display = (key === tabId) ? 'flex' : 'none';
    }
  }

  // Instant visual highlight sync
  const p1 = document.getElementById('actionPillBtn1');
  const p2 = document.getElementById('actionPillBtn2');
  const p3 = document.getElementById('actionPillBtn3');
  [p1, p2, p3].forEach((p, idx) => {
    if (!p) return;
    const isTarget = (idx === 0 && tabId === 'qa') || (idx === 1 && tabId === 'summary') || (idx === 2 && tabId === 'risk');
    p.classList.toggle('active-synced-pill', isTarget);
    p.classList.toggle('active-synced-row', isTarget);
  });
}

function replaceWithAnalysisPlaceholder(container, title, description) {
  if (!container) return;
  const card = document.createElement('div');
  card.className = 'plain-card analysis-placeholder';
  const heading = document.createElement('div');
  heading.className = 'analysis-result-heading';
  heading.textContent = title;
  const body = document.createElement('p');
  body.textContent = description;
  card.append(heading, body);
  container.replaceChildren(card);
}

function resetAnalysisPanels() {
  App.analysisAbortController?.abort();
  App.analysisRequestId += 1;
  App.analysisInFlight = false;
  for (const id of ['actionPillBtn2', 'actionPillBtn3']) {
    const button = document.getElementById(id);
    if (button) button.disabled = false;
  }
  replaceWithAnalysisPlaceholder(
    document.getElementById('summaryCardsGrid'),
    'No document summary generated yet',
    'Click Summarize Document to retrieve evidence and generate a cited summary.'
  );
  replaceWithAnalysisPlaceholder(
    document.getElementById('riskDossiersList'),
    'No risk analysis generated yet',
    'Click Analyze Risks to retrieve document evidence and generate a cited risk review.'
  );
  const summaryDetails = document.getElementById('atAGlanceDetails');
  if (summaryDetails) summaryDetails.textContent = 'Run a backend analysis to see document-grounded findings.';
  const summaryBadge = document.getElementById('atAGlanceBadge');
  if (summaryBadge) {
    summaryBadge.className = 'plain-badge-safe';
    summaryBadge.textContent = 'Not analyzed';
  }
  const summarySubtitle = document.getElementById('summaryDocSubtitle');
  if (summarySubtitle) summarySubtitle.textContent = 'Generate a source-grounded summary from fully ingested documents.';
  const timeline = document.getElementById('summaryTimelineText');
  if (timeline) timeline.textContent = 'Waiting for backend analysis';
  const validation = document.getElementById('summaryValidationBadge');
  if (validation) validation.textContent = '● NOT ANALYZED';
  const riskSubtitle = document.getElementById('riskDocSubtitle');
  if (riskSubtitle) riskSubtitle.textContent = 'Generate an evidence-grounded risk review with citations and recommended mitigations.';
  const riskBadges = document.getElementById('riskHeaderBadges');
  if (riskBadges) {
    const badge = document.createElement('span');
    badge.className = 'plain-badge-safe';
    badge.textContent = 'Not analyzed';
    riskBadges.replaceChildren(badge);
  }
}

function setAnalysisButtonsDisabled(disabled) {
  for (const id of ['actionPillBtn2', 'actionPillBtn3']) {
    const button = document.getElementById(id);
    if (button) button.disabled = disabled;
  }
}

function renderAnalysisProgress(skill, checkingCache = false) {
  const isSummary = skill === 'summarization';
  const statusBadge = document.getElementById(isSummary ? 'atAGlanceBadge' : 'riskHeaderBadges');
  if (statusBadge) statusBadge.textContent = 'Review in progress';
  const validation = document.getElementById('summaryValidationBadge');
  if (isSummary && validation) validation.textContent = '● REVIEW IN PROGRESS';
  const container = document.getElementById(isSummary ? 'summaryCardsGrid' : 'riskDossiersList');
  if (!container) return;
  const card = document.createElement('div');
  card.className = 'plain-card analysis-progress-card';
  card.setAttribute('role', 'status');
  card.setAttribute('aria-live', 'polite');
  const spinner = document.createElement('span');
  spinner.className = 'analysis-spinner';
  spinner.setAttribute('aria-hidden', 'true');
  const message = document.createElement('div');
  message.className = 'analysis-progress-message';
  message.textContent = checkingCache
    ? 'Checking the selected documents and current ingestion versions…'
    : isSummary
      ? 'Reviewing all admitted document content…'
      : 'Reviewing all admitted content for risks and controls…';
  const detail = document.createElement('p');
  detail.textContent = checkingCache
    ? 'This review is independent of the Q&A conversation.'
    : 'Large documents require multiple model calls. Keep this page open; coverage and synthesis progress will appear here.';
  const content = document.createElement('div');
  content.append(message, detail);
  card.append(spinner, content);
  const cancel = document.createElement('button');
  cancel.type = 'button';
  cancel.className = 'glass-pill-btn';
  cancel.textContent = 'Cancel review';
  cancel.onclick = () => App.analysisAbortController?.abort();
  card.append(cancel);
  container.replaceChildren(card);
}

function renderAnalysisError(skill, message) {
  const isSummary = skill === 'summarization';
  const statusBadge = document.getElementById(isSummary ? 'atAGlanceBadge' : 'riskHeaderBadges');
  if (statusBadge) statusBadge.textContent = 'Review incomplete';
  const validation = document.getElementById('summaryValidationBadge');
  if (isSummary && validation) validation.textContent = '● NOT COMPLETED';
  const container = document.getElementById(isSummary ? 'summaryCardsGrid' : 'riskDossiersList');
  if (!container) return;
  const card = document.createElement('div');
  card.className = 'plain-card analysis-error-card';
  const heading = document.createElement('div');
  heading.className = 'analysis-result-heading';
  heading.textContent = isSummary ? 'Summary could not be generated' : 'Risk analysis could not be completed';
  const body = document.createElement('p');
  body.textContent = message || 'The backend could not complete this analysis. Check API readiness and try again.';
  const retry = document.createElement('button');
  retry.type = 'button';
  retry.className = 'glass-pill-btn';
  retry.textContent = 'Try again';
  retry.addEventListener('click', () => startDocumentAnalysis(skill));
  card.append(heading, body, retry);
  container.replaceChildren(card);
}

function renderAnalysisResult(skill, answer, citations, docIds, cached = false, fullResult = null) {
  const isSummary = skill === 'summarization';
  const container = document.getElementById(isSummary ? 'summaryCardsGrid' : 'riskDossiersList');
  if (!container) return;
  const card = document.createElement('article');
  card.className = 'plain-card analysis-result-card';
  const heading = document.createElement('div');
  heading.className = 'analysis-result-heading';
  heading.textContent = isSummary ? 'Summary at a glance' : 'Risk review';
  const body = document.createElement('div');
  body.className = `analysis-answer analysis-markdown${isSummary ? '' : ' risk-markdown'}`;
  body.innerHTML = formatCleanRichHtml(answer || '', true);
  card.append(heading, body);
  if (fullResult?.cache) {
    const cache = fullResult.cache;
    makeEvidenceText(card, cache.hit
      ? `Saved analysis · ${cache.created_at ? new Date(cache.created_at).toLocaleString() : 'previously generated'} · no model calls this request`
      : `${fullResult.execution?.model_calls ?? 0} model calls · ${fullResult.execution?.reused_steps ?? 0} saved steps reused · ${cache.stored ? 'saved for reuse' : cache.reason === 'synthesis_incomplete' ? 'overview incomplete; retry can reuse saved reviews' : 'could not save to cache'}`,
    'retrieval-note');
    const refresh = document.createElement('button');
    refresh.type = 'button';
    refresh.className = 'glass-pill-btn';
    refresh.textContent = 'Regenerate analysis';
    refresh.title = 'Run a fresh review for these documents using model calls';
    refresh.addEventListener('click', () => startDocumentAnalysis(skill, true, docIds));
    card.append(refresh);
  }
  if (fullResult?.trace_id) makeEvidenceText(card, `Trace: ${fullResult.trace_id}`, 'retrieval-note');
  if (fullResult?.coverage) {
    const coverage = document.createElement('details');
    coverage.className = 'analysis-coverage';
    const label = document.createElement('summary');
    label.textContent = `Coverage: ${fullResult.coverage.segments_reviewed}/${fullResult.coverage.segments_total} admitted text segments reviewed`;
    coverage.append(label);
    for (const item of fullResult.coverage.documents) {
      makeEvidenceText(coverage,
        `Document ${shortHash(item.doc_id)}: ${item.admitted_chunks} admitted chunks; evidence on ${item.pages_with_admitted_evidence.length}/${item.total_pages} pages. ` +
        (item.pages_without_admitted_evidence.length ? `Pages without admitted evidence: ${item.pages_without_admitted_evidence.join(', ')}.` : 'All pages have some admitted evidence.'), 'retrieval-note');
      if (item.review_planning) {
        makeEvidenceText(coverage, item.review_planning.mode === 'source_backed_graph'
          ? `Graph-assisted review order: ${item.review_planning.chunk_connections} source-backed chunk connections.`
          : 'Document-order review: no usable graph connections were available.', 'retrieval-note');
      }
      if (item.synthesis?.mode === 'segment_reviews') {
        makeEvidenceText(coverage, 'Combined overview unavailable. All validated segment reviews are shown; findings have not been reconciled across the document.', 'retrieval-note');
      }
    }
    makeEvidenceText(coverage, fullResult.coverage.limitations, 'retrieval-note');
    card.insertBefore(coverage, body);
  }

  const citedIds = new Set((answer.match(/\[E\d+\]/g) || []).map((value) => value.slice(1, -1)));
  const citedEvidence = citations.filter((citation) => (
    fullResult || !citedIds.size || citedIds.has(citation.id)
  ));
  const relevantCitations = citedEvidence;
  const evidenceTargets = new Map();
  if (relevantCitations.length) {
    const evidenceGroup = document.createElement('details');
    evidenceGroup.className = 'analysis-evidence-group';
    const citationHeading = document.createElement('summary');
    citationHeading.className = 'analysis-citations-heading';
    citationHeading.textContent = `Supporting evidence (${relevantCitations.length})`;
    evidenceGroup.appendChild(citationHeading);
    card.appendChild(evidenceGroup);
    for (const citation of relevantCitations) {
      const evidence = document.createElement('article');
      evidence.className = 'retrieval-result-card';
      evidence.tabIndex = -1;
      evidenceTargets.set(citation.id, { evidence, evidenceGroup });
      const pages = Array.isArray(citation.page_numbers) ? citation.page_numbers.join(', ') : '';
      makeEvidenceText(
        evidence,
        `[${citation.id}] ${citation.document_name || shortHash(citation.doc_id)} · page${pages.includes(',') ? 's' : ''} ${pages || 'unknown'}`,
        'retrieval-meta'
      );
      if (citation.snippet) {
        makeEvidenceText(evidence, citation.snippet, 'retrieval-quote');
      }
      if (citation.unverified_visual_observation) {
        makeEvidenceText(evidence, 'Includes an unverified AI-generated visual observation.', 'retrieval-note');
      } else if (citation.verified_original_source === false) {
        makeEvidenceText(evidence, 'Original-source provenance is unverified.', 'retrieval-note');
      }
      if (citation.page_numbers?.length > 1) {
        makeEvidenceText(evidence, 'Evidence spans multiple pages; the exact quote location is not verified.', 'retrieval-note');
      }
      evidenceGroup.appendChild(evidence);
    }
  }
  if (fullResult?.sections?.length) {
    const reviews = document.createElement('details');
    reviews.className = 'analysis-evidence-group';
    const label = document.createElement('summary');
    label.textContent = `Detailed review of all ${fullResult.sections.length} segments`;
    reviews.append(label);
    for (const section of fullResult.sections) {
      const detail = document.createElement('details');
      detail.className = 'analysis-segment';
      const title = document.createElement('summary');
      title.textContent = `[${section.evidence_id}] Document ${shortHash(section.doc_id)} · pages ${section.page_numbers.join(', ')}`;
      detail.append(title);
      detail.addEventListener('toggle', () => {
        if (!detail.open || detail.dataset.rendered) return;
        detail.dataset.rendered = 'true';
        const text = document.createElement('div');
        text.className = 'analysis-answer analysis-markdown';
        text.textContent = section.markdown;
        detail.append(text);
        for (const quote of section.supporting_quotes || []) {
          makeEvidenceText(detail, quote, 'retrieval-quote');
        }
        renderAnalysisMarkdown(text, section.markdown, evidenceTargets);
      });
      reviews.append(detail);
    }
    card.append(reviews);
  }
  container.replaceChildren(card);
  renderAnalysisMarkdown(body, answer, evidenceTargets);

  const documentCount = Array.isArray(docIds) ? docIds.length : 0;
  const summaryDetails = document.getElementById('atAGlanceDetails');
  if (isSummary && summaryDetails) {
    summaryDetails.textContent = `Generated from ${documentCount} fully ingested document${documentCount === 1 ? '' : 's'} using retrieved evidence.`;
  }
  const summaryBadge = document.getElementById('atAGlanceBadge');
  if (isSummary && summaryBadge) {
    summaryBadge.className = 'plain-badge-safe';
    summaryBadge.textContent = cached ? 'Cached for these documents' : 'Backend analysis complete';
  }
  const summarySubtitle = document.getElementById('summaryDocSubtitle');
  if (isSummary && summarySubtitle) summarySubtitle.textContent = 'Evidence-grounded output from the document chat backend.';
  const timeline = document.getElementById('summaryTimelineText');
  if (isSummary && timeline) timeline.textContent = 'Document retrieval → evidence-grounded summary';
  const validation = document.getElementById('summaryValidationBadge');
  if (isSummary && validation) validation.textContent = '● BACKEND ANALYSIS COMPLETE';
  const riskSubtitle = document.getElementById('riskDocSubtitle');
  if (!isSummary && riskSubtitle) riskSubtitle.textContent = 'Evidence-grounded review from the document chat backend.';
  const riskBadges = document.getElementById('riskHeaderBadges');
  if (!isSummary && riskBadges) {
    const badge = document.createElement('span');
    badge.className = 'plain-badge-safe';
    badge.textContent = cached ? 'Cached for these documents' : citations.length ? 'Evidence retrieved' : 'No citations returned';
    riskBadges.replaceChildren(badge);
  }
  if (fullResult) {
    const overviewIncomplete = fullResult.coverage?.documents?.some(item => item.synthesis?.mode === 'segment_reviews');
    if (isSummary && summaryDetails) summaryDetails.textContent = `Reviewed all admitted text across ${documentCount} document${documentCount === 1 ? '' : 's'}. See coverage and detailed reviews below.`;
    if (isSummary && summaryBadge) summaryBadge.textContent = overviewIncomplete ? 'Review complete · overview unavailable' : cached ? 'Saved analysis · current version' : 'Admitted-content review complete';
    if (isSummary && timeline) timeline.textContent = 'Enumerate → review every segment → synthesize → verify current run';
    if (isSummary && validation) validation.textContent = '● COVERAGE RECORDED';
    if (!isSummary && riskBadges?.firstChild) riskBadges.firstChild.textContent = overviewIncomplete ? 'Review complete · overview unavailable' : cached ? 'Saved analysis · current version' : 'Admitted-content review complete';
  }
}

async function renderAnalysisMarkdown(body, answer, evidenceTargets) {
  try {
    const response = await fetch(demoUrl('/api/render-markdown'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: answer || '' }),
      signal: AbortSignal.timeout(10000),
    });
    if (!response.ok) throw new Error('Markdown renderer unavailable');
    const payload = await response.json();
    if (typeof payload.html !== 'string') throw new Error('Invalid Markdown response');
    if (!body.isConnected) return;
    // The local renderer disables raw HTML and images, and rejects unsafe link schemes.
    body.innerHTML = payload.html;
    for (const anchor of body.querySelectorAll('a')) {
      anchor.target = '_blank';
      anchor.rel = 'noopener noreferrer';
    }
    // Markdown headings define visual cards; the model never supplies component code.
    const nodes = [...body.childNodes];
    let section = null;
    for (const node of nodes) {
      if (node.nodeType === Node.ELEMENT_NODE && /^H[12]$/.test(node.tagName)) {
        section = document.createElement('section');
        section.className = 'analysis-section';
        if (body.classList.contains('risk-markdown') && /^Risk\s*:/i.test(node.textContent.trim())) {
          section.classList.add('analysis-risk-section');
        }
        body.insertBefore(section, node);
      }
      if (section) section.appendChild(node);
    }
  } catch (error) {
    // Keep the safely escaped basic rendering if the local host cannot format it.
    console.info('Using basic analysis formatting:', error.message);
  }
  if (!body.isConnected) return;
  const walker = document.createTreeWalker(body, NodeFilter.SHOW_TEXT);
  const texts = [];
  while (walker.nextNode()) {
    if (!walker.currentNode.parentElement.closest('a, button, pre, code')) texts.push(walker.currentNode);
  }
  for (const text of texts) {
    const pattern = /\[(E\d+)\]/g;
    const fragment = document.createDocumentFragment();
    let offset = 0;
    for (const match of text.textContent.matchAll(pattern)) {
      fragment.append(document.createTextNode(text.textContent.slice(offset, match.index)));
      const target = evidenceTargets.get(match[1]);
      if (target) {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'analysis-citation-link';
        button.textContent = match[1];
        button.setAttribute('aria-label', `Show supporting evidence ${match[1]}`);
        button.addEventListener('click', () => {
          target.evidenceGroup.open = true;
          target.evidence.scrollIntoView({ block: 'nearest' });
          target.evidence.focus({ preventScroll: true });
        });
        fragment.append(button);
      } else {
        fragment.append(document.createTextNode(match[0]));
      }
      offset = match.index + match[0].length;
    }
    if (offset) {
      fragment.append(document.createTextNode(text.textContent.slice(offset)));
      text.replaceWith(fragment);
    }
  }
  renderAnalysisDiagrams(body);
}

let analysisDiagramLibrary;
let analysisDiagramQueue = Promise.resolve();
let analysisDiagramId = 0;

function renderAnalysisDiagrams(body) {
  const blocks = [...body.querySelectorAll('pre > code.language-mermaid')];
  if (!blocks.length) return;
  analysisDiagramQueue = analysisDiagramQueue.then(async () => {
    for (const code of blocks) {
      if (!code.isConnected) continue;
      const pre = code.parentElement;
      let diagram = pre.nextElementSibling;
      if (!diagram?.classList.contains('analysis-diagram')) {
        diagram = document.createElement('figure');
        diagram.className = 'analysis-diagram';
        pre.after(diagram);
      }
      try {
        // Restrict model diagrams to plain flowcharts without embedded configuration/actions.
        const source = code.textContent.trim();
        if (source.length > 12000 || !/^(?:flowchart|graph)\s+(?:TD|TB|BT|LR|RL)\b/.test(source)
            || /%%\s*\{|\bclick\s|<[^>]*>|https?:\/\//i.test(source)) {
          throw new Error('Unsupported diagram syntax');
        }
        analysisDiagramLibrary ||= import('https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs');
        const { default: mermaid } = await analysisDiagramLibrary;
        await document.fonts.ready;
        if (!code.isConnected) continue;
        mermaid.initialize({
          startOnLoad: false,
          securityLevel: 'strict',
          suppressErrorRendering: true,
          theme: document.documentElement.classList.contains('light') ? 'default' : 'dark',
          fontFamily: 'Plus Jakarta Sans, system-ui, sans-serif',
          flowchart: { htmlLabels: false, useMaxWidth: false },
        });
        const { svg } = await mermaid.render(`analysis-diagram-${++analysisDiagramId}`, source);
        if (!code.isConnected) continue;
        diagram.innerHTML = svg;
        diagram.setAttribute('role', 'img');
        diagram.setAttribute('aria-label', 'Analysis relationship diagram; see the accompanying explanation and sources.');
        pre.hidden = true;
      } catch {
        if (!code.isConnected) continue;
        pre.hidden = false;
        diagram.removeAttribute('role');
        diagram.textContent = 'Diagram unavailable. The original diagram description is shown above.';
      }
    }
  }).catch(() => { analysisDiagramLibrary = undefined; });
}

async function startDocumentAnalysis(skill, forceRefresh = false, explicitDocIds = null) {
  if (App.analysisInFlight) return;
  const isSummary = skill === 'summarization';
  if (!isSummary && skill !== 'risk_analysis') return;
  switchWorkspaceTab(isSummary ? 'summary' : 'risk');
  const requestId = ++App.analysisRequestId;
  const controller = new AbortController();
  App.analysisAbortController = controller;
  App.analysisInFlight = true;
  setAnalysisButtonsDisabled(true);
  renderAnalysisProgress(skill, true);
  try {
    if (App.apiMode === 'standalone') throw new Error('Full-document analysis requires the live backend. Select Live API (required) in Settings.');
    const documentsResponse = await fetch(apiUrl('/chat/documents'), { headers: apiHeaders(), signal: controller.signal });
    const documentsPayload = await documentsResponse.json().catch(() => ({}));
    if (!documentsResponse.ok) throw new Error(apiErrorMessage(documentsPayload, documentsResponse.status));
    const readyDocuments = Array.isArray(documentsPayload.documents) ? documentsPayload.documents : [];
    App.chatDocuments = readyDocuments;
    const selectedScope = [...(document.getElementById('chatDocumentScope')?.selectedOptions || [])]
      .map(option => option.value).filter(Boolean);
    const docIds = [...new Set(explicitDocIds || (selectedScope.length ? selectedScope : readyDocuments.map(item => item.doc_id)))].sort();
    if (!docIds.length) throw new Error('There are no fully ingested documents available to analyze.');
    if (requestId !== App.analysisRequestId) return;
    renderAnalysisProgress(skill);
    const response = await fetch(apiUrl('/analysis'), {
      method: 'POST', headers: { ...apiHeaders(), 'Content-Type': 'application/json' },
      body: JSON.stringify({ kind: skill, doc_ids: docIds, force_refresh: forceRefresh }), signal: controller.signal,
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(apiErrorMessage(error, response.status));
    }
    if (!response.body) throw new Error('This browser did not provide the analysis stream.');
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let result = null;
    const consume = line => {
      if (!line.trim()) return;
      const event = JSON.parse(line);
      if (event.type === 'error') throw new Error(event.message + (event.trace_id ? ` Trace: ${event.trace_id}` : ''));
      if (event.type === 'result') result = event;
      if (event.type === 'progress' && requestId === App.analysisRequestId) {
        const panel = document.getElementById(isSummary ? 'summaryCardsGrid' : 'riskDossiersList');
        const message = panel?.querySelector('.analysis-progress-message');
        if (message) message.textContent = event.stage === 'checking_cache'
          ? 'Checking graph relationships and saved analysis for the current document versions…'
          : event.stage === 'synthesizing'
          ? `Synthesizing document findings · ${event.reviewed}/${event.total} segments reviewed`
          : `Reviewing document content · ${event.reviewed}/${event.total} segments reviewed`;
      }
    };
    try {
      while (true) {
        const { value, done } = await reader.read();
        buffer += done ? decoder.decode() : decoder.decode(value, { stream: true });
        let newline;
        while ((newline = buffer.indexOf('\n')) !== -1) {
          consume(buffer.slice(0, newline));
          buffer = buffer.slice(newline + 1);
        }
        if (done) break;
      }
      if (buffer.trim()) consume(buffer);
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
    if (requestId !== App.analysisRequestId) return;
    if (!result?.answer || !result.coverage || result.coverage.segments_reviewed !== result.coverage.segments_total) {
      throw new Error('The review ended without a complete, validated coverage result. Retry to reuse saved review steps.');
    }
    renderAnalysisResult(skill, result.answer, result.citations || [], result.doc_ids, Boolean(result.cache?.hit), result);
  } catch (error) {
    if (requestId !== App.analysisRequestId) return;
    renderAnalysisError(skill, error.name === 'AbortError'
      ? 'Review cancelled. No complete result was published. Retry can reuse saved validated review steps.' : error.message);
  } finally {
    if (requestId === App.analysisRequestId) {
      App.analysisInFlight = false;
      App.analysisAbortController = null;
      setAnalysisButtonsDisabled(false);
    }
  }
}
function toggleFullScreenWorkspace() {
  const panel = document.getElementById('bottomWorkspacePanel');
  if (!document.fullscreenElement) {
    panel.requestFullscreen().catch(() => {});
  } else {
    document.exitFullscreen().catch(() => {});
  }
}

function setQuestionText(query) {
  const input = document.getElementById('userQuestionInput');
  input.value = query;
  input.focus();
  // Immediate auto-answer for snappy UX
  submitCurrentQuestion();
}

function handleFormSubmit(e) {
  e.preventDefault();
  submitCurrentQuestion();
}

function escapeHtml(str) {
  if (!str) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function formatCleanRichHtml(rawText, escapeFirst = false) {
  if (!rawText) return '';
  let text = String(rawText).replace(/\r\n/g, '\n');
  if (escapeFirst) {
    text = escapeHtml(text);
  }
  const hasHtmlBlocks = /<(div|ul|ol|p|br|table|blockquote)\b/i.test(text);
  // Remove horizontal rule dividers and repeated underscores/dashes/stars
  text = text
    .replace(/^\s*[-*_]{3,}\s*$/gm, '')
    .replace(/[_\-*]{3,}/g, ' ')
    .replace(/\*\*([^*<\n]+)\*\*/g, '<strong>$1</strong>')
    .replace(/__([^_<\n]+)__/g, '<strong>$1</strong>')
    .replace(/(^|[\s(])\*([^*\s<][^*<\n]*?)\*(?=[\s.,;:)!?]|$)/g, '$1<em>$2</em>')
    .replace(/\*/g, '');

  if (hasHtmlBlocks) {
    return text.replace(/^\s*[-]\s+/gm, '• ').trim();
  }

  const lines = text.split('\n');
  const out = [];
  let inList = false;
  const closeList = () => {
    if (inList) {
      out.push('</ul>');
      inList = false;
    }
  };

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      closeList();
      continue;
    }
    const headingMatch = line.match(/^#{1,4}\s+(.+)$/);
    if (headingMatch) {
      closeList();
      out.push(`<div class="rich-heading">${headingMatch[1]}</div>`);
      continue;
    }
    const bulletMatch = line.match(/^(?:[-•]|&bull;)\s+(.+)$/);
    if (bulletMatch) {
      if (!inList) {
        out.push('<ul class="rich-list">');
        inList = true;
      }
      out.push(`<li>${bulletMatch[1]}</li>`);
      continue;
    }
    closeList();
    out.push(`<div>${line}</div>`);
  }
  closeList();
  return out.join('');
}

function resetChatThreadForDocument(docName, pageCount) {
  App.chatHistory = [];
  App.chatConversationId = null;
  localStorage.removeItem('legal_chat_conversation_id');
  App.pendingSkillHint = null;
  const feed = document.getElementById('aiMessageFeed');
  if (!feed) return;
  feed.replaceChildren();
  const row = document.createElement('div');
  row.className = 'chat-msg-row ai-msg-row';
  const avatar = document.createElement('div');
  avatar.className = 'ai-avatar-square-sm';
  avatar.textContent = 'AI';
  const bubble = document.createElement('div');
  bubble.className = 'chat-ai-bubble';
  const body = document.createElement('div');
  body.className = 'chat-ai-body';
  const pageNote = pageCount ? ` (${pageCount} pages indexed)` : '';
  body.textContent = `Indexed ${docName || 'document'}${pageNote}. Ask grounded questions below, or use the summary and risk tabs above to generate cited backend analyses.`;
  bubble.appendChild(body);
  row.append(avatar, bubble);
  feed.appendChild(row);
  feed.scrollTop = 0;
}

function scrollChatReplyIntoView(replyRow) {
  const feed = document.getElementById('aiMessageFeed');
  if (!feed || !replyRow) return;
  requestAnimationFrame(() => {
    const prev = replyRow.previousElementSibling;
    const anchor = (prev && prev.classList.contains('user-msg-row')) ? prev : replyRow;
    feed.scrollTop = Math.max(0, anchor.offsetTop - 8);
  });
}

function appendUserMessage(text) {
  const feed = document.getElementById('aiMessageFeed');
  if (!feed) return;
  const msgDiv = document.createElement('div');
  msgDiv.className = 'chat-msg-row user-msg-row';
  msgDiv.innerHTML = `
    <div class="chat-user-bubble">
      <span class="chat-sender-label">You</span>
      <div class="chat-msg-body">${escapeHtml(text)}</div>
    </div>
  `;
  feed.appendChild(msgDiv);
  feed.scrollTop = Math.max(0, msgDiv.offsetTop - 8);
}

function appendAiThinking() {
  const feed = document.getElementById('aiMessageFeed');
  if (!feed) return null;
  const thinkDiv = document.createElement('div');
  thinkDiv.id = 'aiThinkingBubble';
  thinkDiv.className = 'chat-msg-row ai-msg-row';
  thinkDiv.innerHTML = `
    <div class="ai-avatar-square-sm">AI</div>
    <div class="chat-ai-bubble" style="opacity: 0.85; font-style: italic; display: flex; align-items: center; gap: 8px;">
      <span style="display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #c084fc; box-shadow: 0 0 8px #c084fc;"></span>
      <span>Interrogating document graph &amp; clauses...</span>
    </div>
  `;
  feed.appendChild(thinkDiv);
  scrollChatReplyIntoView(thinkDiv);
  return thinkDiv;
}

async function submitCurrentQuestion() {
  const input = document.getElementById('userQuestionInput');
  const query = input.value.trim();
  if (!query) return;
  if (App.apiMode === 'standalone') {
    appendRetrievalError('Live graph search is disabled in offline demo mode. Select Live API in Settings.');
    return;
  }
  switchWorkspaceTab('qa');
  input.value = '';
  appendUserMessage(query);
  App.chatHistory.push({ role: 'user', content: query, timestamp: new Date().toISOString() });
  appendAiThinking();

  try {
    const scope = [...(document.getElementById('chatDocumentScope')?.selectedOptions || [])]
      .map(option => option.value).filter(Boolean);
    let response;
    let usedDemo = false;
    try {
      response = await fetch(apiUrl('/chat'), {
        method: 'POST',
        headers: { ...apiHeaders(), 'Content-Type': 'application/json' },
        body: JSON.stringify({
          conversation_id: App.chatConversationId,
          message: query,
          doc_ids: scope,
          skill_hint: App.pendingSkillHint
        })
      });
    } catch (liveErr) {
      if (App.apiMode === 'live') throw liveErr;
      usedDemo = true;
      response = await fetch(demoUrl('/api/query'), {
        method: 'POST',
        headers: { ...demoHeaders(), 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: query })
      });
    }
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(apiErrorMessage(payload, response.status));
    App.pendingSkillHint = null;
    if (usedDemo) {
      App.chatHistory.push({ role: 'assistant', content: payload.answer, citations: payload.citations || [], confidence: payload.confidence, timestamp: new Date().toISOString() });
      appendDemoChatAnswer(payload);
    } else {
      App.chatConversationId = payload.conversation_id;
      localStorage.setItem('legal_chat_conversation_id', App.chatConversationId);
      App.chatHistory.push({ role: 'assistant', content: payload.answer, citations: payload.citations || [], timestamp: new Date().toISOString() });
      appendChatAnswer(payload.answer, payload.citations || []);
      await loadConversationList();
    }
  } catch (error) {
    App.pendingSkillHint = null;
    removeThinkingBubble();
    appendRetrievalError(error.message || 'Document chat is unavailable.');
  }
}

function appendDemoChatAnswer(data) {
  removeThinkingBubble();
  const feed = document.getElementById('aiMessageFeed');
  if (!feed) return;
  const row = document.createElement('div');
  row.className = 'chat-msg-row ai-msg-row';
  const citations = Array.isArray(data.citations) ? data.citations : [];
  const pills = citations.map(c => `<span class="chat-citation-pill">📌 ${escapeHtml(c)}</span>`).join(' ');
  const confPct = Math.round((data.confidence !== undefined ? data.confidence : 0.96) * 100);
  const modelTag = data.model_used ? `<span class="chat-conf-badge" style="margin-right:6px;">⚡ OpenAI ${escapeHtml(data.model_used)}</span>` : '';
  row.innerHTML = `
    <div class="ai-avatar-square-sm">AI</div>
    <div class="chat-ai-bubble retrieval-response">
      <div class="chat-ai-body">${formatCleanRichHtml(data.answer || '', false)}</div>
      ${pills ? `<div class="chat-citations-wrap">${pills}</div>` : ''}
      <div class="chat-meta-bar">
        <span>Grounded in <strong>${escapeHtml(data.document || App.stagedDocName)}</strong></span>
        <span>${modelTag}<span class="chat-conf-badge">✓ ${confPct}% Match</span></span>
      </div>
    </div>
  `;
  feed.appendChild(row);
  scrollChatReplyIntoView(row);
}

function startChatSkill(skill) {
  App.pendingSkillHint = skill;
  const input = document.getElementById('userQuestionInput');
  if (input) input.value = skill === 'summarization'
    ? 'Summarize the selected documents and cite the key pages.'
    : 'What are the risks, compliance gaps, obligations, and controls in the selected documents? Cite the evidence.';
  submitCurrentQuestion();
}

function startNewConversation() {
  App.chatConversationId = null;
  App.pendingSkillHint = null;
  localStorage.removeItem('legal_chat_conversation_id');
  App.chatHistory = [];
  const selector = document.getElementById('chatConversationList');
  if (selector) selector.value = '';
  const feed = document.getElementById('aiMessageFeed');
  if (feed) {
    feed.replaceChildren();
    const row = document.createElement('div');
    row.className = 'chat-msg-row ai-msg-row';
    const bubble = document.createElement('div');
    bubble.className = 'chat-ai-bubble';
    bubble.textContent = 'New conversation. Choose fully ingested documents and ask a question.';
    row.appendChild(bubble);
    feed.appendChild(row);
  }
}

async function loadChatWorkspace() {
  if (App.apiMode === 'standalone') return;
  try {
    const response = await fetch(apiUrl('/chat/documents'), { headers: apiHeaders() });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(apiErrorMessage(payload, response.status));
    App.chatDocuments = payload.documents || [];
    const scope = document.getElementById('chatDocumentScope');
    if (scope) {
      scope.replaceChildren();
      for (const item of App.chatDocuments) {
        const option = document.createElement('option');
        option.value = item.doc_id;
        option.textContent = `${item.document_name} · ${item.source_page_count} pages`;
        option.selected = true;
        scope.appendChild(option);
      }
    }
    await loadConversationList();
    if (App.chatConversationId) await openConversation(App.chatConversationId);
  } catch (error) {
    console.info('Document chat controls are unavailable:', error.message);
  }
}

async function loadConversationList() {
  const response = await fetch(apiUrl('/chat/conversations'), { headers: apiHeaders() });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(apiErrorMessage(payload, response.status));
  const selector = document.getElementById('chatConversationList');
  if (!selector) return;
  selector.replaceChildren(new Option('New conversation', ''));
  for (const item of payload.conversations || []) {
    selector.add(new Option(item.title, item.conversation_id));
  }
  selector.value = App.chatConversationId || '';
}

async function openSelectedConversation() {
  const selector = document.getElementById('chatConversationList');
  if (!selector?.value) return startNewConversation();
  await openConversation(selector.value);
}

async function openConversation(conversationId) {
  const response = await fetch(apiUrl(`/chat/conversations/${encodeURIComponent(conversationId)}`), { headers: apiHeaders() });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(apiErrorMessage(payload, response.status));
  App.chatConversationId = payload.conversation_id;
  localStorage.setItem('legal_chat_conversation_id', payload.conversation_id);
  const scope = document.getElementById('chatDocumentScope');
  const selected = new Set(payload.doc_ids || []);
  if (scope) [...scope.options].forEach(option => { option.selected = selected.has(option.value); });
  App.chatHistory = payload.messages || [];
  const feed = document.getElementById('aiMessageFeed');
  if (feed) feed.replaceChildren();
  for (const message of App.chatHistory) {
    if (message.role === 'user') appendUserMessage(message.content);
    else appendChatAnswer(message.content, message.citations || []);
  }
}

function appendChatAnswer(answer, citations) {
  removeThinkingBubble();
  const feed = document.getElementById('aiMessageFeed');
  if (!feed) return;
  const row = document.createElement('div');
  row.className = 'chat-msg-row ai-msg-row';
  const avatar = document.createElement('div');
  avatar.className = 'ai-avatar-square-sm';
  avatar.textContent = 'RG';
  const bubble = document.createElement('div');
  bubble.className = 'chat-ai-bubble retrieval-response';
  const response = document.createElement('div');
  response.className = 'chat-msg-body';
  response.innerHTML = formatCleanRichHtml(answer || '', true);
  bubble.appendChild(response);
  for (const citation of citations) {
    const item = document.createElement('article');
    item.className = 'retrieval-result-card';
    const pages = Array.isArray(citation.page_numbers) ? citation.page_numbers.join(', ') : '';
    makeEvidenceText(item, `[${citation.id}] ${citation.document_name || shortHash(citation.doc_id)} · page${pages.includes(',') ? 's' : ''} ${pages || 'unknown'}`, 'retrieval-meta');
    if (citation.source_reference?.location === 'multi_page_chunk' ||
        (citation.source_reference?.kind === 'semantic_chunk_span' && citation.page_numbers?.length > 1)) {
      makeEvidenceText(item, 'This citation covers a multi-page chunk; the exact page for this quote is not verified.', 'retrieval-description');
    }
    if (citation.unverified_visual_observation) {
      makeEvidenceText(item, 'Contains an unverified AI-generated visual observation.', 'retrieval-description');
    } else if (citation.verified_original_source === false) {
      makeEvidenceText(item, 'Original-source provenance could not be verified.', 'retrieval-description');
    }
    const assets = citation.source_reference?.visual_assets ||
      (citation.source_reference?.asset ? [citation.source_reference.asset] : []);
    for (const asset of assets) {
      if (asset?.ingestion_run_id && asset?.source_block_id && asset?.image_sha256) {
        const image = document.createElement('img');
        image.className = 'retrieval-image';
        image.loading = 'lazy';
        image.referrerPolicy = 'no-referrer';
        image.alt = `Source image page ${asset.page_number}`;
        image.src = apiUrl(`/visual-assets/${encodeURIComponent(asset.ingestion_run_id)}/${asset.page_number}/${encodeURIComponent(asset.source_block_id)}?image_sha256=${encodeURIComponent(asset.image_sha256)}`);
        item.appendChild(image);
      }
    }
    if (citation.snippet) makeEvidenceText(item, citation.snippet, 'retrieval-quote');
    bubble.appendChild(item);
  }
  row.append(avatar, bubble);
  feed.appendChild(row);
  scrollChatReplyIntoView(row);
}

function removeThinkingBubble() {
  const thinking = document.getElementById('aiThinkingBubble');
  if (thinking) thinking.remove();
}

function makeEvidenceText(parent, text, className = '') {
  const element = document.createElement('div');
  if (className) element.className = className;
  element.textContent = text || '';
  parent.appendChild(element);
  return element;
}

function appendRetrievalResults(results) {
  removeThinkingBubble();
  const feed = document.getElementById('aiMessageFeed');
  if (!feed) return;
  const row = document.createElement('div');
  row.className = 'chat-msg-row ai-msg-row';
  const avatar = document.createElement('div');
  avatar.className = 'ai-avatar-square-sm';
  avatar.textContent = 'RG';
  const bubble = document.createElement('div');
  bubble.className = 'chat-ai-bubble retrieval-response';
  makeEvidenceText(bubble, 'Retrieved source evidence', 'retrieval-heading');
  makeEvidenceText(bubble, 'Search results only; no answer was generated.', 'retrieval-note');

  if (!results.length) {
    makeEvidenceText(bubble, 'No matching evidence was found.', 'retrieval-empty');
  }
  results.forEach((result) => {
    const card = document.createElement('article');
    card.className = 'retrieval-result-card';
    const channels = Array.isArray(result.channels) ? result.channels.join(' · ') : '';
    const score = Number.isFinite(result.score) ? result.score.toFixed(4) : 'unavailable';
    makeEvidenceText(card, `${result.result_type === 'image' ? 'Image evidence' : 'Text evidence'} · score ${score}`, 'retrieval-result-title');
    makeEvidenceText(card, `Matched by ${channels || 'retrieval'}`, 'retrieval-meta');

    if (result.result_type === 'image' && result.image_evidence) {
      const evidence = result.image_evidence;
      const image = document.createElement('img');
      image.className = 'retrieval-image';
      image.src = apiUrl(evidence.image_url);
      image.alt = `Source image crop from page ${evidence.page_number}`;
      image.loading = 'lazy';
      image.referrerPolicy = 'no-referrer';
      image.addEventListener('error', () => {
        image.replaceWith(makeEvidenceText(card, 'The private source image could not be loaded.', 'retrieval-image-error'));
      }, { once: true });
      card.appendChild(image);
      makeEvidenceText(card, `Page ${evidence.page_number} · document ${shortHash(evidence.document_sha256)} · run ${evidence.ingestion_run_id}`, 'retrieval-meta');
      makeEvidenceText(card, `AI-generated visual description (unverified): ${evidence.supporting_description}`, 'retrieval-description');
      makeEvidenceText(card, `Visual model: ${evidence.visual_model_provider}/${evidence.visual_model} · prompt ${evidence.visual_prompt_version}`, 'retrieval-meta');
      if (Array.isArray(evidence.candidate_entities) && evidence.candidate_entities.length) {
        makeEvidenceText(card, `Detected visual entities: ${evidence.candidate_entities.map(item => item.name || item.label || 'entity').join(', ')}`, 'retrieval-meta');
      }
      if (Array.isArray(evidence.visual_relationships) && evidence.visual_relationships.length) {
        makeEvidenceText(card, `Observed visual relationships: ${evidence.visual_relationships.map(item => item.description || item.predicate || item.type || 'relationship').join('; ')}`, 'retrieval-meta');
      }
    } else if (result.text_evidence) {
      const evidence = result.text_evidence;
      const quote = document.createElement('blockquote');
      quote.className = 'retrieval-quote';
      quote.textContent = evidence.raw_text;
      card.appendChild(quote);
      const pages = [...new Set((evidence.sources || []).map(source => source.page_number).filter(Number.isInteger))];
      const methods = [...new Set((evidence.sources || []).map(source => source.extraction_method).filter(Boolean))];
      makeEvidenceText(card, `Page${pages.length === 1 ? '' : 's'} ${pages.join(', ') || 'unknown'} · ${methods.join(', ') || 'source text'}`, 'retrieval-meta');
      makeEvidenceText(card, `Document ${shortHash(evidence.document_sha256)} · chunk ${evidence.chunk_id}`, 'retrieval-meta');
      makeEvidenceText(card, `Run ${evidence.ingestion_run_id}`, 'retrieval-meta');
      const nativeScores = [];
      if (Number.isFinite(evidence.fulltext_score)) nativeScores.push(`full-text ${evidence.fulltext_score.toFixed(4)}`);
      if (Number.isFinite(evidence.vector_score)) nativeScores.push(`vector ${evidence.vector_score.toFixed(4)}`);
      if (Number.isFinite(evidence.rrf_score)) nativeScores.push(`RRF ${evidence.rrf_score.toFixed(6)}`);
      if (nativeScores.length) makeEvidenceText(card, nativeScores.join(' · '), 'retrieval-meta');
    }
    bubble.appendChild(card);
  });
  row.append(avatar, bubble);
  feed.appendChild(row);
  scrollChatReplyIntoView(row);
}

function appendRetrievalError(message) {
  const feed = document.getElementById('aiMessageFeed');
  if (!feed) return;
  const row = document.createElement('div');
  row.className = 'chat-msg-row ai-msg-row';
  const bubble = document.createElement('div');
  bubble.className = 'chat-ai-bubble retrieval-error';
  bubble.textContent = `Retrieval failed: ${message}`;
  row.appendChild(bubble);
  feed.appendChild(row);
  scrollChatReplyIntoView(row);
}

function renderSummaryAndRisksFromPayload(data) {
  if (!data) return;
  const docName = data.document?.name || data.document || App.stagedDocName || 'Active PDF';
  const summaryCards = Array.isArray(data.summary) ? data.summary : (Array.isArray(data.cards) ? data.cards : []);
  const riskDossiers = Array.isArray(data.risks) ? data.risks : [];
  const profile = data.profile || {};
  const pageCount = data.document?.page_count || data.page_count || '';
  const rulesCount = data.document?.rules_count || data.rules_count || '';

  const subEl = document.getElementById('summaryDocSubtitle');
  if (subEl) {
    subEl.textContent = `Summary generated from ${docName}${pageCount ? ` (${pageCount} pages)` : ''}.`;
  }
  const statusBadge = document.getElementById('docStatusBadge');
  if (statusBadge) {
    statusBadge.innerHTML = '<span>✓</span> Synthesized';
  }

  const glanceDetails = document.getElementById('atAGlanceDetails');
  if (glanceDetails) {
    const p1 = escapeHtml(profile.party1_name || docName);
    const p2 = escapeHtml(profile.party2_name || 'Regulated Scope');
    const gov = escapeHtml(profile.gov_state || 'Applicable Law');
    const cap = escapeHtml(profile.liab_cap_str || 'Policy Ceiling');
    glanceDetails.innerHTML = `
      <span><strong>Scope:</strong> ${p1} &amp; ${p2}</span>
      <span style="color: var(--text-muted);">&bull;</span>
      <span><strong>Framework:</strong> ${gov}</span>
      <span style="color: var(--text-muted);">&bull;</span>
      <span><strong>Exposure Cap:</strong> ${cap}</span>
    `;
  }

  const critCount = data.counts?.critical ?? riskDossiers.filter(r => r.severity_class === 'crit').length;
  const modCount = data.counts?.moderate ?? riskDossiers.filter(r => r.severity_class === 'mod').length;
  const advCount = data.counts?.advisory ?? riskDossiers.filter(r => r.severity_class === 'adv').length;

  const glanceBadge = document.getElementById('atAGlanceBadge');
  if (glanceBadge) {
    if (critCount > 0) {
      glanceBadge.className = 'plain-badge-crit';
      glanceBadge.textContent = `⚠️ ${critCount} Critical Risk${critCount > 1 ? 's' : ''} Flagged`;
    } else if (modCount > 0) {
      glanceBadge.className = 'plain-badge-warn';
      glanceBadge.textContent = `⚠️ ${modCount} Moderate Exposure${modCount > 1 ? 's' : ''}`;
    } else {
      glanceBadge.className = 'plain-badge-safe';
      glanceBadge.textContent = '✓ Policy Review Ready';
    }
  }

  const grid = document.getElementById('summaryCardsGrid');
  if (grid && summaryCards.length) {
    grid.replaceChildren();
    for (const card of summaryCards) {
      const div = document.createElement('div');
      div.className = 'plain-card';
      if (card.badge_class === 'plain-badge-crit') {
        div.style.borderColor = 'rgba(239, 68, 68, 0.35)';
      }
      const badgeClass = ['plain-badge-safe', 'plain-badge-warn', 'plain-badge-crit'].includes(card.badge_class)
        ? card.badge_class : 'plain-badge-safe';
      div.innerHTML = `
        <div style="display: flex; align-items: center; justify-content: space-between; gap: 8px;">
          <div style="font-size: 14px; font-weight: 700; color: var(--text-main);">${escapeHtml(card.title || 'Summary Clause')}</div>
          <span class="${badgeClass}">${escapeHtml(card.badge || '✓ Reviewed')}</span>
        </div>
        <div style="font-size: 12.5px; line-height: 1.6; color: var(--text-secondary); margin-top: 6px;">${formatCleanRichHtml(card.summary || '', false)}</div>
        <div style="font-size: 11px; color: var(--text-muted); font-family: var(--font-mono); margin-top: 8px;">Referenced: ${escapeHtml(card.reference || docName)}</div>
      `;
      grid.appendChild(div);
    }
  }

  const timelineEl = document.getElementById('summaryTimelineText');
  if (timelineEl) {
    timelineEl.textContent = data.timeline || `Upload Indexed (${docName}) → Graph Entities Extracted → Clauses & Obligations Mapped`;
  }
  const valBadge = document.getElementById('summaryValidationBadge');
  if (valBadge) {
    valBadge.textContent = rulesCount
      ? `● ${rulesCount} CHECKS EXTRACTED FROM PDF`
      : `● GRAPH SYNTHESIS ACTIVE`;
  }

  const riskSub = document.getElementById('riskDocSubtitle');
  if (riskSub) {
    riskSub.textContent = `Risk exposure points and remediation guidance extracted from ${docName}.`;
  }

  const badgesEl = document.getElementById('riskHeaderBadges');
  if (badgesEl) {
    badgesEl.innerHTML = `
      <span class="plain-badge-crit">${critCount} Critical</span>
      <span class="plain-badge-warn">${modCount} Moderate</span>
      <span class="plain-badge-safe">${advCount} Advisory</span>
    `;
  }

  const riskList = document.getElementById('riskDossiersList');
  if (riskList && riskDossiers.length) {
    riskList.replaceChildren();
    App.activeRedlines = {};
    riskDossiers.forEach((risk, idx) => {
      const id = risk.id ?? (idx + 1);
      const sevClass = ['crit', 'mod', 'adv'].includes(risk.severity_class) ? risk.severity_class : 'mod';
      const pillClass = sevClass === 'crit' ? 'plain-badge-crit' : (sevClass === 'mod' ? 'plain-badge-warn' : 'plain-badge-safe');
      const explainerClass = sevClass === 'crit' ? 'risk-explainer-box' : `risk-explainer-box ${sevClass}`;
      App.activeRedlines[id] = risk.redline || '';

      const card = document.createElement('div');
      card.className = `risk-dossier-card ${sevClass}`;
      card.innerHTML = `
        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; gap: 8px;">
          <div style="font-size: 14.5px; font-weight: 800; color: var(--text-main);">${escapeHtml(risk.title || `Risk ${id}`)}</div>
          <span class="${pillClass}">${escapeHtml(risk.severity_label || 'EXPOSURE')}</span>
        </div>
        <div class="${explainerClass}">
          <strong>Risk Assessment:</strong> ${escapeHtml(risk.assessment || '')}
        </div>
        <div class="solution-box" style="margin-top: 8px;">
          <strong>Recommended Fix:</strong> ${escapeHtml(risk.fix || '')}
        </div>
        <div class="risk-quote-box">
          <strong>Document Evidence:</strong><br>${escapeHtml(risk.quote || '')}
        </div>
        <div class="redline-copy-box">
          <div style="min-width: 0; flex: 1;">
            <strong>Recommended Clause / Redline:</strong>
            <div style="font-family: var(--font-mono); font-size: 11.5px; margin-top: 4px; color: var(--accent-text); word-break: break-word;">${escapeHtml(risk.redline || '')}</div>
          </div>
          <button onclick="copyRedlineText(${id})" id="copyRedlineBtn${id}" class="glass-pill-btn" style="padding: 5px 12px; font-size: 11px; flex-shrink: 0;">Copy Redline</button>
        </div>
      `;
      riskList.appendChild(card);
    });
  }
}

function shortHash(value) {
  return typeof value === 'string' ? `${value.slice(0, 12)}…` : 'unknown';
}
function copyRedlineText(id) {
  const btnId = "copyRedlineBtn" + id;
  const redline = (App.activeRedlines && App.activeRedlines[id]) || "";
  if (!redline) return;

  navigator.clipboard.writeText(redline).then(() => {
    const btn = document.getElementById(btnId);
    if (btn) {
      btn.textContent = '✓ Copied!';
      setTimeout(() => {
        btn.textContent = 'Copy Redline';
      }, 1800);
    }
  });
}

// ------------------------------------------------------------------
// 7. NEO4J GRAPH FORMAT ADAPTER & QUERY RUNNER
// ------------------------------------------------------------------
function normalizeNeo4jGraph(payload) {
  if (!payload) return { nodes: [], edges: [] };

  const labelMeta = {
    'ORGANIZATION': { color: '#3b82f6', icon: '🏛', radius: 22, type: 'entity' },
    'APPLICATION':  { color: '#a855f7', icon: '☁', radius: 24, type: 'hub' },
    'POLICY':       { color: '#6366f1', icon: '📜', radius: 20, type: 'policy' },
    'OBLIGATION':   { color: '#8b5cf6', icon: '⚖', radius: 19, type: 'obligation' },
    'CONTROL':      { color: '#06b6d4', icon: '🛡', radius: 18, type: 'compliance' },
    'FINDING':      { color: '#f59e0b', icon: '🔍', radius: 18, type: 'finding' },
    'RISK':         { color: '#ef4444', icon: '⚠️', radius: 20, type: 'risk' },
    'EVIDENCE':     { color: '#10b981', icon: '📄', radius: 17, type: 'compliance' },
    'DOCUMENT':     { color: '#64748b', icon: '📁', radius: 22, type: 'hub' },
    'CHUNK':        { color: '#475569', icon: '📑', radius: 15, type: 'chunk' }
  };

  const rawNodes = payload.nodes || [];
  const rawRels = payload.relationships || payload.edges || [];

  const nodes = rawNodes.map((n, idx) => {
    const id = String(n.id || n.identity || idx);
    const labels = n.labels || [String(n.type || n.label || 'ENTITY')];
    const primaryLabel = (labels[0] || 'ENTITY').toUpperCase();
    const props = n.properties || {};
    const meta = labelMeta[primaryLabel] || { color: '#8b5cf6', icon: '💠', radius: 18, type: 'entity' };

    const label = props.name || props.title || props.summary || props.id || n.label || id;
    const sub = props.jurisdiction || props.status || props.severity || primaryLabel;

    return {
      id: id,
      label: String(label).slice(0, 24),
      sub: String(sub).slice(0, 18),
      type: n.type || meta.type,
      color: n.color || meta.color,
      icon: n.icon || meta.icon,
      r: n.r || meta.radius,
      labels: labels,
      properties: props
    };
  });

  const edges = rawRels.map(r => {
    const startId = String(r.startNode !== undefined ? r.startNode : (r.start !== undefined ? r.start : (r.source !== undefined ? r.source : r.s)));
    const endId = String(r.endNode !== undefined ? r.endNode : (r.end !== undefined ? r.end : (r.target !== undefined ? r.target : r.t)));
    const relType = r.type || (r.properties && r.properties.type) || 'CONNECTED_TO';

    return {
      s: startId,
      t: endId,
      type: relType,
      label: relType,
      pulse: Math.random() * 0.9
    };
  });

  return { nodes, edges };
}

function renderGraphVisualAssets(assets) {
  const gallery = document.getElementById('graphVisualAssets');
  if (!gallery) return;
  gallery.replaceChildren();
  if (!assets.length) {
    gallery.textContent = 'No linked image crops in the loaded graph.';
    return;
  }
  const visibleAssets = assets.slice(0, 50);
  const heading = document.createElement('div');
  heading.className = 'retrieval-heading';
  heading.textContent = `Linked image evidence (${assets.length}${assets.length > visibleAssets.length ? `; showing ${visibleAssets.length}` : ''})`;
  gallery.appendChild(heading);
  const grid = document.createElement('div');
  grid.className = 'graph-visual-asset-grid';
  for (const item of visibleAssets) {
    const reference = item.reference || {};
    const card = document.createElement('figure');
    card.className = 'graph-visual-asset-card';
    const image = document.createElement('img');
    image.loading = 'lazy';
    image.alt = `Private source image from page ${reference.page_number || 'unknown'}`;
    image.referrerPolicy = 'no-referrer';
    image.src = apiUrl(`/visual-assets/${encodeURIComponent(reference.ingestion_run_id)}/${reference.page_number}/${encodeURIComponent(reference.source_block_id)}?image_sha256=${encodeURIComponent(reference.image_sha256)}`);
    const caption = document.createElement('figcaption');
    caption.textContent = `Page ${reference.page_number} · ${reference.source_block_id} · ${shortHash(reference.image_sha256)}`;
    card.append(image, caption);
    grid.appendChild(card);
  }
  gallery.appendChild(grid);
}

async function reloadGraphWithCurrentSettings() {
  const allNodes = [];
  const allEdges = [];
  const allVisualAssets = [];
  const nodeIds = new Set();
  const edgeIds = new Set();
  const assetIds = new Set();
  let offset = 0;
  try {
    do {
      const response = await fetch(apiUrl(`/graph?limit=1000&offset=${offset}`), { headers: apiHeaders() });
      const payload = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(apiErrorMessage(payload, response.status));
      for (const node of payload.nodes || []) {
        if (!nodeIds.has(node.id)) { nodeIds.add(node.id); allNodes.push(node); }
      }
      for (const edge of payload.edges || []) {
        if (!edgeIds.has(edge.id)) { edgeIds.add(edge.id); allEdges.push(edge); }
      }
      for (const item of payload.visual_assets || []) {
        const reference = item.reference || {};
        const key = `${item.attached_to}:${reference.image_sha256}`;
        if (!assetIds.has(key)) { assetIds.add(key); allVisualAssets.push(item); }
      }
      offset = payload.next_offset;
    } while (Number.isInteger(offset));

    const normalized = normalizeNeo4jGraph({ nodes: allNodes, edges: allEdges });
    App.backendNodes = normalized.nodes;
    App.backendEdges = normalized.edges;
    App.graphVisualAssets = allVisualAssets;
    App.graphLoaded = true;
    const pill = document.getElementById('graphNodesEdgesPill');
    if (pill) pill.textContent = `${normalized.nodes.length} Nodes • ${normalized.edges.length} Edges (Neo4j)`;
    const nodeCount = document.getElementById('graphNodeCount');
    const edgeCount = document.getElementById('graphEdgeCount');
    const loadStatus = document.getElementById('graphLoadStatus');
    const connectionBanner = document.getElementById('graphConnectionBanner');
    const connectionIcon = document.getElementById('graphConnectionIcon');
    if (nodeCount) nodeCount.textContent = normalized.nodes.length.toLocaleString();
    if (edgeCount) edgeCount.textContent = normalized.edges.length.toLocaleString();
    if (connectionBanner) connectionBanner.classList.remove('connection-error');
    if (connectionIcon) connectionIcon.textContent = '✓';
    if (loadStatus) loadStatus.textContent = normalized.nodes.length
      ? 'Connected to the persisted Neo4j graph.' : 'Neo4j is connected, but the graph has no renderable records.';
    renderGraphVisualAssets(allVisualAssets);
    syncWavesFromGraph(normalized.nodes, normalized.edges);
    if (normalized.nodes.length) {
      const first = normalized.nodes[0].properties || {};
      const fileLabel = first.filename || first.name || 'Persisted Neo4j corpus';
      const profile = document.getElementById('docProfileFileName');
      if (profile && App.stagedDocName === 'Current Neo4j corpus') profile.textContent = fileLabel;
    }
    initGraph();
    return normalized;
  } catch (error) {
    App.backendNodes = [];
    App.backendEdges = [];
    App.graphVisualAssets = [];
    App.graphLoaded = true;
    const pill = document.getElementById('graphNodesEdgesPill');
    if (pill) pill.textContent = 'Neo4j disconnected';
    const nodeCount = document.getElementById('graphNodeCount');
    const edgeCount = document.getElementById('graphEdgeCount');
    const connectionBanner = document.getElementById('graphConnectionBanner');
    const connectionIcon = document.getElementById('graphConnectionIcon');
    if (nodeCount) nodeCount.textContent = '0';
    if (edgeCount) edgeCount.textContent = '0';
    if (connectionBanner) connectionBanner.classList.add('connection-error');
    if (connectionIcon) connectionIcon.textContent = '!';
    const loadStatus = document.getElementById('graphLoadStatus');
    if (loadStatus) loadStatus.textContent = 'No Neo4j connection. Check that Neo4j and the API are running.';
    renderGraphVisualAssets([]);
    syncWavesFromGraph([], []);
    console.error('Could not load persisted Neo4j graph:', error);
    initGraph();
    return null;
  }
}
function executeCypherInSettings() {
  const summaryEl = document.getElementById('cypherResultSummary');
  if (summaryEl) summaryEl.textContent = 'Raw Cypher is not exposed to the frontend. Use the read-only /graph and /graph/search APIs.';
}

function toggleChatExpanded() {
  const panel = document.getElementById('bottomWorkspacePanel');
  const card = document.querySelector('.qa-ai-bubble-card');
  if (!panel && !card) return;
  App.isChatExpanded = !App.isChatExpanded;
  if (panel) panel.classList.toggle('panel-expanded', App.isChatExpanded);
  if (card) card.classList.toggle('chat-expanded', App.isChatExpanded);
  const label = document.getElementById('chatExpandLabel');
  const icon = document.getElementById('chatExpandIcon');
  if (label) label.textContent = App.isChatExpanded ? 'Restore' : 'Expand';
  if (icon) icon.textContent = App.isChatExpanded ? '⤡' : '⤢';
}

function downloadActiveDocument() {
  const docName = App.stagedDocName || 'Graph_Report';
  const payload = {
    document: docName,
    nodes: App.nodes?.length || 0,
    edges: App.edges?.length || 0,
    chatHistory: App.chatHistory || []
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `${docName.replace(/[^a-z0-9._-]/gi, '_')}_snapshot.json`;
  link.click();
  URL.revokeObjectURL(url);
}

function setChatHeight(height) {
  const messages = document.getElementById('aiMessageFeed');
  const card = document.querySelector('.qa-ai-bubble-card');
  const panel = document.getElementById('bottomWorkspacePanel');
  if (messages && Number.isFinite(height)) {
    const clamped = Math.max(240, Math.min(900, height));
    messages.style.minHeight = `${Math.min(460, clamped)}px`;
    localStorage.setItem('reg_chat_height', `${clamped}px`);
    const shouldExpand = clamped >= 600;
    App.isChatExpanded = shouldExpand;
    if (panel) panel.classList.toggle('panel-expanded', shouldExpand);
    if (card) card.classList.toggle('chat-expanded', shouldExpand);
    const label = document.getElementById('chatExpandLabel');
    const icon = document.getElementById('chatExpandIcon');
    if (label) label.textContent = shouldExpand ? 'Restore' : 'Expand';
    if (icon) icon.textContent = shouldExpand ? '⤡' : '⤢';
  }
}

function initChatResize() {
  const savedHeight = localStorage.getItem('reg_chat_height');
  if (savedHeight) {
    const px = parseInt(savedHeight, 10);
    if (Number.isFinite(px) && px < 600) {
      const messages = document.getElementById('aiMessageFeed');
      if (messages) messages.style.minHeight = `${Math.max(240, Math.min(460, px))}px`;
    }
  }
}

function clearChatMessages() {
  startNewConversation();
}

function exportChatConversation() {
  const blob = new Blob([JSON.stringify({
    exported_at: new Date().toISOString(),
    messages: App.chatHistory
  }, null, 2)], { type: 'application/json' });
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = objectUrl;
  link.download = `graph-evidence-chat-${Date.now()}.json`;
  link.click();
  URL.revokeObjectURL(objectUrl);
}
// 9. SETTINGS MODAL CONTROLLER & LIVE PING TEST
// ------------------------------------------------------------------
async function testApiConnection(showAlert = false) {
  const statusEls = [
    document.getElementById('initialApiStatusPill'),
    document.getElementById('apiStatusPill'),
    document.getElementById('dashboardApiStatusPill')
  ];
  const detailsEl = document.getElementById('apiStatusDetails');

  if (App.apiMode === 'standalone') {
    statusEls.forEach(el => {
      if (el) el.innerHTML = `<span style="width: 7px; height: 7px; border-radius: 50%; background: #eab308; box-shadow: 0 0 8px #eab308;"></span> <span>Standalone Mode</span>`;
    });
    if (detailsEl) detailsEl.textContent = "Offline demo mode active. Live graph search and ingestion are disabled.";
    return false;
  }

  const baseUrl = apiBaseUrl();
  const start = performance.now();
  try {
    const res = await fetch(apiUrl('/health/ready'), {
      method: 'GET',
      headers: App.apiToken ? { 'Authorization': `Bearer ${App.apiToken}` } : {}
    });
    const latency = Math.round(performance.now() - start);
    if (res.ok) {
      statusEls.forEach(el => {
        if (el) el.innerHTML = `<span style="width: 7px; height: 7px; border-radius: 50%; background: #10b981; box-shadow: 0 0 8px #10b981;"></span> <span>Connected (${latency}ms)</span>`;
      });
      if (detailsEl) detailsEl.innerHTML = `<span style="color:var(--emerald-text); font-weight:600;">● Online: API responding at ${baseUrl || 'current host'} (${latency}ms round-trip).</span>`;
      if (showAlert) alert(`API Connected successfully! Response time: ${latency}ms`);
      return true;
    }
  } catch (err) {
    console.warn("API ping failed:", err);
  }

  if (App.apiMode !== 'live') {
    const demoStart = performance.now();
    try {
      const verifyFlag = (showAlert || effectiveOpenAiKey()) ? '?verify_openai=1' : '';
      const demoRes = await fetch(demoUrl(`/api/health${verifyFlag}`), { headers: demoHeaders() });
      const demoLatency = Math.round(performance.now() - demoStart);
      if (demoRes.ok) {
        const healthData = await demoRes.json().catch(() => ({}));
        const oaiStatus = healthData.openai_status || 'not_configured';
        const oaiDetail = healthData.openai_detail || '';
        const pillSuffix = oaiStatus === 'valid' ? ' · OpenAI' : (oaiStatus === 'invalid' ? ' · OpenAI Err' : ' · Local');
        statusEls.forEach(el => {
          if (el) el.innerHTML = `<span style="width: 7px; height: 7px; border-radius: 50%; background: ${oaiStatus === 'invalid' ? '#f59e0b' : '#10b981'}; box-shadow: 0 0 8px ${oaiStatus === 'invalid' ? '#f59e0b' : '#10b981'};"></span> <span>Connected (${demoLatency}ms${pillSuffix})</span>`;
        });
        if (detailsEl) {
          if (oaiStatus === 'valid') {
            detailsEl.innerHTML = `<span style="color:var(--emerald-text); font-weight:600;">● Local Engine + OpenAI API Key Verified (${demoLatency}ms · ${escapeHtml(healthData.openai_model || 'gpt-4o-mini')}).</span>`;
          } else if (oaiStatus === 'invalid') {
            detailsEl.innerHTML = `<span style="color:var(--amber-text); font-weight:600;">⚠️ Local UI Active, but OpenAI key rejected: ${escapeHtml(oaiDetail)}</span>`;
          } else {
            detailsEl.innerHTML = `<span style="color:var(--emerald-text); font-weight:600;">● Local UI Server Active (${demoLatency}ms): :8000 backend offline; add an OpenAI API key below for LLM answers.</span>`;
          }
        }
        if (showAlert) {
          if (oaiStatus === 'valid') alert(`Connected! Local UI server + OpenAI API key verified (${demoLatency}ms).`);
          else if (oaiStatus === 'invalid') alert(`Local UI server connected, but OpenAI API key failed: ${oaiDetail}`);
          else alert(`Local UI server connected (${demoLatency}ms).`);
        }
        return true;
      }
    } catch (demoErr) {
      console.warn("Local UI server ping failed:", demoErr);
    }
  }

  statusEls.forEach(el => {
    if (el) el.innerHTML = `<span style="width: 7px; height: 7px; border-radius: 50%; background: #f59e0b; box-shadow: 0 0 8px #f59e0b;"></span> <span>API unavailable</span>`;
  });
  if (detailsEl) detailsEl.innerHTML = `<span style="color:var(--amber-text); font-weight:600;">● API unavailable. Check the backend URL and confirm FastAPI is running.</span>`;
  if (showAlert) alert("Backend API is unreachable. Check the configured backend URL and try again.");
  return false;
}

function openSettingsModal(defaultTab = 'api') {
  const modal = document.getElementById('settingsModal');
  if (!modal) return;
  modal.style.display = 'flex';
  switchSettingsTab(defaultTab);

  const urlInput = document.getElementById('settingApiUrl');
  if (urlInput) urlInput.value = App.apiBaseUrl || window.REGGRAPH_API_BASE_URL || 'http://127.0.0.1:8000';
  const modeSelect = document.getElementById('settingApiMode');
  if (modeSelect) modeSelect.value = App.apiMode;
  const oaiInput = document.getElementById('settingOpenAiKey');
  if (oaiInput) oaiInput.value = App.openAiKey || '';
  const graphSelect = document.getElementById('settingGraphSource');
  if (graphSelect) graphSelect.value = App.graphSource;

  const chargeSlider = document.getElementById('settingCharge');
  if (chargeSlider) chargeSlider.value = App.physicsParams.repulsion;
  const chargeDisp = document.getElementById('chargeValDisplay');
  if (chargeDisp) chargeDisp.textContent = App.physicsParams.repulsion;

  const distSlider = document.getElementById('settingDistance');
  if (distSlider) distSlider.value = App.physicsParams.springLength;
  const distDisp = document.getElementById('distanceValDisplay');
  if (distDisp) distDisp.textContent = App.physicsParams.springLength + 'px';

  const colSlider = document.getElementById('settingCollision');
  if (colSlider) colSlider.value = App.physicsParams.collision;
  const colDisp = document.getElementById('collisionValDisplay');
  if (colDisp) colDisp.textContent = App.physicsParams.collision + 'px';

  const confSlider = document.getElementById('settingRagConf');
  if (confSlider) confSlider.value = Math.round(App.ragConfidenceMin * 100);
  const confDisp = document.getElementById('ragConfDisplay');
  if (confDisp) confDisp.textContent = Math.round(App.ragConfidenceMin * 100) + '%';

  testApiConnection(false);
}

function closeSettingsModal() {
  const modal = document.getElementById('settingsModal');
  if (modal) modal.style.display = 'none';
}

function openTraceViewer() {
  const modal = document.getElementById('traceViewerModal');
  const frame = document.getElementById('traceViewerFrame');
  const traceLink = modal?.querySelector('a[href]');
  if (!modal || !frame || !traceLink) return;
  frame.loading = 'eager';
  if (frame.src === 'about:blank') frame.src = traceLink.href;
  modal.style.display = 'flex';
}

function closeTraceViewer() {
  const modal = document.getElementById('traceViewerModal');
  if (modal) modal.style.display = 'none';
}

function handleTraceViewerBackdropClick(event) {
  if (event.target?.id === 'traceViewerModal') closeTraceViewer();
}

document.addEventListener('keydown', event => {
  if (event.key === 'Escape') closeTraceViewer();
});

function handleSettingsBackdropClick(e) {
  if (e.target && e.target.id === 'settingsModal') {
    closeSettingsModal();
  }
}

function switchSettingsTab(tabKey) {
  document.querySelectorAll('.settings-tab-btn').forEach(btn => {
    btn.classList.toggle('active', btn.getAttribute('data-tab') === tabKey);
  });
  document.querySelectorAll('.settings-tab-content').forEach(c => {
    c.classList.remove('active');
  });
  const target = document.getElementById('tabContent' + tabKey.charAt(0).toUpperCase() + tabKey.slice(1));
  if (target) target.classList.add('active');
}

function saveSettingsAndApply() {
  const urlInput = document.getElementById('settingApiUrl');
  if (urlInput) {
    App.apiBaseUrl = urlInput.value.trim();
    localStorage.setItem('reg_api_url', App.apiBaseUrl);
  }
  const modeSelect = document.getElementById('settingApiMode');
  if (modeSelect) {
    App.apiMode = modeSelect.value;
    localStorage.setItem('reg_api_mode', App.apiMode);
  }
  const oaiInput = document.getElementById('settingOpenAiKey');
  if (oaiInput) {
    App.openAiKey = oaiInput.value.trim();
    localStorage.setItem('reg_openai_key', App.openAiKey);
  }
  const graphSelect = document.getElementById('settingGraphSource');
  if (graphSelect) {
    App.graphSource = graphSelect.value;
    localStorage.setItem('reg_graph_source', App.graphSource);
  }
  const confSlider = document.getElementById('settingRagConf');
  if (confSlider) {
    App.ragConfidenceMin = parseInt(confSlider.value, 10) / 100;
    localStorage.setItem('reg_rag_conf', App.ragConfidenceMin);
  }

  testApiConnection(false);
  closeSettingsModal();
  if (App.currentView === 'dashboard') {
    if (effectiveOpenAiKey() && App.apiMode !== 'live') {
      refreshActiveDocWithOpenAI();
    } else {
      reloadGraphWithCurrentSettings();
    }
  }
}

async function refreshActiveDocWithOpenAI() {
  const loadStatus = document.getElementById('graphLoadStatus');
  if (loadStatus) loadStatus.textContent = 'Analyzing active PDF with OpenAI (gpt-4o-mini)…';
  try {
    const res = await fetch(demoUrl('/api/analyze'), {
      method: 'POST',
      headers: { ...demoHeaders(), 'Content-Type': 'application/json' }
    });
    const payload = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(apiErrorMessage(payload, res.status));
    if (payload.graph) {
      const normalized = normalizeNeo4jGraph({
        nodes: (payload.graph.nodes || []).map(n => ({ ...n, labels: [n.role || 'ENTITY'], properties: { ...n, name: n.label } })),
        relationships: payload.graph.edges || []
      });
      App.backendNodes = normalized.nodes;
      App.backendEdges = normalized.edges;
      App.graphLoaded = true;
      App.demoActive = true;
      App.demoDocumentMeta = payload.document || App.demoDocumentMeta;
      App.demoSummaryData = payload.summary || null;
      App.demoRiskData = payload.risks || null;
      renderSummaryAndRisksFromPayload(payload);
      const pill = document.getElementById('graphNodesEdgesPill');
      if (pill) pill.textContent = `${normalized.nodes.length} Nodes • ${normalized.edges.length} Edges (OpenAI)`;
      const nodeCount = document.getElementById('graphNodeCount');
      const edgeCount = document.getElementById('graphEdgeCount');
      if (nodeCount) nodeCount.textContent = normalized.nodes.length.toLocaleString();
      if (edgeCount) edgeCount.textContent = normalized.edges.length.toLocaleString();
      syncWavesFromGraph(normalized.nodes, normalized.edges);
      initGraph();
    }
    if (loadStatus) loadStatus.textContent = `OpenAI analyzed ${payload.document?.name || App.stagedDocName}.`;
  } catch (err) {
    if (loadStatus) loadStatus.textContent = `OpenAI analysis error: ${err.message}`;
    reloadGraphWithCurrentSettings();
  }
}

function updateApiModeUI() {
  const modeSelect = document.getElementById('settingApiMode');
  if (modeSelect) {
    App.apiMode = modeSelect.value;
    testApiConnection(false);
  }
}

function updatePhysicsFromSlider() {
  const c = document.getElementById('settingCharge');
  const d = document.getElementById('settingDistance');
  const col = document.getElementById('settingCollision');
  if (c) {
    App.physicsParams.repulsion = parseInt(c.value, 10);
    document.getElementById('chargeValDisplay').textContent = c.value;
    localStorage.setItem('reg_phys_repulsion', c.value);
  }
  if (d) {
    App.physicsParams.springLength = parseInt(d.value, 10);
    document.getElementById('distanceValDisplay').textContent = d.value + 'px';
    localStorage.setItem('reg_phys_distance', d.value);
  }
  if (col) {
    App.physicsParams.collision = parseInt(col.value, 10);
    document.getElementById('collisionValDisplay').textContent = col.value + 'px';
    localStorage.setItem('reg_phys_collision', col.value);
  }
  if (App.nodes && App.nodes.length) {
    App.nodes.forEach(n => {
      if (!n.userPinned) {
        n.vx += (Math.random() - 0.5) * 0.45;
        n.vy += (Math.random() - 0.5) * 0.45;
      }
    });
  }
}

function resetPhysicsDefaults() {
  App.physicsParams = { repulsion: -240, springLength: 80, collision: 18 };
  const c = document.getElementById('settingCharge');
  if (c) c.value = -240;
  const cD = document.getElementById('chargeValDisplay');
  if (cD) cD.textContent = -240;
  const d = document.getElementById('settingDistance');
  if (d) d.value = 80;
  const dD = document.getElementById('distanceValDisplay');
  if (dD) dD.textContent = '80px';
  const col = document.getElementById('settingCollision');
  if (col) col.value = 18;
  const colD = document.getElementById('collisionValDisplay');
  if (colD) colD.textContent = '18px';
  localStorage.removeItem('reg_phys_repulsion');
  localStorage.removeItem('reg_phys_distance');
  localStorage.removeItem('reg_phys_collision');
  if (App.currentView === 'dashboard') initGraph();
}

// ------------------------------------------------------------------
// 10. INTERACTIVE FASTAPI-STYLE API DOCS MODAL
// ------------------------------------------------------------------
const DocsState = {
  target: 'local', // 'local' (:3000) | 'live' (:8000)
  filter: '',
  specs: { local: null, live: null }
};

const FALLBACK_LIVE_OPENAPI = {
  openapi: '3.1.0',
  info: { title: 'RegGraph AI — Graph-RAG Backend (:8000)', version: '1.0.0' },
  tags: [
    { name: 'Health', description: 'API liveness and Neo4j readiness checks.' },
    { name: 'Ingestion', description: 'PDF ingestion, CPCR revision, and Neo4j graph import.' },
    { name: 'Knowledge Graph', description: 'Persisted Neo4j graph retrieval and hybrid search.' },
    { name: 'Document Chat', description: 'Multi-turn grounded Q&A conversations and citations.' }
  ],
  paths: {
    '/health': { get: { tags: ['Health'], summary: 'Check API liveness', description: 'Reports whether the FastAPI process is running.' } },
    '/health/ready': { get: { tags: ['Health'], summary: 'Check Neo4j readiness', description: 'Verifies live Neo4j database connectivity.' } },
    '/ingestion': { post: { tags: ['Ingestion'], summary: 'Ingest PDF document', description: 'Multipart PDF upload -> screening -> CPCR chunking.' } },
    '/graph': { get: { tags: ['Knowledge Graph'], summary: 'Fetch Neo4j graph slice', description: 'Returns nodes, edges, and linked visual assets.' } },
    '/graph/search': { post: { tags: ['Knowledge Graph'], summary: 'Hybrid graph retrieval search', description: 'Runs full-text + vector RRF retrieval across Neo4j.' } },
    '/chat/documents': { get: { tags: ['Document Chat'], summary: 'List ingested chat documents', description: 'Lists documents available for scoped Q&A.' } },
    '/chat/conversations': { get: { tags: ['Document Chat'], summary: 'List chat conversations', description: 'Lists persisted multi-turn chat sessions.' } },
    '/chat': { post: { tags: ['Document Chat'], summary: 'Ask grounded document question', description: 'Runs Retrieval-Augmented Generation with page citations.' } }
  }
};

function defaultRequestBodyForOp(path, method) {
  if (method !== 'post' && method !== 'patch') return '';
  if (path === '/api/query') return JSON.stringify({ question: 'Summarize the key obligations and penalties.' }, null, 2);
  if (path === '/api/neo4j/cypher') return JSON.stringify({ query: 'MATCH (n)-[r]->(m) RETURN n, r, m LIMIT 10' }, null, 2);
  if (path === '/graph/search') return JSON.stringify({ query: 'security safeguards and penalties', top_k: 5 }, null, 2);
  if (path === '/chat') return JSON.stringify({ message: 'Summarize the selected documents and cite key pages.', doc_ids: [] }, null, 2);
  if (path === '/chat/conversations') return JSON.stringify({ title: 'API Explorer Session' }, null, 2);
  return '{}';
}

function openApiDocsModal() {
  const modal = document.getElementById('apiDocsModal');
  if (!modal) return;
  modal.style.display = 'flex';
  const target = (App.apiMode === 'live') ? 'live' : 'local';
  switchDocsTarget(target);
}

function closeApiDocsModal() {
  const modal = document.getElementById('apiDocsModal');
  if (modal) modal.style.display = 'none';
}

function openNativeFastApiDocs() {
  const targetUrl = DocsState.target === 'live' ? apiUrl('/docs') : demoUrl('/docs');
  window.open(targetUrl, '_blank', 'noopener,noreferrer');
}

async function switchDocsTarget(target) {
  DocsState.target = target;
  const localBtn = document.getElementById('docsTargetLocalBtn');
  const liveBtn = document.getElementById('docsTargetLiveBtn');
  if (localBtn) localBtn.classList.toggle('active', target === 'local');
  if (liveBtn) liveBtn.classList.toggle('active', target === 'live');

  const serverLabel = document.getElementById('docsActiveServerText');
  const base = target === 'live' ? apiBaseUrl() : demoUrl('');
  if (serverLabel) serverLabel.textContent = `Active Server: ${base} · OpenAPI Interactive Explorer`;

  const body = document.getElementById('apiDocsBody');
  if (body) body.innerHTML = `<div style="padding: 20px; text-align: center; color: var(--text-muted); font-size: 13px;">Loading OpenAPI schema from ${escapeHtml(base)}/openapi.json…</div>`;

  try {
    const specUrl = target === 'live' ? apiUrl('/openapi.json') : demoUrl('/openapi.json');
    const headers = target === 'live' ? apiHeaders() : demoHeaders();
    const res = await fetch(specUrl, { headers });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    DocsState.specs[target] = await res.json();
  } catch (err) {
    DocsState.specs[target] = target === 'live' ? FALLBACK_LIVE_OPENAPI : { tags: [], paths: {} };
    if (serverLabel && target === 'live') {
      serverLabel.textContent = `${base} offline — showing Graph-RAG OpenAPI reference schema`;
    }
  }
  renderApiDocs();
}

function filterApiDocs(val) {
  DocsState.filter = (val || '').trim().toLowerCase();
  renderApiDocs();
}

function renderApiDocs() {
  const body = document.getElementById('apiDocsBody');
  if (!body) return;
  const spec = DocsState.specs[DocsState.target];
  if (!spec || !spec.paths || !Object.keys(spec.paths).length) {
    body.innerHTML = `<div style="padding: 24px; text-align: center; color: var(--text-muted); font-size: 13px;">No OpenAPI routes available on this server.</div>`;
    return;
  }

  const tagDescriptions = {};
  (spec.tags || []).forEach(t => { if (t?.name) tagDescriptions[t.name] = t.description || ''; });

  const grouped = new Map();
  for (const [path, methods] of Object.entries(spec.paths)) {
    for (const [methodRaw, op] of Object.entries(methods || {})) {
      const method = methodRaw.toLowerCase();
      if (!['get', 'post', 'put', 'patch', 'delete'].includes(method)) continue;
      const summary = op.summary || op.operationId || '';
      const tag = (op.tags && op.tags[0]) || 'General';
      const haystack = `${method} ${path} ${tag} ${summary} ${op.description || ''}`.toLowerCase();
      if (DocsState.filter && !haystack.includes(DocsState.filter)) continue;
      if (!grouped.has(tag)) grouped.set(tag, []);
      grouped.get(tag).push({ path, method, op, summary });
    }
  }

  body.replaceChildren();
  if (!grouped.size) {
    body.innerHTML = `<div style="padding: 24px; text-align: center; color: var(--text-muted); font-size: 13px;">No endpoints match "${escapeHtml(DocsState.filter)}".</div>`;
    return;
  }

  let opCounter = 0;
  for (const [tag, ops] of grouped.entries()) {
    const section = document.createElement('section');
    const hdr = document.createElement('div');
    hdr.className = 'docs-tag-header';
    hdr.innerHTML = `
      <span class="docs-tag-title">${escapeHtml(tag)}</span>
      <span class="docs-tag-desc">${escapeHtml(tagDescriptions[tag] || `${ops.length} endpoint${ops.length > 1 ? 's' : ''}`)}</span>
    `;
    section.appendChild(hdr);

    for (const { path, method, op, summary } of ops) {
      const idx = ++opCounter;
      const card = document.createElement('div');
      card.className = `docs-op-card ${method}`;
      const isMultipart = path.includes('upload') || path.includes('ingestion');
      const defaultPayload = defaultRequestBodyForOp(path, method);
      const hasBody = (method === 'post' || method === 'patch') && !isMultipart;

      card.innerHTML = `
        <div class="docs-op-summary" onclick="this.parentElement.classList.toggle('open')">
          <span class="docs-method-badge ${method}">${escapeHtml(method)}</span>
          <span class="docs-op-path">${escapeHtml(path)}</span>
          <span class="docs-op-desc">${escapeHtml(summary)}</span>
        </div>
        <div class="docs-op-details">
          ${op.description ? `<div style="font-size: 12px; color: var(--text-secondary); line-height: 1.55;">${escapeHtml(op.description)}</div>` : ''}
          ${isMultipart ? `<div style="font-size: 11.5px; color: var(--text-muted);">Accepts <code>multipart/form-data</code> PDF file upload via the Upload Dropzone.</div>` : ''}
          ${hasBody ? `
            <div>
              <div style="font-size: 11px; font-weight: 700; color: var(--text-muted); margin-bottom: 4px;">Request Body (application/json)</div>
              <textarea id="docsBody_${idx}" class="docs-payload-area">${escapeHtml(defaultPayload)}</textarea>
            </div>
          ` : ''}
          <div style="display: flex; align-items: center; gap: 10px;">
            ${!isMultipart ? `<button type="button" onclick="executeDocsEndpoint('${escapeHtml(method)}', '${escapeHtml(path)}', ${idx}, ${hasBody})" class="glass-pill-btn btn-new-analysis" style="padding: 5px 14px; font-size: 11.5px;">▶ Execute</button>` : ''}
            <span id="docsStatus_${idx}" style="font-size: 11.5px; font-family: var(--font-mono); color: var(--text-muted);"></span>
          </div>
          <pre id="docsResp_${idx}" class="docs-response-pre" style="display: none;"></pre>
        </div>
      `;
      section.appendChild(card);
    }
    body.appendChild(section);
  }
}

async function executeDocsEndpoint(method, path, idx, hasBody) {
  const statusEl = document.getElementById(`docsStatus_${idx}`);
  const respEl = document.getElementById(`docsResp_${idx}`);
  if (statusEl) statusEl.textContent = 'Running…';
  if (respEl) {
    respEl.style.display = 'block';
    respEl.textContent = 'Sending request…';
  }
  const url = DocsState.target === 'live' ? apiUrl(path) : demoUrl(path);
  const headers = DocsState.target === 'live' ? { ...apiHeaders() } : { ...demoHeaders() };
  const opts = { method: method.toUpperCase(), headers };
  if (hasBody) {
    const area = document.getElementById(`docsBody_${idx}`);
    opts.headers['Content-Type'] = 'application/json';
    opts.body = area ? area.value : '{}';
  }
  const t0 = performance.now();
  try {
    const res = await fetch(url, opts);
    const ms = Math.round(performance.now() - t0);
    const txt = await res.text();
    let formatted = txt;
    try { formatted = JSON.stringify(JSON.parse(txt), null, 2); } catch (_) {}
    if (statusEl) statusEl.textContent = `HTTP ${res.status} · ${ms}ms`;
    if (respEl) respEl.textContent = formatted.slice(0, 8000);
  } catch (err) {
    if (statusEl) statusEl.textContent = 'Request failed';
    if (respEl) respEl.textContent = String(err.message || err);
  }
}

// ------------------------------------------------------------------
// LAUNCH ON INITIAL FIRST SCREEN (UPLOAD ONLY - NO SIDEBAR)
// ------------------------------------------------------------------
window.addEventListener('load', () => {
  const savedTheme = localStorage.getItem('reg_theme');
  if (savedTheme === 'light' || savedTheme === 'dark') {
    applyThemeState(savedTheme === 'dark');
  } else {
    applyThemeState(App.isDark);
  }
  returnToUploadFirstScreen();
  initChatResize();
  testApiConnection(false);
  loadChatWorkspace();
});
