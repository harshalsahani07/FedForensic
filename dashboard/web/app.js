// =============================================================
// FedForensic Dashboard — app.js
// Pure vanilla JS, no frameworks or dependencies beyond Chart.js
// =============================================================

'use strict';

// ─── 1. Constants ────────────────────────────────────────────
const API = {
  analyzeCsv:    '/api/analyze',
  analyzePcap:   '/api/analyze/pcap',
  health:        '/api/health',
  aiStatus:      '/api/ai/status',
  aiStream:      '/api/ai/explain/stream',
  federated:     '/api/federated',
  fedSimulate:   '/api/federated/simulate',
};

const THREAT_COLORS = {
  Reconnaissance:  '#f59e0b',
  WebAttack:       '#ec4899',
  C2_Botnet:       '#8b5cf6',
  LateralMovement: '#f97316',
  Exfiltration:    '#3b82f6',
  DDoS:            '#ef4444',
  Benign:          '#10b981',
  Inconclusive:    '#a16207',
};

const THREAT_LABELS = {
  Reconnaissance:  'Recon',
  WebAttack:       'Web Atk',
  C2_Botnet:       'C2/Botnet',
  LateralMovement: 'Lateral',
  Exfiltration:    'Exfil',
  DDoS:            'DDoS',
  Benign:          'Benign',
};

const KILL_CHAIN_ORDER = [
  'Reconnaissance', 'WebAttack', 'C2_Botnet',
  'LateralMovement', 'Exfiltration', 'DDoS',
];

const LEVEL_COLORS = {
  CRITICAL: '#ef4444',
  HIGH:     '#f97316',
  MEDIUM:   '#f59e0b',
  LOW:      '#10b981',
  REVIEW:   '#a16207',
};

const REVIEW_LABELS = {
  outside_training_range: 'Outside training range',
  low_confidence: 'Below calibrated cutoff',
  unvalidated_input: 'Model not validated on packet captures',
  profile_unavailable: 'Calibration profile unavailable',
};

const MODEL_LABELS = { master: 'Centralized RF', federated: 'Federated + DP' };

// ─── 2. Application state ────────────────────────────────────
const state = {
  analysisBusy: false,
  data:       null,          // current API response
  allEvents:  [],            // full events array (capped at 500)
  filtered:   [],            // events after filter applied
  filterType: 'all',
  sortCol:    'severity',
  sortDir:    'desc',
  charts:     {},            // Chart.js instances keyed by canvas id
};

// ─── 3. DOM references ───────────────────────────────────────
const $ = (sel, ctx = document) => ctx.querySelector(sel);
const $$ = (sel, ctx = document) => [...ctx.querySelectorAll(sel)];

const el = {
  threatBadge:      $('#threatBadge'),
  threatLabel:      $('#threatLabel'),
  dataSourceLabel:  $('#dataSourceLabel'),
  analysisModel:    $('#analysisModel'),
  evidenceBadge:    $('#evidenceBadge'),
  analysisError:    $('#analysisError'),
  modelMode:        $('#modelMode'),
  modelList:        $('#modelList'),
  statThreat:       $('#statThreat'),
  statFlows:        $('#statFlows'),
  statFlowsSub:     $('#statFlowsSub'),
  statAttacks:      $('#statAttacks'),
  statAttacksSub:   $('#statAttacksSub'),
  statChain:        $('#statChain'),
  statConf:         $('#statConf'),
  killChainNodes:   $('#killChainNodes'),
  kcStageBadge:     $('#kcStageBadge'),
  timelineSubtitle: $('#timelineSubtitle'),
  distSubtitle:     $('#distSubtitle'),
  alertFilter:      $('#alertFilter'),
  alertCount:       $('#alertCount'),
  alertTbody:       $('#alertTbody'),
  narrativeText:    $('#narrativeText'),
  uploadOverlay:    $('#uploadOverlay'),
  uploadDropzone:   $('#uploadDropzone'),
  uploadProgress:   $('#uploadProgress'),
  progressLabel:    $('#progressLabel'),
  progressBar:      $('#progressBar'),
  fileInput:        $('#fileInput'),
  pcapBar:          $('#pcapBar'),
  pcapFlows:        $('#pcapFlows'),
  pcapPkts:         $('#pcapPkts'),
  pcapProtos:       $('#pcapProtos'),
  pcapIPs:          $('#pcapIPs'),
  pcapDpi:          $('#pcapDpi'),
  dpiPanel:         $('#dpiPanel'),
  dpiBadge:         $('#dpiBadge'),
  dpiTbody:         $('#dpiTbody'),
  aiStatusPill:     $('#aiStatusPill'),
  aiModelSelect:    $('#aiModelSelect'),
  btnAiStatus:      $('#btnAiStatus'),
  aiQuestionInput:  $('#aiQuestionInput'),
  btnAiExplain:     $('#btnAiExplain'),
  btnAiExplainShortcut: $('#btnAiExplainShortcut'),
  btnAiMitigate:    $('#btnAiMitigate'),
  btnAiDpi:         $('#btnAiDpi'),
  btnAiAsk:         $('#btnAiAsk'),
  aiOutput:         $('#aiOutput'),
  fedConfigBadge:   $('#fedConfigBadge'),
  fedAuditBadge:    $('#fedAuditBadge'),
  fedEpsilonSelect: $('#fedEpsilonSelect'),
  btnFedSimulate:   $('#btnFedSimulate'),
  fedMetricsGrid:   $('#fedMetricsGrid'),
  fedNodesTbody:    $('#fedNodesTbody'),
  fedClassTbody:    $('#fedClassTbody'),
  fedPlotWrap:      $('#fedPlotWrap'),
  fedPlotImg:       $('#fedPlotImg'),
  btnUpload:        $('#btnUpload'),
  btnExportCSV:     $('#btnExportCSV'),
  btnExportPDF:     $('#btnExportPDF'),
  uploadClose:      $('#uploadClose'),
};

// ─── 4. API calls ─────────────────────────────────────────────

async function requestAnalysis(endpoint, options) {
  const query = new URLSearchParams({ model_mode: el.modelMode.value });
  const res = await fetch(endpoint + '?' + query, options);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(typeof err.detail === 'string' ? err.detail : 'Analysis failed (HTTP ' + res.status + ').');
  }
  const result = await res.json();
  if (typeof result.inconclusive_count !== 'number') {
    throw new Error('Restart the FedForensic server to use the updated model checks.');
  }
  return result;
}

async function checkHealth() {
  try {
    const res = await fetch(API.health);
    return res.ok ? res.json() : null;
  } catch {
    return null;
  }
}

// ─── 5. Render: stats ────────────────────────────────────────

function animateCount(el, target, isFloat = false, prefix = '', suffix = '') {
  const start    = 0;
  const duration = 900;
  const step     = 16;
  const steps    = Math.ceil(duration / step);
  let   current  = 0;

  const timer = setInterval(() => {
    current++;
    const progress = current / steps;
    // Ease out cubic
    const eased = 1 - Math.pow(1 - progress, 3);
    const value  = start + (target - start) * eased;

    el.textContent = prefix + (isFloat
      ? (value * 100).toFixed(1) + '%'
      : Math.round(value).toLocaleString()) + suffix;

    if (current >= steps) {
      clearInterval(timer);
      el.textContent = prefix + (isFloat
        ? (target * 100).toFixed(1) + '%'
        : Math.round(target).toLocaleString()) + suffix;
    }
  }, step);
}

function renderStats(data) {
  const { threat_level, total_flows, attack_count, stages_detected, avg_confidence } = data;
  const reviewCount = data.inconclusive_count || 0;
  const benign_pct = ((data.benign_count || 0) / total_flows * 100).toFixed(1);
  const atk_pct    = (attack_count / total_flows * 100).toFixed(1);

  // Threat level
  el.statThreat.textContent = threat_level;
  el.statThreat.style.color = LEVEL_COLORS[threat_level] || '#f1f5f9';
  el.statThreat.style.textShadow = `0 0 24px ${LEVEL_COLORS[threat_level]}44`;

  // Sidebar threat badge
  el.threatBadge.setAttribute('data-level', threat_level);
  el.threatLabel.textContent = threat_level;

  // Counts with animation
  animateCount(el.statFlows, total_flows);
  el.statFlowsSub.textContent = reviewCount ? `${reviewCount.toLocaleString()} inconclusive` : `${benign_pct}% benign`;

  animateCount(el.statAttacks, attack_count);
  el.statAttacksSub.textContent = `${atk_pct}% of traffic`;

  el.statChain.textContent = `${stages_detected} / 6`;

  // Confidence
  if (attack_count) animateCount(el.statConf, avg_confidence, true);
  else el.statConf.textContent = '—';
}

// ─── 6. Render: source badge ─────────────────────────────────

function renderSourceBadge(data) {
  const labels = { csv: 'CSV Upload', pcap: 'PCAP Upload' };
  el.dataSourceLabel.textContent = labels[data.source] || data.source;

  el.analysisModel.hidden = false;
  const agreement = data.federated_agreement_pct;
  const appliedModel = MODEL_LABELS[data.model_mode] || '';
  el.analysisModel.textContent = agreement == null ? appliedModel : appliedModel + ' · ' + agreement + '% agreement';

  const hash = data.evidence_sha256;
  el.evidenceBadge.hidden = !hash;
  el.evidenceBadge.textContent = hash ? 'SHA-256 ' + hash.slice(0, 12) + '…' : '';
  el.evidenceBadge.title = hash ? data.filename + '\nSHA-256 ' + hash : '';
  el.evidenceBadge.setAttribute('aria-label', el.evidenceBadge.title);
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, char => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[char]);
}

// ─── 7. Render: PCAP info bar ────────────────────────────────

function renderPcapBar(info) {
  if (!info) {
    el.pcapBar.hidden = true;
    return;
  }

  el.pcapFlows.textContent = `${(info.flow_count || 0).toLocaleString()} flows`;
  el.pcapPkts.textContent  = `${(info.pkt_count  || 0).toLocaleString()} pkts`;
  el.pcapProtos.textContent = `TCP:${info.tcp_flows} UDP:${info.udp_flows} ICMP:${info.icmp_flows}`;
  el.pcapIPs.textContent   = `${info.unique_src_ips} src IPs → ${info.unique_dst_ips} dst IPs`;
  if (el.pcapDpi) {
    const topics = (info.mqtt_topics || []).slice(0, 3).join(', ');
    const uris   = (info.coap_uris || []).slice(0, 3).join(', ');
    const extra  = [topics ? `Topics:[${topics}]` : '', uris ? `CoAP:[${uris}]` : ''].filter(Boolean).join(' ');
    el.pcapDpi.textContent = `DPI:${info.dpi_verified || 0} | MQTT:${info.mqtt_dpi_verified || 0}/${info.mqtt_flows || 0} | CoAP:${info.coap_dpi_verified || 0}/${info.coap_flows || 0}${extra ? ' | ' + extra : ''}`;
  }
  el.pcapBar.hidden = false;
}

function renderDpiPanel(info) {
  const preview = info?.dpi_flows_preview || [];
  el.dpiBadge.textContent = `${info?.dpi_verified || 0} wire-verified flows`;
  el.dpiTbody.innerHTML = preview.map(row => `
    <tr>
      <td>${escapeHtml(row.src || '—')}</td>
      <td>${escapeHtml(row.dst || '—')}</td>
      <td><span class="threat-badge" style="background:rgba(59,130,246,0.15);color:#60a5fa">${escapeHtml(row.protocol || '—')}</span></td>
      <td>${row.verified ? '✅ DPI' : 'Port'}</td>
      <td>${escapeHtml(row.detail || '—')}</td>
      <td style="color:${row.alerts ? '#f87171' : '#94a3b8'}">${escapeHtml(row.alerts || 'None')}</td>
    </tr>`).join('');
  el.dpiPanel.hidden = preview.length === 0;
}

async function loadFederatedSection(preloaded = null) {
  if (!el.fedMetricsGrid) return;
  try {
    let fed = preloaded;
    if (!fed) {
      const res = await fetch(API.federated);
      if (!res.ok) throw new Error('Federated metrics unavailable');
      fed = await res.json();
    }
    const cfg = fed.config || {};
    const c   = fed.centralized || {};
    const f   = fed.federated || {};
    const tr  = fed.privacy_accuracy_tradeoff || {};
    const gain = tr.federation_gain_pct ?? 0;

    if (el.fedConfigBadge) {
      const dataset = fed.dataset === 'synthetic_demo' ? 'Synthetic demo' : 'CIC-IoT 2023';
      el.fedConfigBadge.textContent = `${dataset} · ${cfg.n_clients || 5} Non-IID Nodes · ${cfg.n_rounds || 3} Rounds · DP ε=${cfg.epsilon ?? 2.0}`;
    }

    const http = fed.http_audit?.privacy_audit;
    if (el.fedAuditBadge) {
      el.fedAuditBadge.textContent = http
        ? `✓ HTTP Audit: ${http.raw_rows_transmitted} raw rows sent · ${http.raw_data_kept_on_edge_mb} MB on edge · ${http.model_weights_received_mb} MB weights`
        : `Federated Acc ${(f.accuracy * 100).toFixed(2)}% vs Centralized ${(c.accuracy * 100).toFixed(2)}%`;
    }

    el.fedMetricsGrid.innerHTML = `
      <div class="fed-stat"><span class="stat-label">Avg Isolated Node</span><span class="fed-stat-val" style="color:#d97706">${((tr.avg_local_acc || 0) * 100).toFixed(2)}%</span></div>
      <div class="fed-stat"><span class="stat-label">Federated + DP Global</span><span class="fed-stat-val" style="color:#059669">${((f.accuracy || 0) * 100).toFixed(2)}%</span></div>
      <div class="fed-stat"><span class="stat-label">Gain vs Solo Node</span><span class="fed-stat-val" style="color:#0d83fd">${gain >= 0 ? '+' : ''}${gain.toFixed(2)}%</span></div>
      <div class="fed-stat"><span class="stat-label">Privacy Cost (ε=${cfg.epsilon ?? 2.0})</span><span class="fed-stat-val" style="color:#6f42c1">${(tr.privacy_cost_pct || 0).toFixed(2)}%</span></div>
    `;

    const nodes = fed.local_nodes || [];
    if (el.fedNodesTbody) {
      el.fedNodesTbody.innerHTML = nodes.map(n => `
        <tr>
          <td>Node ${n.node_id} · ${n.name}</td>
          <td>${(n.n_rows || 0).toLocaleString()}</td>
          <td>${(n.unseen_classes || []).join(', ') || 'None'}</td>
          <td style="color:#d97706">${((n.local_only_accuracy || 0) * 100).toFixed(2)}%</td>
        </tr>`).join('') + `
        <tr class="fed-global-row">
          <td><strong>🌐 Global Federated Model</strong></td>
          <td><strong>0 shared</strong></td>
          <td><strong>None (All 7)</strong></td>
          <td style="color:#059669"><strong>${((f.accuracy || 0) * 100).toFixed(2)}%</strong></td>
        </tr>`;
    }

    if (el.fedClassTbody) {
      const cMap = c.per_class || {};
      const fMap = f.per_class || {};
      const classRows = Object.keys(cMap).map(cls => {
        const cv = cMap[cls] ?? 0;
        const fv = fMap[cls] ?? 0;
        const d  = fv - cv;
        return `<tr><td>${cls}</td><td>${cv.toFixed(4)}</td><td>${fv.toFixed(4)}</td><td style="color:${d >= -0.04 ? '#059669' : '#d97706'}">${d >= 0 ? '+' : ''}${d.toFixed(4)}</td></tr>`;
      }).join('');
      const roundRows = (fed.round_history || []).map(r =>
        `<tr><td>Round ${r.round}</td><td>—</td><td>Acc ${r.accuracy.toFixed(4)}</td><td>${r.total_trees} trees</td></tr>`
      ).join('');
      el.fedClassTbody.innerHTML = classRows + roundRows;
    }

    if (el.fedPlotWrap && el.fedPlotImg) {
      el.fedPlotWrap.hidden = !fed.plot_url;
      if (fed.plot_url) el.fedPlotImg.src = fed.plot_url;
    }
  } catch {
    if (el.fedAuditBadge) el.fedAuditBadge.textContent = 'Run python src/federated.py to populate';
  }
}

async function runFederatedSimulation() {
  if (!el.btnFedSimulate) return;
  const eps = parseFloat(el.fedEpsilonSelect?.value || '2.0');
  const origLabel = el.btnFedSimulate.textContent;
  el.btnFedSimulate.disabled = true;
  el.btnFedSimulate.textContent = `Running DP ε=${eps}…`;
  if (el.fedAuditBadge) el.fedAuditBadge.textContent = `⏳ Training 5 Non-IID edge nodes (3 rounds, DP ε=${eps})…`;
  try {
    const res = await fetch(API.fedSimulate, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ epsilon: eps }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => null);
      throw new Error(typeof body?.detail === 'string' ? body.detail : `Simulation failed (HTTP ${res.status})`);
    }
    await loadFederatedSection(await res.json());
  } catch (err) {
    if (el.fedAuditBadge) el.fedAuditBadge.textContent = `⚠️ ${err.message}`;
  } finally {
    el.btnFedSimulate.disabled = false;
    el.btnFedSimulate.textContent = origLabel;
  }
}

function _formatAiMarkdown(raw) {
  const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  return esc(raw)
    .replace(/^###\s+(.+)$/gm, '<h4 class="ai-md-h">$1</h4>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\n/g, '<br>');
}

function renderAiEmptyState(message) {
  if (!el.aiOutput) return;
  el.aiOutput.className = 'ai-output ai-output--empty';
  el.aiOutput.innerHTML = `<div class="ai-empty-state"><div class="ai-empty-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M12 3 20 6v5c0 5-3.4 8.7-8 10-4.6-1.3-8-5-8-10V6l8-3Z"/><path d="m9 12 2 2 4-4"/></svg></div><h4>Your Investigation Starts Here</h4><p>${escapeHtml(message)}</p></div>`;
}

async function refreshOllamaStatus() {
  const previous = el.aiModelSelect.value;
  el.btnAiStatus.disabled = true;
  el.aiStatusPill.textContent = 'Checking AI engine…';
  el.aiStatusPill.className = 'ai-status-pill ai-status-pill--checking';
  try {
    const res = await fetch(API.aiStatus);
    if (!res.ok) throw new Error('Status check failed');
    const info = await res.json();
    const models = info.online ? (info.models || []) : [];
    if (!models.length) {
      el.aiModelSelect.replaceChildren(new Option('No model available', ''));
      el.aiStatusPill.textContent = info.online ? 'AI engine online · no models installed' : 'AI engine offline · start the local service';
      el.aiStatusPill.className = 'ai-status-pill ai-status-pill--offline';
      return '';
    }
    el.aiModelSelect.replaceChildren(...models.map(model => new Option(model, model)));
    if (models.includes(previous)) el.aiModelSelect.value = previous;
    el.aiStatusPill.textContent = 'AI Engine Connected';
    el.aiStatusPill.className = 'ai-status-pill ai-status-pill--online';
    return el.aiModelSelect.value;
  } catch {
    el.aiModelSelect.replaceChildren(new Option('No model available', ''));
    el.aiStatusPill.textContent = 'AI engine status unavailable';
    el.aiStatusPill.className = 'ai-status-pill ai-status-pill--offline';
    return '';
  } finally {
    el.btnAiStatus.disabled = false;
  }
}

async function explainWithOllama(question = null) {
  if (!el.aiOutput) return;
  if (!state.data) {
    renderAiEmptyState('Upload evidence to begin an AI-guided investigation.');
    return;
  }
  const data = state.data;
  const aiBtns = [el.btnAiExplain, el.btnAiExplainShortcut, el.btnAiMitigate, el.btnAiDpi, el.btnAiAsk].filter(Boolean);
  if (aiBtns.some(button => button.disabled)) return;
  aiBtns.forEach(b => { b.disabled = true; });

  try {
    const model = el.aiModelSelect.value || await refreshOllamaStatus();
    if (data !== state.data) return;
    if (!model) throw new Error(el.aiStatusPill.textContent);
    const started = performance.now();
    el.aiOutput.className = 'ai-output ai-output--loading';
    el.aiOutput.innerHTML = `<span class="ai-meta">AI engine is preparing the investigation with <strong>${escapeHtml(model)}</strong></span><div class="ai-loading-state"><span class="ai-loading-spinner" aria-hidden="true"></span><span>Analyzing security evidence...</span></div><div id="aiStreamBody"></div>`;
    const bodyEl = $('#aiStreamBody', el.aiOutput);
    const res = await fetch(API.aiStream, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model,
        question,
        threat_level: state.data.threat_level,
        total_flows: state.data.total_flows,
        attack_count: state.data.attack_count,
        inconclusive_count: state.data.inconclusive_count || 0,
        avg_confidence: state.data.avg_confidence,
        kill_chain: state.data.kill_chain || {},
        events: (state.data.events || []).filter(event => event.stage > 0).slice(0, 6),
        pcap_info: state.data.pcap_info || null,
      }),
    });
    if (!res.ok) {
      const errBody = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(errBody.detail || res.statusText);
    }
    if (!res.headers.get('content-type')?.includes('application/x-ndjson')) {
      throw new Error('Restart the FedForensic server to use the updated AI engine connection.');
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let fullText = '';
    let buffer = '';
    while (true) {
      const { value, done } = await reader.read();
      if (data !== state.data) {
        await reader.cancel();
        return;
      }
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.error) throw new Error(event.error);
        fullText += event.text || '';
      }
      bodyEl.innerHTML = _formatAiMarkdown(fullText);
    }
    if (!fullText.trim()) throw new Error('The AI engine returned an empty response.');
    const elapsed = ((performance.now() - started) / 1000).toFixed(1);
    const meta = $('.ai-meta', el.aiOutput);
    if (meta) meta.innerHTML = `✓ <strong>AI investigation complete</strong> · ${elapsed}s · Local analysis · ${escapeHtml(model)}`;
    el.aiOutput.className = 'ai-output ai-output--success';
  } catch (err) {
    if (data === state.data) {
      el.aiOutput.className = 'ai-output ai-output--error';
      const message = String(err.message).replace(/ollama/ig, 'AI engine');
      el.aiOutput.innerHTML = `<div class="ai-error-state"><strong>Investigation unavailable</strong><p>${escapeHtml(message)}</p></div>`;
    }
  } finally {
    aiBtns.forEach(b => { b.disabled = false; });
  }
}

// ─── 8. Render: model health dots ────────────────────────────

function renderModelHealth(health) {
  $$('.model-item', el.modelList).forEach(item => {
    const dot = $('.model-dot', item);
    const loaded = health?.[item.dataset.model + '_loaded'];
    const status = typeof loaded !== 'boolean' ? 'Unknown' : loaded ? 'Available' : 'Unavailable';
    dot.className = `model-dot ${status === 'Unknown' ? 'model-dot--unknown' : loaded ? 'model-dot--ok' : 'model-dot--error'}`;
    dot.title = status;
    dot.setAttribute('aria-label', status);
    item.title = `${$('.model-name', item).textContent}: ${status}`;
  });
}

// ─── 9. Render: Kill Chain ────────────────────────────────────

const KILL_CHAIN_ICONS = {
  Reconnaissance: '<circle cx="10" cy="10" r="6"/><path d="m14.5 14.5 4 4"/>',
  WebAttack: '<circle cx="12" cy="12" r="8"/><path d="M4 12h16M12 4c-3 3-3 13 0 16M12 4c3 3 3 13 0 16"/>',
  C2_Botnet: '<circle cx="12" cy="5" r="2"/><circle cx="5" cy="18" r="2"/><circle cx="19" cy="18" r="2"/><path d="M11 7 6 16m7-9 5 9M7 18h10"/>',
  LateralMovement: '<path d="M4 8h13m-3-3 3 3-3 3M20 16H7m3-3-3 3 3 3"/>',
  Exfiltration: '<path d="M12 15V4m-4 4 4-4 4 4M5 14v5h14v-5"/>',
  DDoS: '<rect x="5" y="4" width="14" height="6" rx="1"/><rect x="5" y="14" width="14" height="6" rx="1"/><path d="M8 7h.01M8 17h.01M11 7h5M11 17h5"/>',
};

function renderKillChain(kc) {
  el.killChainNodes.innerHTML = '';

  const detectedCount = Object.keys(kc).length;
  el.kcStageBadge.textContent = `${detectedCount} of 6 stages · Lockheed Martin`;

  KILL_CHAIN_ORDER.forEach((cat, idx) => {
    const info   = kc[cat];
    const active = !!info;
    const color  = info?.color || THREAT_COLORS[cat] || '#888';

    const node = document.createElement('div');
    node.className = `kc-node ${active ? 'kc-node--active' : 'kc-node--inactive'}`;
    node.setAttribute('role', 'listitem');
    node.setAttribute('aria-label', `${cat}: ${active ? info.count + ' events' : 'not detected'}`);

    if (active) {
      node.style.borderLeftColor = color;
    }

    const confPct = active ? Math.round(info.confidence * 100) : 0;

    node.innerHTML = `
      <span class="kc-stage-num">S${info?.stage ?? idx + 1}</span>
      <span class="kc-icon" style="color:${color}"><svg viewBox="0 0 24 24" aria-hidden="true" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${KILL_CHAIN_ICONS[cat]}</svg></span>
      <span class="kc-name">${info?.short ?? cat.replace(/([A-Z])/g, ' $1').trim()}</span>
      ${active
        ? `<span class="kc-count">${info.count.toLocaleString()}</span>
           <div class="kc-conf-wrap">
             <span class="kc-conf-label">${confPct}% conf.</span>
             <div class="kc-conf-bar">
               <div class="kc-conf-fill" style="width:${confPct}%; background:${color};"></div>
             </div>
           </div>`
        : `<span class="kc-count kc-count--inactive">Not detected</span>`
      }
    `;

    el.killChainNodes.appendChild(node);
  });
}

// ─── 10. Charts ──────────────────────────────────────────────

const CHART_DEFAULTS = {
  animation:    { duration: 600 },
  responsive:   true,
  maintainAspectRatio: false,
  plugins: {
    legend: {
      labels: {
        color:     '#475569',
        font:      { family: "'Inter', sans-serif", size: 11 },
        boxWidth:  10,
        padding:   12,
      },
    },
    tooltip: {
      backgroundColor: '#ffffff',
      borderColor:     'rgba(0,0,0,0.1)',
      borderWidth:     1,
      titleColor:      '#212529',
      bodyColor:       '#475569',
      padding:         10,
      cornerRadius:    8,
      displayColors:   true,
      boxWidth:        8,
      boxHeight:       8,
    },
  },
};

function destroyChart(id) {
  if (state.charts[id]) {
    state.charts[id].destroy();
    delete state.charts[id];
  }
}

// Timeline scatter chart
function renderTimelineChart(events) {
  destroyChart('chartTimeline');

  // Sample up to 400 events to keep the chart fast
  const sample  = events.filter(e => e.stage > 0).slice(0, 400);
  const times = sample.map(ev => Date.parse(ev.timestamp));
  const useTimestamps = times.length > 0 && times.every(Number.isFinite);
  const start = useTimestamps ? Math.min(...times) : 0;
  const byType  = {};
  sample.forEach((ev, i) => {
    const t = ev.predicted;
    if (!byType[t]) byType[t] = [];
    byType[t].push({ x: useTimestamps ? (times[i] - start) / 1000 : i, y: THREAT_LABELS[t] || t });
  });

  const datasets = Object.entries(byType).map(([type, pts]) => ({
    label:           THREAT_LABELS[type] || type,
    data:            pts,
    backgroundColor: THREAT_COLORS[type] || '#888',
    pointRadius:     3,
    pointHoverRadius: 5,
  }));

  el.timelineSubtitle.textContent = `${sample.length} attack events`;

  const ctx = $('#chartTimeline').getContext('2d');
  state.charts['chartTimeline'] = new Chart(ctx, {
    type: 'scatter',
    data: { labels: Object.keys(byType).map(type => THREAT_LABELS[type] || type), datasets },
    options: {
      ...CHART_DEFAULTS,
      scales: {
        x: {
          grid:  { color: 'rgba(0,0,0,0.05)' },
          ticks: { color: '#475569', maxTicksLimit: 6, font: { family: "'JetBrains Mono', monospace", size: 10 } },
          title: { display: true, text: useTimestamps ? 'Seconds since first plotted alert' : 'Event index', color: '#475569', font: { size: 10 } },
        },
        y: {
          type: 'category',
          grid:  { color: 'rgba(0,0,0,0.05)' },
          ticks: { color: '#475569', font: { family: "'JetBrains Mono', monospace", size: 10 } },
          title: { display: true, text: 'Threat category', color: '#475569', font: { size: 10 } },
        },
      },
    },
  });
}

// Distribution donut
function renderDistChart(kc) {
  destroyChart('chartDist');

  const labels = [], counts = [], colors = [], borders = [];
  Object.entries(kc).forEach(([cat, info]) => {
    labels.push(info.short || THREAT_LABELS[cat] || cat);
    counts.push(info.count);
    colors.push(info.color);
    borders.push(info.color);
  });

  const total = counts.reduce((a, b) => a + b, 0);
  el.distSubtitle.textContent = `${total.toLocaleString()} attack events`;

  const ctx = $('#chartDist').getContext('2d');
  state.charts['chartDist'] = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels,
      datasets: [{ data: counts, backgroundColor: colors, borderColor: borders, borderWidth: 1.5, hoverOffset: 8 }],
    },
    options: {
      ...CHART_DEFAULTS,
      cutout: '65%',
      plugins: {
        ...CHART_DEFAULTS.plugins,
        legend: { ...CHART_DEFAULTS.plugins.legend, position: 'right' },
      },
    },
  });
}

// Confidence horizontal bar
function renderConfChart(kc) {
  destroyChart('chartConf');

  const labels  = [], values = [], colors = [];
  KILL_CHAIN_ORDER.forEach(cat => {
    if (!kc[cat]) return;
    labels.push(kc[cat].short || THREAT_LABELS[cat] || cat);
    values.push(+(kc[cat].confidence * 100).toFixed(1));
    colors.push(kc[cat].color);
  });

  const ctx = $('#chartConf').getContext('2d');
  state.charts['chartConf'] = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Confidence (%)',
        data: values,
        backgroundColor: colors,
        borderColor: colors,
        borderWidth: 1,
        borderRadius: 4,
      }],
    },
    options: {
      ...CHART_DEFAULTS,
      scales: {
        x: { grid: { color: 'rgba(0,0,0,0.05)' }, ticks: { color: '#475569', font: { family: "'JetBrains Mono', monospace", size: 10 } } },
        y: { grid: { color: 'rgba(0,0,0,0.05)' }, ticks: { color: '#475569', font: { family: "'JetBrains Mono', monospace", size: 11 }, callback: value => value + '%' }, title: { display: true, text: 'Confidence (%)', color: '#475569' }, min: 0, max: 100 },
      },
    },
  });
}

// Event volume horizontal bar
function renderVolumeChart(kc) {
  destroyChart('chartVolume');

  const labels = [], values = [], colors = [];
  KILL_CHAIN_ORDER.forEach(cat => {
    if (!kc[cat]) return;
    labels.push(kc[cat].short || THREAT_LABELS[cat] || cat);
    values.push(kc[cat].count);
    colors.push(kc[cat].color);
  });

  const ctx = $('#chartVolume').getContext('2d');
  state.charts['chartVolume'] = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Events',
        data: values,
        backgroundColor: colors,
        borderRadius: 4,
      }],
    },
    options: {
      ...CHART_DEFAULTS,
      indexAxis: 'y',
      scales: {
        x: { beginAtZero: true, grid: { color: 'rgba(0,0,0,0.05)' }, ticks: { color: '#475569', precision: 0, font: { family: "'JetBrains Mono', monospace", size: 11 } }, title: { display: true, text: 'Events', color: '#475569' } },
        y: { grid: { display: false }, ticks: { color: '#475569', font: { family: "'Inter', sans-serif", size: 11 } } },
      },
    },
  });
}

function renderAllCharts(data) {
  renderTimelineChart(data.events || []);
  renderDistChart(data.kill_chain || {});
  renderConfChart(data.kill_chain || {});
  renderVolumeChart(data.kill_chain || {});
}

// ─── 11. Render: Alert table ──────────────────────────────────

function getThreatBadgeHtml(type) {
  const color = THREAT_COLORS[type] || '#888';
  const label = THREAT_LABELS[type] || type;
  const bg    = `${color}22`;
  const border= `${color}55`;
  return `<span class="threat-badge" style="color:${color};background:${bg};border:1px solid ${border};">${label}</span>`;
}

function getSeverityPips(sev) {
  const n = Math.round(Math.min(Math.max(sev, 0), 10));
  let html = '<span class="sev-pip">';
  for (let i = 0; i < 10; i++) {
    html += `<span${i < n ? ' class="lit"' : ''}></span>`;
  }
  return html + '</span>';
}

function getConfBar(conf) {
  const pct   = Math.round(conf * 100);
  const color = pct > 85 ? '#10b981' : pct > 65 ? '#f59e0b' : '#ef4444';
  return `<span class="conf-cell">
    <span style="font-family:'JetBrains Mono',monospace;font-size:11px;">${pct}%</span>
    <span class="conf-bar"><span class="conf-fill" style="width:${pct}%;background:${color};"></span></span>
  </span>`;
}

function sortEvents(events) {
  const { sortCol, sortDir } = state;
  return [...events].sort((a, b) => {
    let va = a[sortCol], vb = b[sortCol];
    if (typeof va === 'string') return sortDir === 'asc' ? va.localeCompare(vb) : vb.localeCompare(va);
    return sortDir === 'asc' ? va - vb : vb - va;
  });
}

function renderAlertTable() {
  const { filtered, filterType } = state;
  const toShow  = filterType === 'all' ? filtered : filtered.filter(e => e.predicted === filterType);
  const sorted  = sortEvents(toShow);
  const display = sorted.slice(0, 150);   // show top 150 in table

  el.alertCount.textContent = `${toShow.length.toLocaleString()} events`;

  el.alertTbody.innerHTML = display.map(ev => {
    const ts = ev.timestamp ? ev.timestamp.split('T')[1]?.slice(0, 8) ?? ev.timestamp : '—';
    const review = REVIEW_LABELS[ev.assessment_reason];
    const badge = getThreatBadgeHtml(ev.predicted);
    const finding = review ? badge + ' <span class="stat-sub">' + escapeHtml(review) + '</span>' : badge;
    return `<tr>
      <td style="color:#64748b;">${ts}</td>
      <td>${finding}</td>
      <td>${review ? '—' : getConfBar(ev.confidence ?? 0)}</td>
      <td>${review ? '—' : getSeverityPips(ev.severity ?? 0)}</td>
    </tr>`;
  }).join('');

  // Update sort arrow indicators
  $$('th.sortable').forEach(th => {
    const arrow = th.querySelector('.sort-arrow');
    if (th.dataset.col === state.sortCol) {
      arrow.className = `sort-arrow sort-arrow--${state.sortDir}`;
    } else {
      arrow.className = 'sort-arrow';
    }
  });
}

// ─── 12. Render: Narrative ────────────────────────────────────

function renderNarrative(text) {
  el.narrativeText.textContent = text || '— No narrative available —';
}

// ─── 13. Master render ───────────────────────────────────────

function renderAll(data) {
  state.data      = data;
  state.allEvents = data.events || [];
  state.filtered  = state.allEvents.filter(e => e.predicted !== 'Benign');

  renderSourceBadge(data);
  renderStats(data);
  renderPcapBar(data.pcap_info);
  renderDpiPanel(data.pcap_info);
  renderKillChain(data.kill_chain || {});
  renderAllCharts(data);
  renderAlertTable();
  renderNarrative(data.narrative);
  if (el.aiOutput) {
    renderAiEmptyState('Security evidence is available. Start an investigation to receive an explained assessment of the current findings.');
  }
}

// ─── 14. Upload flow ─────────────────────────────────────────

function openUpload() {
  el.uploadOverlay.classList.add('is-open');
  el.uploadOverlay.setAttribute('aria-hidden', 'false');
  el.uploadDropzone.hidden   = false;
  el.uploadProgress.hidden   = true;
  el.progressBar.style.width = '0';
}

function closeUpload() {
  el.uploadOverlay.classList.remove('is-open');
  el.uploadOverlay.setAttribute('aria-hidden', 'true');
}

function showProgress(label, pct) {
  el.uploadDropzone.hidden   = true;
  el.uploadProgress.hidden   = false;
  el.progressLabel.textContent = label;
  el.progressBar.style.width   = `${pct}%`;
}

function setAnalysisBusy(busy) {
  state.analysisBusy = busy;
  [el.btnUpload, el.modelMode].forEach(control => {
    control.disabled = busy;
  });
}

function showAnalysisError(message = '') {
  el.analysisError.textContent = message;
  el.analysisError.hidden = !message;
}

async function handleFileUpload(file) {
  if (!file || state.analysisBusy) return;

  const isPcap  = /\.(pcap|pcapng|cap)$/i.test(file.name);
  const sizeMB  = (file.size / 1024 / 1024).toFixed(1);
  const form = new FormData();
  form.append('file', file);
  setAnalysisBusy(true);
  showAnalysisError();

  showProgress(`Reading ${file.name} (${sizeMB} MB)…`, 15);

  try {
    showProgress(isPcap ? 'Reconstructing network flows…' : 'Parsing CSV…', 35);
    await new Promise(r => setTimeout(r, 200));

    showProgress('Running ' + MODEL_LABELS[el.modelMode.value] + '…', 65);
    const data = await requestAnalysis(isPcap ? API.analyzePcap : API.analyzeCsv, { method: 'POST', body: form });

    showProgress('Building kill chain…', 90);
    await new Promise(r => setTimeout(r, 150));

    closeUpload();
    renderAll(data);
  } catch (err) {
    closeUpload();
    showAnalysisError(err.message);
  } finally {
    el.fileInput.value = '';
    setAnalysisBusy(false);
  }
}

// ─── 15. Export functions ────────────────────────────────────

function exportCSV() {
  if (!state.filtered.length) return;

  const cols = ['timestamp', 'predicted', 'confidence', 'severity', 'candidate', 'model_score', 'assessment_reason'];
  const rows = [cols.join(',')];
  state.filtered.forEach(ev => {
    rows.push(cols.map(c => JSON.stringify(ev[c] ?? '')).join(','));
  });

  const blob = new Blob([rows.join('\n')], { type: 'text/csv' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href     = url;
  a.download = `fedforensic_events_${new Date().toISOString().slice(0,10)}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

function exportPDF() {
  if (!state.data) return;

  const { threat_level, total_flows, attack_count, stages_detected, avg_confidence, kill_chain } = state.data;
  const { evidence_sha256, filename, model_mode } = state.data;
  const modelLabel = MODEL_LABELS[model_mode] || 'Unavailable';
  const ts = new Date().toLocaleString();
  const reportLogoUrl = new URL('assets/fedforensic-logo.png', window.location.href).href;

  const content = `
    <html>
    <head>
      <meta charset="UTF-8"/>
      <title>FedForensic Incident Report</title>
      <style>
        body { font-family: 'Arial', sans-serif; margin: 32px; color: #111; font-size: 13px; }
        .report-header { display: flex; align-items: center; gap: 14px; border-bottom: 2px solid #2563eb; padding-bottom: 9px; margin-bottom: 6px; }
        .report-logo { display: block; width: 190px; height: auto; max-height: 48px; object-fit: contain; object-position: left center; }
        .report-title { color: #111827; font-size: 20px; font-weight: 700; white-space: nowrap; }
        h2   { font-size: 14px; color: #374151; margin-top: 24px; margin-bottom: 8px; }
        .meta { color: #6b7280; font-size: 11px; margin-bottom: 20px; }
        .badge { display: inline-block; padding: 3px 10px; border-radius: 4px; font-weight: 700; font-size: 13px; }
        .CRITICAL { background: #fee2e2; color: #b91c1c; }
        .HIGH     { background: #ffedd5; color: #c2410c; }
        .MEDIUM   { background: #fef3c7; color: #b45309; }
        .LOW      { background: #d1fae5; color: #065f46; }
        table  { width: 100%; border-collapse: collapse; margin-top: 10px; }
        th,td  { padding: 8px 12px; text-align: left; border-bottom: 1px solid #e5e7eb; font-size: 12px; }
        th     { background: #f9fafb; font-weight: 600; color: #374151; }
        .stats { display: flex; gap: 20px; flex-wrap: wrap; margin: 14px 0; }
        .stat  { background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 6px; padding: 10px 16px; min-width: 110px; }
        .stat-n { font-size: 20px; font-weight: 700; margin: 4px 0 2px; }
        .stat-l { font-size: 10px; text-transform: uppercase; letter-spacing: 0.5px; color: #6b7280; }
        pre   { background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 6px; padding: 14px; font-size: 11px; line-height: 1.7; color: #14532d; overflow-wrap: break-word; white-space: pre-wrap; }
        footer { margin-top: 32px; border-top: 1px solid #e5e7eb; padding-top: 10px; color: #9ca3af; font-size: 10px; }
      </style>
    </head>
    <body>
      <header class="report-header">
        <img class="report-logo" src="${reportLogoUrl}" alt="FedForensic" />
        <span class="report-title">Incident Report</span>
      </header>
      <p class="meta">Generated: ${ts}</p>
      <p>Model Mode: ${escapeHtml(modelLabel)}<br/>
        Evidence File: ${escapeHtml(filename || 'Unavailable')}<br/>
        Evidence SHA-256: <code>${escapeHtml(evidence_sha256 || 'Unavailable')}</code></p>

      <p>Threat Level: <span class="badge ${threat_level}">${threat_level}</span></p>

      <div class="stats">
        <div class="stat"><div class="stat-l">Total Flows</div><div class="stat-n">${total_flows.toLocaleString()}</div></div>
        <div class="stat"><div class="stat-l">Model Alerts</div><div class="stat-n">${attack_count.toLocaleString()}</div></div>
        <div class="stat"><div class="stat-l">Inconclusive</div><div class="stat-n">${(state.data.inconclusive_count || 0).toLocaleString()}</div></div>
        <div class="stat"><div class="stat-l">Chain Stages</div><div class="stat-n">${stages_detected} / 6</div></div>
        <div class="stat"><div class="stat-l">Avg Confidence</div><div class="stat-n">${attack_count ? (avg_confidence * 100).toFixed(1) + '%' : '—'}</div></div>
      </div>

      <h2>Kill Chain Breakdown</h2>
      <table>
        <thead><tr><th>Stage</th><th>Threat</th><th>Events</th><th>Confidence</th><th>Severity</th></tr></thead>
        <tbody>
          ${Object.entries(kill_chain).map(([cat, info]) =>
            `<tr>
              <td>S${info.stage}</td>
              <td>${info.icon} ${cat}</td>
              <td>${info.count.toLocaleString()}</td>
              <td>${(info.confidence * 100).toFixed(1)}%</td>
              <td>${'█'.repeat(info.severity)}${'░'.repeat(10 - info.severity)} ${info.severity}/10</td>
            </tr>`
          ).join('')}
        </tbody>
      </table>

      <h2>Incident Narrative</h2>
      <pre>${state.data.narrative || '—'}</pre>

      <footer>FedForensic · CIC-IoT 2023 · Lockheed Martin Kill Chain</footer>
    </body>
    </html>
  `;

  const win = window.open('', '_blank');
  if (!win) { alert('Allow pop-ups to export the PDF report.'); return; }
  win.document.write(content);
  win.document.close();
  win.focus();
  setTimeout(() => { win.print(); }, 600);
}

// ─── 16. Event wiring ────────────────────────────────────────

function wireEvents() {
  // Upload modal
  el.btnUpload.addEventListener('click', openUpload);
  el.uploadClose.addEventListener('click', closeUpload);
  el.uploadOverlay.addEventListener('click', e => { if (e.target === el.uploadOverlay) closeUpload(); });

  // File input
  el.fileInput.addEventListener('change', e => handleFileUpload(e.target.files[0]));

  // Drag and drop
  el.uploadDropzone.addEventListener('dragover', e => {
    e.preventDefault();
    el.uploadDropzone.classList.add('is-dragging');
  });
  el.uploadDropzone.addEventListener('dragleave', () => {
    el.uploadDropzone.classList.remove('is-dragging');
  });
  el.uploadDropzone.addEventListener('drop', e => {
    e.preventDefault();
    el.uploadDropzone.classList.remove('is-dragging');
    const file = e.dataTransfer?.files[0];
    if (file) handleFileUpload(file);
  });

  // Alert filter
  el.alertFilter.addEventListener('change', () => {
    state.filterType = el.alertFilter.value;
    renderAlertTable();
  });

  // Sort columns
  $$('th.sortable').forEach(th => {
    th.addEventListener('click', () => {
      const col = th.dataset.col;
      if (state.sortCol === col) {
        state.sortDir = state.sortDir === 'desc' ? 'asc' : 'desc';
      } else {
        state.sortCol = col;
        state.sortDir = 'desc';
      }
      renderAlertTable();
    });
  });

  // Nav links — smooth scroll to section
  $$('.nav-item').forEach(link => {
    link.addEventListener('click', e => {
      $$('.nav-item').forEach(l => { l.classList.remove('nav-item--active'); l.removeAttribute('aria-current'); });
      link.classList.add('nav-item--active');
      link.setAttribute('aria-current', 'location');
    });
  });

  // Export buttons
  el.btnExportCSV.addEventListener('click', exportCSV);
  el.btnExportPDF.addEventListener('click', exportPDF);

  // Ollama AI explainer buttons
  el.btnAiStatus.addEventListener('click', refreshOllamaStatus);
  if (el.btnAiExplain) {
    el.btnAiExplain.addEventListener('click', () => explainWithOllama(null));
  }
  if (el.btnAiExplainShortcut) {
    el.btnAiExplainShortcut.addEventListener('click', () => explainWithOllama(null));
  }
  if (el.btnAiMitigate) {
    el.btnAiMitigate.addEventListener('click', () =>
      explainWithOllama('Give concrete prioritized firewall rules, MQTT/CoAP ACLs, and host isolation steps for this attack.')
    );
  }
  if (el.btnAiDpi) {
    el.btnAiDpi.addEventListener('click', () =>
      explainWithOllama('Explain the Deep Packet Inspection (DPI), IoT protocol risks, and Kill Chain progression observed.')
    );
  }
  if (el.btnAiAsk) {
    el.btnAiAsk.addEventListener('click', () => {
      const q = el.aiQuestionInput?.value?.trim();
      explainWithOllama(q || null);
    });
  }
  if (el.aiQuestionInput) {
    el.aiQuestionInput.addEventListener('keydown', e => {
      if (e.key === 'Enter') {
        e.preventDefault();
        const q = el.aiQuestionInput.value.trim();
        explainWithOllama(q || null);
      }
    });
  }
  if (el.btnFedSimulate) {
    el.btnFedSimulate.addEventListener('click', runFederatedSimulation);
  }

  // Keyboard escape closes modal
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') closeUpload();
  });
}

// ─── 17. Init ────────────────────────────────────────────────

function init() {
  wireEvents();

  // Check model health, Ollama status & Federated metrics in background
  checkHealth().then(health => {
    renderModelHealth(health);
    if (!health) showAnalysisError('FedForensic API unavailable. Start the server and refresh.');
    else if (!Array.isArray(health.calibrated_models)) {
      showAnalysisError('An older FedForensic server is running. Stop it and restart the dashboard server.');
    }
  });
  refreshOllamaStatus();
  loadFederatedSection();
}

document.addEventListener('DOMContentLoaded', init);
