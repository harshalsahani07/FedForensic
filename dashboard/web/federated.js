'use strict';

const $ = selector => document.querySelector(selector);
const fedEls = {
  epsilon: $('#fedEpsilonSelect'),
  run: $('#btnFedSimulate'),
  status: $('#fedPageStatus'),
  metrics: $('#fedMetricsGrid'),
  nodes: $('#fedNodesTbody'),
  classes: $('#fedClassTbody'),
  plotWrap: $('#fedPlotWrap'),
  plot: $('#fedPlotImg'),
};

const percent = value => `${((value || 0) * 100).toFixed(2)}%`;
const number = value => (value || 0).toLocaleString();

function renderFederated(data) {
  const cfg = data.config || {};
  const central = data.centralized || {};
  const federated = data.federated || {};
  const tradeoff = data.privacy_accuracy_tradeoff || {};
  const audit = data.http_audit?.privacy_audit;
  const dataset = data.dataset === 'synthetic_demo' ? 'Synthetic demo' : 'CIC-IoT 2023';
  const gain = tradeoff.federation_gain_pct ?? 0;

  fedEls.status.textContent = audit
    ? `${dataset} · Recorded HTTP benchmark · ${cfg.n_clients || 5} edge nodes · ${cfg.n_rounds || 3} rounds`
    : `${dataset} · ${cfg.n_clients || 5} edge nodes · ${cfg.n_rounds || 3} rounds · DP ε=${cfg.epsilon ?? 2.0}`;

  fedEls.metrics.innerHTML = `
    <div class="fed-stat"><span class="stat-label">Avg Isolated Node</span><span class="fed-stat-val" style="color:#b7791f">${percent(tradeoff.avg_local_acc)}</span></div>
    <div class="fed-stat"><span class="stat-label">Federated Global</span><span class="fed-stat-val" style="color:#16794d">${percent(federated.accuracy)}</span></div>
    <div class="fed-stat"><span class="stat-label">Gain vs Solo Node</span><span class="fed-stat-val" style="color:#2563a8">${gain >= 0 ? '+' : ''}${gain.toFixed(2)}%</span></div>
    <div class="fed-stat"><span class="stat-label">Privacy Cost (ε=${cfg.epsilon ?? 2.0})</span><span class="fed-stat-val" style="color:#6d4aa5">${(tradeoff.privacy_cost_pct || 0).toFixed(2)}%</span></div>`;

  const nodes = data.local_nodes || [];
  fedEls.nodes.innerHTML = nodes.map(node => `
    <tr><td>Node ${node.node_id} · ${node.name}</td><td>${number(node.n_rows)}</td><td>${(node.unseen_classes || []).join(', ') || 'None'}</td><td style="color:#b7791f">${percent(node.local_only_accuracy)}</td></tr>`).join('') +
    `<tr class="fed-global-row"><td><strong>Global Federated Model</strong></td><td><strong>0 shared</strong></td><td><strong>None (All 7)</strong></td><td style="color:#16794d"><strong>${percent(federated.accuracy)}</strong></td></tr>`;

  const centralByClass = central.per_class || {};
  const federatedByClass = federated.per_class || {};
  const classRows = Object.keys(centralByClass).map(name => {
    const centralized = centralByClass[name] ?? 0;
    const distributed = federatedByClass[name] ?? 0;
    const delta = distributed - centralized;
    const color = delta >= -0.04 ? '#16794d' : '#b7791f';
    return `<tr><td>${name}</td><td>${centralized.toFixed(4)}</td><td>${distributed.toFixed(4)}</td><td style="color:${color}">${delta >= 0 ? '+' : ''}${delta.toFixed(4)}</td></tr>`;
  }).join('');
  const rounds = (data.round_history || []).map(round =>
    `<tr><td>Round ${round.round}</td><td>—</td><td>Acc ${round.accuracy.toFixed(4)}</td><td>${round.total_trees} trees</td></tr>`
  ).join('');
  fedEls.classes.innerHTML = classRows + rounds;

  fedEls.plotWrap.hidden = !data.plot_url;
  if (data.plot_url) fedEls.plot.src = data.plot_url;
}

async function loadFederated(data) {
  try {
    const result = data || await fetch('/api/federated').then(response => {
      if (!response.ok) throw new Error('Federated metrics are unavailable.');
      return response.json();
    });
    renderFederated(result);
  } catch (error) {
    fedEls.status.textContent = error.message;
  }
}

fedEls.run.addEventListener('click', async () => {
  const original = fedEls.run.textContent;
  const epsilon = Number(fedEls.epsilon.value);
  fedEls.run.disabled = true;
  fedEls.run.textContent = `Running DP ε=${epsilon}…`;
  fedEls.status.textContent = 'Training federated model…';
  try {
    const response = await fetch('/api/federated/simulate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ epsilon }),
    });
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      throw new Error(typeof body?.detail === 'string' ? body.detail : `Simulation failed (HTTP ${response.status})`);
    }
    await loadFederated(await response.json());
  } catch (error) {
    fedEls.status.textContent = error.message;
  } finally {
    fedEls.run.disabled = false;
    fedEls.run.textContent = original;
  }
});

loadFederated();
