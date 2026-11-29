const tabs = [...document.querySelectorAll('[data-tab]')];
const forms = [...document.querySelectorAll('[data-form]')];
const resultRoot = document.getElementById('result-content');
const clearButton = document.getElementById('clear-results');
const fileInput = document.getElementById('file-input');
const fileKind = document.getElementById('file-kind');
const dropZone = document.getElementById('drop-zone');
const fileName = document.getElementById('file-name');

function node(tag, className = '', value = '') {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (value !== '') element.textContent = value;
  return element;
}

function selectTab(name, focus = false) {
  tabs.forEach((tab) => {
    const selected = tab.dataset.tab === name;
    tab.classList.toggle('active', selected);
    tab.setAttribute('aria-selected', String(selected));
    tab.tabIndex = selected ? 0 : -1;
    if (selected && focus) tab.focus();
  });
  forms.forEach((form) => { form.hidden = form.dataset.form !== name; });
}

tabs.forEach((tab, index) => {
  tab.addEventListener('click', () => selectTab(tab.dataset.tab));
  tab.addEventListener('keydown', (event) => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    let next = index;
    if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
    if (event.key === 'ArrowLeft') next = (index - 1 + tabs.length) % tabs.length;
    if (event.key === 'Home') next = 0;
    if (event.key === 'End') next = tabs.length - 1;
    selectTab(tabs[next].dataset.tab, true);
  });
});

const accepts = {
  image: '.png,.jpg,.jpeg', eml: '.eml', apk: '.apk', repo_zip: '.zip', file: '',
};
fileKind.addEventListener('change', () => {
  fileInput.accept = accepts[fileKind.value];
  fileInput.value = '';
  fileName.textContent = 'Your upload is removed from the staging area after analysis.';
});
fileInput.addEventListener('change', () => {
  fileName.textContent = fileInput.files[0]?.name || 'Your upload is removed from the staging area after analysis.';
});
['dragenter', 'dragover'].forEach((name) => dropZone.addEventListener(name, (event) => {
  event.preventDefault();
  dropZone.classList.add('dragging');
}));
['dragleave', 'drop'].forEach((name) => dropZone.addEventListener(name, (event) => {
  event.preventDefault();
  dropZone.classList.remove('dragging');
}));
dropZone.addEventListener('drop', (event) => {
  if (event.dataTransfer.files.length) {
    fileInput.files = event.dataTransfer.files;
    fileName.textContent = fileInput.files[0].name;
  }
});

async function updateHealth() {
  try {
    const response = await fetch('/api/health', { cache: 'no-store' });
    const body = await response.json();
    let ready = 0;
    for (const service of ['message', 'url', 'scanner']) {
      const element = document.getElementById(`status-${service}`);
      const online = body.services?.[service] === true;
      element.classList.toggle('online', online);
      element.classList.toggle('offline', !online);
      element.setAttribute('aria-label', online ? 'Online' : 'Unavailable');
      if (online) ready += 1;
    }
    document.getElementById('overall-status').textContent = `${ready} / 3 ONLINE`;
  } catch {
    document.getElementById('overall-status').textContent = 'STATUS UNAVAILABLE';
    for (const service of ['message', 'url', 'scanner']) {
      const element = document.getElementById(`status-${service}`);
      element.classList.add('offline');
      element.setAttribute('aria-label', 'Unavailable');
    }
  }
}
updateHealth();
setInterval(updateHealth, 30000);

function showLoading(label) {
  resultRoot.className = 'results-loading';
  resultRoot.replaceChildren();
  const spinner = node('span', 'spinner');
  spinner.setAttribute('aria-hidden', 'true');
  resultRoot.append(spinner, node('strong', '', label),
    node('p', '', 'ThreatLens is processing the input. File and repository checks may take a few minutes.'));
  clearButton.hidden = true;
  document.getElementById('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function showError(message) {
  resultRoot.className = 'result-stack';
  const card = node('article', 'result-card result-error');
  const heading = node('h3', '', 'Analysis could not complete');
  const paragraph = node('p', '', message || 'Please check the input and try again.');
  card.append(heading, paragraph);
  resultRoot.replaceChildren(card);
  clearButton.hidden = false;
}

function makeCard(kicker, title, status, details = '') {
  const card = node('article', 'result-card');
  const head = node('div', 'result-head');
  const label = node('div');
  label.append(node('span', 'result-kicker', kicker), node('h3', '', title));
  if (details) label.append(node('p', 'result-meta', details));
  const badge = node('span', `verdict ${status === 'suspicious' ? 'suspicious' : status === 'partial' ? 'partial' : status === 'error' ? 'error' : ''}`, status.replaceAll('_', ' '));
  head.append(label, badge);
  card.append(head);
  return card;
}

function addWarnings(card, warnings) {
  if (!Array.isArray(warnings) || !warnings.length) return;
  card.append(node('h4', 'subheading', 'LIMITATIONS & WARNINGS'));
  const list = node('ul', 'warning-list');
  warnings.forEach((warning) => list.append(node('li', '', String(warning))));
  card.append(list);
}

function addScore(card, score) {
  if (!score) {
    card.append(node('p', 'result-note', 'No model score was available for this input. Review any extracted links or warnings below.'));
    return;
  }
  const row = node('div', 'metric-row');
  const probability = node('div', 'metric-box');
  probability.append(node('span', '', 'Risk signal'), node('strong', '', `${Math.round(score.score * 1000) / 10}%`));
  const threshold = node('div', 'metric-box');
  threshold.append(node('span', '', 'Model threshold'), node('strong', '', `${Math.round(score.threshold * 1000) / 10}%`));
  row.append(probability, threshold);
  const track = node('div', 'score-track');
  const fill = node('div', `score-fill ${score.label === 'suspicious' ? 'suspicious' : ''}`);
  fill.style.width = `${Math.max(0, Math.min(100, score.score * 100))}%`;
  track.append(fill);
  card.append(row, track, node('p', 'result-note', `Model ${score.model_version}. This score is a screening signal, not a safety guarantee.`));
}

function addExplanation(card, explanation) {
  if (!explanation?.summary) return;
  const section = node('section', 'explanation-panel');
  section.append(node('h4', 'subheading', 'WHAT THIS RESULT MEANS'),
    node('p', 'explanation-summary', explanation.summary));
  if (Array.isArray(explanation.details) && explanation.details.length) {
    const list = node('ul', 'explanation-list');
    explanation.details.forEach((detail) => {
      const item = node('li');
      item.append(node('strong', '', `${detail.finding_id} · `),
        node('span', '', `${detail.reason} ${detail.action}`));
      list.append(item);
    });
    section.append(list);
  }
  section.append(node('p', 'result-note', explanation.note || 'Review the underlying evidence.'));
  section.append(node('p', 'explanation-mode', explanation.mode === 'local_llm'
    ? `Overview written by local ${explanation.model}; finding descriptions follow checked rules.`
    : 'Explanation based on the recorded model and scanner evidence.'));
  card.append(section);
}

function addFindings(card, findings) {
  if (!Array.isArray(findings) || !findings.length) return;
  card.append(node('h4', 'subheading', `FINDINGS · ${findings.length}`));
  findings.slice(0, 30).forEach((finding) => {
    const row = node('div', 'finding-row');
    row.append(node('span', 'finding-severity', finding.severity || 'unknown'),
      node('strong', '', finding.title || 'Finding'));
    if (finding.evidence?.value) row.append(node('small', '', finding.evidence.value));
    card.append(row);
  });
  if (findings.length > 30) card.append(node('p', 'result-note', `${findings.length - 30} additional findings are not shown in this view.`));
}

function renderServiceError(response, title) {
  const card = makeCard('SERVICE RESPONSE', title, 'error');
  card.append(node('p', 'result-note', response?.error?.message || 'The service could not process this input.'));
  addWarnings(card, response?.warnings);
  return card;
}

function renderMessage(body) {
  const response = body.message;
  if (response?.status === 'error') return [renderServiceError(response, 'Message analysis')];
  const score = response?.result?.message_score;
  const card = makeCard('MESSAGE INTELLIGENCE', 'Message analysis',
    response?.status === 'partial' ? 'partial' : score?.label || 'ok',
    response?.duration_ms != null ? `${response.duration_ms} ms · ${score?.model_version || 'Extraction only'}` : '');
  addScore(card, score);
  addExplanation(card, body.explanation);
  const extracted = response?.result?.extracted_text;
  if (extracted && extracted.length && extracted.length < 500) {
    card.append(node('h4', 'subheading', 'TEXT REVIEWED'), node('p', 'result-note', extracted));
  }
  addFindings(card, response?.result?.findings);
  addWarnings(card, response?.warnings);
  const cards = [card];
  if (Array.isArray(body.links) && body.links.length) {
    const links = makeCard('LINK INTELLIGENCE', 'Links in this message', 'ok',
      `First ${body.links.length} extracted link${body.links.length === 1 ? '' : 's'} checked`);
    body.links.forEach((entry) => {
      const row = node('div', 'link-row');
      row.append(node('code', '', entry.url || 'Unknown URL'));
      const score = entry.analysis?.result;
      const label = entry.analysis?.status === 'error' ? 'Unavailable' : score?.label === 'suspicious' ? 'Suspicious' : 'Low risk';
      row.append(node('span', label === 'Suspicious' ? 'suspicious' : 'low-risk', label));
      links.append(row);
    });
    cards.push(links);
  }
  return cards;
}

function renderUrl(body) {
  const response = body.url;
  if (response?.status === 'error') return [renderServiceError(response, 'URL analysis')];
  const score = response?.result;
  const card = makeCard('LINK CLASSIFICATION', 'URL analysis', score?.label || response?.status || 'ok',
    response?.duration_ms != null ? `${response.duration_ms} ms · ${score?.model_version || 'URL model'}` : '');
  addScore(card, score);
  addExplanation(card, body.explanation);
  addFindings(card, score?.findings);
  addWarnings(card, response?.warnings);
  return [card];
}

const toolNames = { mobsf: 'MobSF · Android static analysis', clamav: 'ClamAV · malware signatures',
  semgrep: 'Semgrep · source rules', gitleaks: 'Gitleaks · exposed secrets', osv_scanner: 'OSV-Scanner · dependencies' };

function renderScan(body) {
  const response = body.scan;
  if (response?.status === 'error') return [renderServiceError(response, 'Security scan')];
  const result = response?.result || {};
  const title = result.kind === 'apk' ? 'Android application scan' : result.kind === 'repo_zip' ? 'Repository scan' : 'File scan';
  const card = makeCard('SECURITY SCANNER', title, response?.status || 'ok',
    response?.duration_ms != null ? `${(response.duration_ms / 1000).toFixed(1)} s · ${result.findings?.length || 0} findings` : '');
  if (body.repository) {
    card.append(node('p', 'repo-provenance', `${body.repository.name} · commit ${body.repository.commit}`));
  }
  addExplanation(card, body.explanation);
  if (Array.isArray(result.checks)) {
    card.append(node('h4', 'subheading', 'CHECK COVERAGE'));
    result.checks.forEach((check) => {
      const row = node('div', 'check-row');
      row.append(node('strong', '', toolNames[check.tool] || check.tool), node('span', check.status, check.status));
      card.append(row);
      if (check.message) card.append(node('p', 'result-note', check.message));
    });
  }
  addFindings(card, result.findings);
  addWarnings(card, response?.warnings);
  return [card];
}

function showResults(body) {
  resultRoot.className = 'result-stack';
  const cards = body.kind === 'message' ? renderMessage(body) : body.kind === 'url' ? renderUrl(body) : renderScan(body);
  resultRoot.replaceChildren(...cards);
  clearButton.hidden = false;
  updateHealth();
}

async function postJson(path, data) {
  const response = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) });
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || 'The request failed.');
  return body;
}

const limits = { image: 10, eml: 2, apk: 100, repo_zip: 50, file: 25 };
forms.forEach((form) => form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!form.reportValidity()) return;
  const button = form.querySelector('button[type=submit]');
  let action;
  try {
    if (form.dataset.form === 'message') {
      const text = document.getElementById('message-text').value.trim();
      if (!text) throw new Error('Enter a message.');
      action = () => postJson('/api/message', { text });
    } else if (form.dataset.form === 'url') {
      action = () => postJson('/api/url', { url: document.getElementById('url-input').value.trim() });
    } else if (form.dataset.form === 'github') {
      action = () => postJson('/api/repository', { url: document.getElementById('github-input').value.trim() });
    } else {
      const file = fileInput.files[0];
      const kind = fileKind.value;
      if (!file) throw new Error('Choose a file first.');
      if (file.size > limits[kind] * 1024 * 1024) throw new Error(`This file exceeds the ${limits[kind]} MB limit.`);
      action = async () => {
        const response = await fetch(`/api/upload?kind=${kind}`, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: file });
        const body = await response.json();
        if (!response.ok) throw new Error(body.error || 'The upload failed.');
        return body;
      };
    }
    button.disabled = true;
    showLoading(form.dataset.form === 'github' ? 'Scanning the repository…' : form.dataset.form === 'file' ? 'Analyzing your file…' : 'Analyzing your input…');
    showResults(await action());
  } catch (error) {
    showError(error.message || 'The request failed.');
  } finally {
    button.disabled = false;
  }
}));

clearButton.addEventListener('click', () => {
  resultRoot.className = 'results-empty';
  resultRoot.replaceChildren();
  const art = node('div', 'empty-art');
  art.setAttribute('aria-hidden', 'true');
  art.append(node('span', '', '⌁'), node('i'), node('b'));
  resultRoot.append(art, node('h3', '', 'Clarity starts with one input.'),
    node('p', '', 'Choose a category above and run an analysis. The results will appear here.'));
  clearButton.hidden = true;
});
