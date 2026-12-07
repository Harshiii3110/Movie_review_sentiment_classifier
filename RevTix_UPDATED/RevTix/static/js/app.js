(() => {
  const $ = (id) => document.getElementById(id);
  const reviewInput = $('reviewInput');
  const modelSelect = $('modelSelect');
  const analyseBtn = $('analyseBtn');
  const compareBtn = $('compareBtn');
  const clearBtn = $('clearBtn');
  let activeController = null;
  let requestVersion = 0;

  const setHidden = (id, hidden) => { $(id).hidden = hidden; };
  const safeText = (id, value) => { $(id).textContent = value; };
  const format = (n) => Number(n).toFixed(2) + '%';

  function resetResult() {
    setHidden('emptyState', false); setHidden('loadingState', true);
    setHidden('singleResult', true); setHidden('compareResult', true);
  }
  function invalidateRequest() {
    requestVersion += 1;
    if (activeController) activeController.abort();
    activeController = null;
    analyseBtn.disabled = false; compareBtn.disabled = false;
    setHidden('loadingState', true);
  }
  function updateCounts() {
    const value = reviewInput.value;
    safeText('charCount', `${value.length.toLocaleString()} / 10,000 characters`);
    safeText('wordCount', `${value.trim() ? value.trim().split(/\s+/).length : 0} words`);
  }
  function showError(message) {
    setHidden('loadingState', true);
    safeText('errorBox', message); setHidden('errorBox', false);
    if ($('singleResult').hidden && $('compareResult').hidden) setHidden('emptyState', false);
  }
  function setBusy(busy) {
    analyseBtn.disabled = busy; compareBtn.disabled = busy;
    setHidden('emptyState', !busy); setHidden('singleResult', true);
    setHidden('compareResult', true); setHidden('loadingState', busy);
    setHidden('errorBox', true);
  }
  async function postJSON(url, body, version) {
    activeController = new AbortController();
    const response = await fetch(url, {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body), signal: activeController.signal
    });
    const data = await response.json().catch(() => ({}));
    if (version !== requestVersion) return null;
    if (!response.ok || !data.ok) throw new Error(data.error || 'Unable to complete this request.');
    return data;
  }
  function renderSingle(data) {
    setHidden('emptyState', true); setHidden('loadingState', true);
    setHidden('compareResult', true); setHidden('singleResult', false);
    const negative = data.sentiment === 'Negative';
    const badge = $('sentimentBadge');
    badge.textContent = data.sentiment.toUpperCase();
    badge.className = `sentiment-badge ${negative ? 'negative' : 'positive'}`;
    safeText('confidenceValue', format(data.confidence));
    const bar = $('confidenceBar'); bar.style.width = `${data.confidence}%`;
    bar.className = `progress-fill ${negative ? 'negative' : ''}`;
    $('confidenceTrack').setAttribute('aria-valuenow', String(data.confidence));
    safeText('resultMeta', `${data.model} · ${data.word_count.toLocaleString()} words · ${data.review_length.toLocaleString()} characters`);
    safeText('negativeProb', format(data.probabilities.negative));
    safeText('positiveProb', format(data.probabilities.positive));
    renderInsights($('cleanedReview'), data.insights || []);
    safeText('confidenceNote', data.confidence_note);
  }
  function renderCompare(data) {
    setHidden('emptyState', true); setHidden('loadingState', true);
    setHidden('singleResult', true); setHidden('compareResult', false);
    const container = $('compareCards'); container.replaceChildren();
    data.results.forEach((result) => {
      const card = document.createElement('article'); card.className = 'compare-card';
      const name = document.createElement('h3'); name.textContent = result.model;
      const badge = document.createElement('span');
      badge.className = `sentiment-badge ${result.sentiment.toLowerCase()}`;
      badge.textContent = result.sentiment.toUpperCase();
      const probability = document.createElement('p'); probability.className = 'compare-probability';
      probability.textContent = `${format(result.confidence)} predicted-class probability`;
      const split = document.createElement('p'); split.className = 'compare-split';
      split.textContent = `Negative ${format(result.probabilities.negative)} · Positive ${format(result.probabilities.positive)}`;
      card.append(name, badge, probability, split); container.append(card);
    });
    const agree = data.results[0].sentiment === data.results[1].sentiment;
    safeText('agreementNote', agree
      ? `Both models agree on ${data.results[0].sentiment.toLowerCase()} sentiment for this review.`
      : 'The models disagree on this review. Review both outputs before drawing a conclusion.');
    const insightRoot = $('compareCleaned'); insightRoot.replaceChildren();
    data.results.forEach((result) => {
      const section = document.createElement('section'); section.className = 'compare-insight-model';
      const heading = document.createElement('h4'); heading.textContent = result.model;
      const list = document.createElement('div'); list.className = 'insight-list';
      renderInsights(list, result.insights || []); section.append(heading, list); insightRoot.append(section);
    });
  }
  function renderInsights(container, insights) {
    container.replaceChildren();
    if (!insights.length) {
      const note = document.createElement('p'); note.className = 'no-insights';
      note.textContent = 'No strong in-vocabulary feature signals were found for this review.';
      container.append(note); return;
    }
    insights.forEach((item) => {
      const line = document.createElement('div'); line.className = `insight-line ${item.sentiment.toLowerCase()}`;
      const marker = document.createElement('span'); marker.className = 'insight-marker'; marker.setAttribute('aria-hidden', 'true');
      const phrase = document.createElement('span'); phrase.className = 'insight-phrase'; phrase.textContent = item.phrase;
      const polarity = document.createElement('span'); polarity.className = 'insight-polarity'; polarity.textContent = item.sentiment;
      line.append(marker, phrase, polarity); container.append(line);
    });
  }

  async function run(mode) {
    const review = reviewInput.value;
    if (!review.trim()) { showError('Please enter a movie review before analysing.'); reviewInput.focus(); return; }
    if (review.length > 10000) { showError('Please keep the review under 10,000 characters.'); return; }
    invalidateRequest();
    const version = requestVersion;
    setBusy(true);
    try {
      const url = mode === 'compare' ? '/api/compare' : '/api/predict';
      const body = mode === 'compare' ? {review} : {review, model: modelSelect.value};
      const data = await postJSON(url, body, version);
      if (!data || version !== requestVersion) return;
      if (mode === 'compare') renderCompare(data); else renderSingle(data);
    } catch (error) {
      if (error.name === 'AbortError' || version !== requestVersion) return;
      showError(error.message || 'Something went wrong. Please try again.');
    } finally {
      if (version === requestVersion) {
        activeController = null; analyseBtn.disabled = false; compareBtn.disabled = false;
      }
    }
  }

  reviewInput.addEventListener('input', () => {
    updateCounts(); invalidateRequest(); resetResult(); setHidden('errorBox', true);
  });
  modelSelect.addEventListener('change', () => {
    // A model switch never silently reuses or reruns the previous model's result.
    invalidateRequest(); resetResult(); setHidden('errorBox', true);
    safeText('selectionNote', `Selected: ${modelSelect.options[modelSelect.selectedIndex].text.split(' · ')[0]}. Press Analyse to run this model.`);
  });
  $('themeToggle').addEventListener('click', () => {
    const root = document.documentElement;
    const next = root.dataset.theme === 'dark' ? 'light' : 'dark';
    root.dataset.theme = next;
    try { localStorage.setItem('revtix-theme', next); } catch (_) {}
    $('themeIcon').textContent = next === 'dark' ? '☀' : '☾';
    $('themeToggle').setAttribute('aria-label', `Switch to ${next === 'dark' ? 'light' : 'dark'} mode`);
    $('themeToggle').querySelector('.theme-label').textContent = `${next === 'dark' ? 'Light' : 'Dark'} mode`;
  });
  try {
    const saved = localStorage.getItem('revtix-theme');
    if (saved === 'dark') $('themeToggle').click();
  } catch (_) {}
  const exampleReviews = {
    rave: [
      'A stunning film with brilliant performances, a gripping story, beautiful cinematography, and an unforgettable ending. I loved every minute.',
      'Absolutely wonderful from beginning to end. The cast is outstanding, the soundtrack is gorgeous, and the story stayed with me for days.',
      'A masterpiece of emotional storytelling. Every scene feels meaningful, the direction is excellent, and the final act is genuinely moving.',
      'One of the best films I have seen in years: clever writing, fantastic acting, and a perfectly satisfying conclusion.'
    ],
    harsh: [
      'A dull, exhausting mess with wooden acting, a painfully predictable plot, and jokes that never land. I regretted watching it.',
      'Terrible pacing, forgettable characters, weak dialogue, and an ending that makes no sense. A complete disappointment.',
      'The film is boring and poorly written. The performances feel lifeless, the effects look cheap, and nothing works.',
      'An irritating waste of time: shallow characters, awful editing, and a story so tedious I struggled to finish it.'
    ],
    tricky: [
      'It was not bad, and a few scenes were quite good, but the story never became truly engaging.',
      'I expected to dislike it, but it was surprisingly enjoyable; still, the ending was not very satisfying.',
      'Not the worst film I have watched, though it is hardly brilliant. The acting was good but the plot was weak.',
      'The movie is not terrible, just uneven: some genuinely funny moments mixed with long, disappointing scenes.'
    ]
  };
  const lastExample = new Map();
  document.querySelectorAll('[data-example]').forEach((button) => button.addEventListener('click', () => {
    const kind = button.dataset.example;
    const options = exampleReviews[kind] || [];
    if (!options.length) return;
    const previous = lastExample.get(kind);
    const choices = options.map((_, index) => index).filter((index) => index !== previous);
    const next = choices[Math.floor(Math.random() * choices.length)];
    lastExample.set(kind, next);
    reviewInput.value = options[next]; updateCounts(); invalidateRequest(); resetResult();
    setHidden('errorBox', true); reviewInput.focus();
  }));
  analyseBtn.addEventListener('click', () => run('single'));
  compareBtn.addEventListener('click', () => run('compare'));
  clearBtn.addEventListener('click', () => {
    invalidateRequest(); reviewInput.value = ''; updateCounts(); resetResult(); setHidden('errorBox', true); reviewInput.focus();
  });
  reviewInput.addEventListener('keydown', (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') run('single');
  });
  updateCounts(); resetResult();
})();
