'use strict';

/* ONIA written-problems viewer.
   Loads questions.jsonl at runtime.
   The pure helpers are exported under Node so the data path can be checked
   without a browser; all DOM work is guarded by `typeof document`. */

var EIXO_NAMES = {
  1: 'Letramento digital e pensamento computacional',
  2: 'Fundamentos da Inteligência Artificial',
  3: 'Dados: o combustível da IA',
  4: 'IA no cotidiano, aplicações e impacto social',
  5: 'Machine Learning clássico',
  6: 'Deep Learning e redes neurais',
  7: 'IA generativa, LLMs e engenharia de prompt',
  8: 'Ética, legislação e futuro do trabalho'
};

var QUIZ_KEY = 'onia-quiz-v1';

/* ---------- pure helpers ---------- */

function escapeHtml(value) {
  return String(value == null ? '' : value)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;').replace(/'/g, '&#39;');
}

function parseJSONL(text) {
  var records = [];
  var lines = String(text).split(/\r?\n/);
  for (var i = 0; i < lines.length; i++) {
    var line = lines[i].trim();
    if (!line) continue;
    records.push(JSON.parse(line));
  }
  return records;
}

function norm(value) {
  return value == null ? '' : String(value);
}

function filterRecords(records, filters) {
  filters = filters || {};
  var query = norm(filters.search).trim().toLowerCase();
  return records.filter(function (rec) {
    if (filters.eixo && String(rec.eixo) !== String(filters.eixo)) return false;
    if (filters.difficulty && norm(rec.difficulty) !== filters.difficulty) return false;
    if (query) {
      var hay = [
        rec.id, rec.prompt_md, (rec.tags || []).join(' '),
        (rec.choices || []).map(function (c) { return c.label + ' ' + c.text; }).join(' ')
      ].join(' ').toLowerCase();
      if (hay.indexOf(query) === -1) return false;
    }
    return true;
  });
}

function countBy(records, key) {
  var counts = {};
  records.forEach(function (rec) {
    var value = norm(typeof key === 'function' ? key(rec) : rec[key]);
    if (value === '') return;
    counts[value] = (counts[value] || 0) + 1;
  });
  return counts;
}

function uniqueValues(records, key) {
  var seen = {};
  records.forEach(function (rec) {
    var value = norm(rec[key]);
    if (value !== '') seen[value] = true;
  });
  return Object.keys(seen).sort();
}

function shuffle(array) {
  var out = array.slice();
  for (var i = out.length - 1; i > 0; i--) {
    var j = Math.floor(Math.random() * (i + 1));
    var tmp = out[i]; out[i] = out[j]; out[j] = tmp;
  }
  return out;
}

/* ---------- minimal markdown ---------- */

/* KaTeX when it loaded (vendored or CDN), plain delimited text otherwise. */
function renderMath(tex, displayMode) {
  if (typeof katex !== 'undefined' && katex && typeof katex.renderToString === 'function') {
    try {
      return katex.renderToString(tex, { displayMode: !!displayMode, throwOnError: false });
    } catch (e) { /* fall through to plain text */ }
  }
  var open = displayMode ? '$$' : '$';
  return '<span class="math">' + escapeHtml(open + tex + open) + '</span>';
}

function inline(text) {
  var stash = [];
  function keep(html) {
    stash.push(html);
    return '\u0000' + (stash.length - 1) + '\u0000';
  }
  var s = String(text == null ? '' : text);
  /* Code spans and math are pulled out before markdown so their contents stay literal. */
  s = s.replace(/`([^`]+)`/g, function (_, code) { return keep('<code>' + escapeHtml(code) + '</code>'); });
  s = s.replace(/\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$/g, function (_, display, single) {
    return keep(renderMath(display != null ? display : single, display != null));
  });
  s = escapeHtml(s);
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(^|[^*])\*([^*]+)\*/g, '$1<em>$2</em>');
  s = s.replace(/\u0000(\d+)\u0000/g, function (_, i) { return stash[+i]; });
  return s;
}

function renderTable(rows) {
  var cells = rows.map(function (row) {
    return row.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(function (c) { return c.trim(); });
  });
  if (cells.length >= 2 && cells[1].every(function (c) { return /^:?-+:?$/.test(c); })) cells.splice(1, 1);
  var head = cells.shift() || [];
  var html = '<table>';
  if (head.length) {
    html += '<thead><tr>' + head.map(function (c) { return '<th>' + inline(c) + '</th>'; }).join('') + '</tr></thead>';
  }
  html += '<tbody>' + cells.map(function (row) {
    return '<tr>' + row.map(function (c) { return '<td>' + inline(c) + '</td>'; }).join('') + '</tr>';
  }).join('') + '</tbody></table>';
  return html;
}

function mdToHtml(markdown) {
  var lines = String(markdown == null ? '' : markdown).replace(/\r\n/g, '\n').split('\n');
  var out = [];
  var para = [];
  var i = 0;

  function flushPara() {
    if (!para.length) return;
    out.push('<p>' + para.map(inline).join('<br>') + '</p>');
    para = [];
  }

  while (i < lines.length) {
    var line = lines[i];

    if (/^\s*```/.test(line)) {
      flushPara();
      var code = [];
      i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) { code.push(lines[i]); i++; }
      i++;
      out.push('<pre><code>' + escapeHtml(code.join('\n')) + '</code></pre>');
      continue;
    }

    if (/^\s*\|/.test(line)) {
      flushPara();
      var table = [];
      while (i < lines.length && /^\s*\|/.test(lines[i])) { table.push(lines[i]); i++; }
      out.push(renderTable(table));
      continue;
    }

    var heading = line.match(/^(#{1,6})\s+(.*)$/);
    if (heading) {
      flushPara();
      var level = heading[1].length;
      out.push('<h' + level + '>' + inline(heading[2]) + '</h' + level + '>');
      i++;
      continue;
    }

    if (/^>\s?/.test(line)) {
      flushPara();
      var quote = [];
      while (i < lines.length && /^>\s?/.test(lines[i])) { quote.push(lines[i].replace(/^>\s?/, '')); i++; }
      out.push('<blockquote>' + mdToHtml(quote.join('\n')) + '</blockquote>');
      continue;
    }

    if (/^\s*[-*]\s+/.test(line)) {
      flushPara();
      var bullets = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) { bullets.push(lines[i].replace(/^\s*[-*]\s+/, '')); i++; }
      out.push('<ul>' + bullets.map(function (b) { return '<li>' + inline(b) + '</li>'; }).join('') + '</ul>');
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      flushPara();
      var numbered = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) { numbered.push(lines[i].replace(/^\s*\d+\.\s+/, '')); i++; }
      out.push('<ol>' + numbered.map(function (b) { return '<li>' + inline(b) + '</li>'; }).join('') + '</ol>');
      continue;
    }

    if (/^\s*(-{3,}|\*{3,})\s*$/.test(line)) { flushPara(); out.push('<hr>'); i++; continue; }

    if (!line.trim()) { flushPara(); i++; continue; }

    para.push(line);
    i++;
  }
  flushPara();
  return out.join('\n');
}

/* ---------- browser app ---------- */

function startApp() {
  var state = {
    records: [],
    source: '',
    filters: { eixo: '', difficulty: '', search: '' },
    selectedId: null,
    quiz: null
  };

  var $ = function (id) { return document.getElementById(id); };
  var itemList = $('item-list');
  var itemDetail = $('item-detail');

  function optionLabel(value, name, count) {
    var label = value;
    if (name) label += ' · ' + name;
    if (count != null) label += ' (' + count + ')';
    return label;
  }

  function fillSelect(select, entries, emptyLabel) {
    select.innerHTML = '';
    var empty = document.createElement('option');
    empty.value = '';
    empty.textContent = emptyLabel;
    select.appendChild(empty);
    entries.forEach(function (entry) {
      var opt = document.createElement('option');
      opt.value = entry.value;
      opt.textContent = entry.label;
      select.appendChild(opt);
    });
  }

  function filtered() {
    return filterRecords(state.records, state.filters);
  }

  function populateFilters() {
    var eixoCounts = countBy(state.records, 'eixo');
    var eixos = [];
    for (var n = 1; n <= 8; n++) {
      eixos.push({ value: String(n), label: n + ' · ' + EIXO_NAMES[n] + (eixoCounts[n] ? ' (' + eixoCounts[n] + ')' : ' (0)') });
    }
    fillSelect($('f-eixo'), eixos, 'Todos');

    var diffCounts = countBy(state.records, 'difficulty');
    fillSelect($('f-difficulty'), uniqueValues(state.records, 'difficulty').map(function (d) {
      return { value: d, label: optionLabel(d, '', diffCounts[d]) };
    }), 'Todas');
  }

  function renderCounts() {
    var shown = filtered();
    $('counts').textContent = 'Mostrando ' + shown.length + ' de ' + state.records.length;
  }

  function metaLine(rec) {
    var bits = ['Eixo ' + rec.eixo];
    if (rec.difficulty) bits.push(rec.difficulty);
    if (rec.points != null) bits.push(rec.points + ' pts');
    return bits.join(' · ');
  }

  function renderList() {
    var shown = filtered();
    itemList.innerHTML = '';
    shown.forEach(function (rec) {
      var li = document.createElement('li');
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'item flex w-full flex-col gap-0.5 border-b border-slate-100 px-3 py-2 text-left text-sm transition hover:bg-slate-50' +
        (rec.id === state.selectedId ? ' selected border-l-2 border-l-indigo-500 bg-indigo-50' : '');
      btn.innerHTML =
        '<span class="item-id text-xs font-semibold text-indigo-700">' + escapeHtml(rec.id) + '</span>' +
        '<span class="item-meta text-[11px] text-slate-500">' + escapeHtml(metaLine(rec)) + '</span>' +
        '<span class="item-snippet text-sm text-slate-700">' + escapeHtml(rec.prompt_md.slice(0, 140)) + '</span>';
      btn.addEventListener('click', function () {
        state.selectedId = rec.id;
        renderList();
        renderDetail(rec);
      });
      li.appendChild(btn);
      itemList.appendChild(li);
    });
    if (!shown.length) itemList.innerHTML = '<li class="placeholder">Nada corresponde aos filtros.</li>';
  }

  /* Drafts da dissertação do usuário, persistidos por id de questão. */
  var DRAFT_KEY = 'onia-drafts-v1';
  function loadDrafts() {
    try { return JSON.parse(localStorage.getItem(DRAFT_KEY) || '{}') || {}; } catch (e) { return {}; }
  }
  function saveDraft(id, text) {
    try {
      var all = loadDrafts();
      if (text) all[id] = text; else delete all[id];
      localStorage.setItem(DRAFT_KEY, JSON.stringify(all));
    } catch (e) { /* ignore */ }
  }

  function renderDetail(rec) {
    var draft = loadDrafts()[rec.id] || '';
    var html = '';
    html += '<header class="detail-head flex items-start justify-between gap-4 border-b border-slate-100 pb-3"><div><h2 class="text-base font-semibold text-slate-900">' + escapeHtml(rec.id) + '</h2><p class="meta m-0 text-xs text-slate-500">' + escapeHtml(metaLine(rec)) + '</p></div></header>';
    if (rec.tags && rec.tags.length) {
      html += '<p class="tags mt-3 flex flex-wrap gap-1.5">' + rec.tags.map(function (t) { return '<span class="tag rounded-full bg-indigo-50 px-2 py-0.5 text-xs font-medium text-indigo-700 ring-1 ring-inset ring-indigo-200">' + escapeHtml(t) + '</span>'; }).join(' ') + '</p>';
    }
    html += '<div class="prompt mt-4 text-slate-800">' + mdToHtml(rec.prompt_md) + '</div>';
    if (rec.choices && rec.choices.length) {
      html += '<ul class="choices mt-4 space-y-2">' + rec.choices.map(function (c) {
        return '<li class="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-sm"><strong class="text-slate-900">' + escapeHtml(c.label) + ')</strong> ' + mdToHtml(c.text) + '</li>';
      }).join('') + '</ul>';
    }
    html += '<div class="compare mt-5 border-t border-slate-100 pt-4">' +
      '<label for="my-dissertation" class="mb-1 block text-sm font-semibold text-slate-700">Sua dissertação</label>' +
      '<textarea id="my-dissertation" rows="4" placeholder="Escreva sua dissertação justificando a escolha…" class="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm text-slate-800 shadow-sm focus:border-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-200">' + escapeHtml(draft) + '</textarea>' +
      '<button id="compare-btn" type="button" class="mt-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-indigo-500 focus:outline-none focus:ring-2 focus:ring-indigo-300">Comparar com o gabarito</button>' +
      '</div>';

    var parts = [];
    parts.push('<p><strong>Resposta:</strong> ' + (rec.answer ? escapeHtml(rec.answer) : '<em>não definida</em>') + '</p>');
    if (rec.dissertation) parts.push('<h3>Dissertação</h3>' + mdToHtml(rec.dissertation));
    if (rec.solution_md) parts.push('<h3>Resolução</h3>' + mdToHtml(rec.solution_md));
    html += '<div id="answer-box" class="answer-box mt-5 rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm" hidden>' +
      '<div id="my-answer" class="mb-4 border-b border-slate-200 pb-3"></div>' + parts.join('') + '</div>';

    itemDetail.innerHTML = html;

    var textarea = $('my-dissertation');
    textarea.addEventListener('input', function () { saveDraft(rec.id, textarea.value); });
    $('compare-btn').addEventListener('click', function () {
      var mine = textarea.value.trim();
      $('my-answer').innerHTML = '<h3>Sua dissertação</h3>' +
        (mine ? mdToHtml(mine) : '<p class="placeholder">Você ainda não escreveu nada.</p>');
      $('answer-box').hidden = false;
    });
  }

  function applyFilters() {
    state.filters.eixo = $('f-eixo').value;
    state.filters.difficulty = $('f-difficulty').value;
    state.filters.search = $('f-search').value;
    if (state.selectedId && !filtered().some(function (r) { return r.id === state.selectedId; })) {
      state.selectedId = null;
      itemDetail.innerHTML = '<p class="placeholder">Selecione uma questão.</p>';
    }
    renderCounts();
    renderList();
  }

  ['f-eixo', 'f-difficulty'].forEach(function (id) {
    $(id).addEventListener('change', applyFilters);
  });
  $('f-search').addEventListener('input', applyFilters);
  $('f-clear').addEventListener('click', function () {
    $('f-eixo').value = ''; $('f-difficulty').value = ''; $('f-search').value = '';
    applyFilters();
  });

  /* ----- views ----- */
  Array.prototype.forEach.call(document.querySelectorAll('.tab'), function (tab) {
    tab.addEventListener('click', function () {
      Array.prototype.forEach.call(document.querySelectorAll('.tab'), function (t) { t.classList.toggle('active', t === tab); });
      $('view-browse').hidden = tab.dataset.view !== 'browse';
      $('view-quiz').hidden = tab.dataset.view !== 'quiz';
    });
  });

  /* ----- quiz ----- */
  function quizPool() {
    var pool = state.records.filter(function (r) { return r.choices && r.choices.length; });
    if ($('quiz-use-filters').checked) {
      var ids = {};
      filtered().forEach(function (r) { ids[r.id] = true; });
      pool = pool.filter(function (r) { return ids[r.id]; });
    }
    return pool;
  }

  function quizLoad() {
    try { return JSON.parse(localStorage.getItem(QUIZ_KEY) || 'null'); } catch (e) { return null; }
  }
  function quizSave() {
    try { localStorage.setItem(QUIZ_KEY, JSON.stringify(state.quiz)); } catch (e) { /* ignore */ }
  }
  function quizClear() {
    try { localStorage.removeItem(QUIZ_KEY); } catch (e) { /* ignore */ }
  }

  function quizSummary() {
    var saved = quizLoad();
    if (!saved || !saved.order) { $('quiz-summary').textContent = 'Sem progresso salvo.'; return; }
    $('quiz-summary').textContent = 'Progresso salvo: ' + saved.index + ' de ' + saved.order.length +
      ' respondidas · acertos ' + saved.score + '.';
  }

  function quizBegin(fresh) {
    var saved = fresh ? null : quizLoad();
    if (saved && saved.order && saved.order.length) {
      state.quiz = saved;
    } else {
      var pool = quizPool();
      if (!pool.length) { $('quiz-summary').textContent = 'Nenhuma questão de múltipla escolha nos filtros atuais.'; return; }
      state.quiz = {
        order: shuffle(pool.map(function (r) { return r.id; })),
        index: 0, score: 0, answered: false, picked: null
      };
      quizSave();
    }
    $('quiz-start').hidden = true;
    $('quiz-run').hidden = false;
    quizRender();
  }

  function quizRecord(id) {
    for (var i = 0; i < state.records.length; i++) if (state.records[i].id === id) return state.records[i];
    return null;
  }

  function quizRender() {
    var q = state.quiz;
    var card = $('quiz-card');
    var feedback = $('quiz-feedback');
    var next = $('quiz-next');
    feedback.hidden = true;
    next.hidden = true;

    if (!q || q.index >= q.order.length) {
      $('quiz-progress').textContent = 'Fim';
      $('quiz-score').textContent = 'Acertos: ' + q.score + ' / ' + q.order.length;
      card.innerHTML = '<h2 class="text-lg font-semibold text-slate-900">Quiz concluído</h2><p class="mt-1 text-slate-600">Acertos: ' + q.score + ' de ' + q.order.length + '.</p>' +
        '<button id="quiz-again" type="button" class="mt-4 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow-sm transition hover:bg-indigo-500">Recomeçar</button>';
      $('quiz-again').addEventListener('click', function () { quizClear(); quizBegin(true); });
      return;
    }

    var rec = quizRecord(q.order[q.index]);
    if (!rec) { q.index++; quizSave(); quizRender(); return; }

    $('quiz-progress').textContent = 'Questão ' + (q.index + 1) + ' de ' + q.order.length;
    $('quiz-score').textContent = 'Acertos: ' + q.score;

    var html = '<header class="detail-head border-b border-slate-100 pb-3"><h2 class="text-base font-semibold text-slate-900">' + escapeHtml(rec.id) + '</h2><p class="meta m-0 text-xs text-slate-500">' +
      escapeHtml(metaLine(rec)) + '</p></header><div class="prompt mt-4 text-slate-800">' + mdToHtml(rec.prompt_md) + '</div>';
    html += '<div class="quiz-choices mt-4 flex flex-col gap-2">' + rec.choices.map(function (c) {
      var cls = 'choice w-full rounded-xl border px-4 py-3 text-left text-sm transition ';
      if (!q.answered) cls += 'border-slate-200 bg-white hover:border-indigo-300 hover:bg-indigo-50';
      else if (c.label === rec.answer) cls += 'correct border-emerald-400 bg-emerald-50 font-medium';
      else if (c.label === q.picked) cls += 'wrong border-rose-400 bg-rose-50 line-through';
      else cls += 'border-slate-200 bg-slate-50 text-slate-500';
      return '<button type="button" class="' + cls + '" data-label="' + escapeHtml(c.label) + '"' +
        (q.answered ? ' disabled' : '') + '><strong>' + escapeHtml(c.label) + ')</strong> ' + mdToHtml(c.text) + '</button>';
    }).join('') + '</div>';
    card.innerHTML = html;

    Array.prototype.forEach.call(card.querySelectorAll('.choice'), function (btn) {
      btn.addEventListener('click', function () { quizPick(rec, btn.dataset.label); });
    });

    if (q.answered) {
      var correct = rec.answer && q.picked === rec.answer;
      feedback.hidden = false;
      feedback.className = 'feedback mt-4 rounded-xl border p-4 text-sm ' +
        (correct ? 'ok border-emerald-300 bg-emerald-50 text-emerald-900'
          : (rec.answer ? 'bad border-rose-300 bg-rose-50 text-rose-900' : 'neutral border-slate-300 bg-slate-50 text-slate-700'));
      feedback.innerHTML = rec.answer
        ? (correct ? '<strong>Correto!</strong>' : '<strong>Incorreto.</strong> Resposta: ' + escapeHtml(rec.answer)) +
          (rec.solution_md ? '<div class="solution mt-3 text-slate-700">' + mdToHtml(rec.solution_md) + '</div>' : '')
        : '<strong>Sem gabarito definido</strong> para esta questão.' +
          (rec.solution_md ? '<div class="solution mt-3 text-slate-700">' + mdToHtml(rec.solution_md) + '</div>' : '');
      next.hidden = false;
      next.textContent = q.index + 1 >= q.order.length ? 'Ver resultado' : 'Próxima';
    }
  }

  function quizPick(rec, label) {
    var q = state.quiz;
    if (q.answered) return;
    q.answered = true;
    q.picked = label;
    if (rec.answer && label === rec.answer) q.score++;
    quizSave();
    quizRender();
  }

  $('quiz-begin').addEventListener('click', function () { quizBegin(false); });
  $('quiz-reset').addEventListener('click', function () { quizClear(); state.quiz = null; quizSummary(); $('quiz-run').hidden = true; $('quiz-start').hidden = false; });
  $('quiz-next').addEventListener('click', function () {
    state.quiz.index++;
    state.quiz.answered = false;
    state.quiz.picked = null;
    quizSave();
    quizRender();
  });

  /* ----- boot ----- */
  function showBanner() {
    var banner = $('source-banner');
    banner.hidden = false;
    var name = state.source.replace(/^\.\.\//, '');
    banner.textContent = 'Fonte carregada: ' + name + ' · ' + state.records.length + ' questões';
    banner.classList.toggle('warn', state.source.indexOf('questions.jsonl') === -1);
  }

  function loadData() {
    var embedded = typeof window !== 'undefined' ? window.ONIA_QUESTIONS : null;
    if (Array.isArray(embedded) && embedded.length) {
      state.records = embedded;
      state.source = 'data.js (embutido)';
      return Promise.resolve(state.records);
    }
    var sources = ['../questions.jsonl'];
    return sources.reduce(function (chain, src) {
      return chain.catch(function () {
        return fetch(src, { cache: 'no-store' }).then(function (res) {
          if (!res.ok) throw new Error(src + ': HTTP ' + res.status);
          return res.text().then(function (text) {
            var records = parseJSONL(text);
            if (!records.length) throw new Error(src + ': vazio');
            state.records = records;
            state.source = src;
            return records;
          });
        });
      });
    }, Promise.reject(new Error('início'))).then(function () {
      return state.records;
    }, function (err) {
      $('load-error').hidden = false;
      $('load-error').textContent = 'Não foi possível carregar questions.jsonl (' + err.message + ').';
      throw err;
    });
  }

  loadData().then(function () {
    showBanner();
    populateFilters();
    renderCounts();
    renderList();
    quizSummary();
  }).catch(function () { /* banner already shown */ });
}

/* ---------- entry points ---------- */

if (typeof module !== 'undefined' && module.exports) {
  module.exports = {
    EIXO_NAMES: EIXO_NAMES,
    parseJSONL: parseJSONL,
    filterRecords: filterRecords,
    countBy: countBy,
    uniqueValues: uniqueValues,
    shuffle: shuffle,
    inline: inline,
    renderMath: renderMath,
    mdToHtml: mdToHtml
  };
}

if (typeof document !== 'undefined') {
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', startApp);
  else startApp();
}
