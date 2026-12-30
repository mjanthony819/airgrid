// AirGrid: the exported model runs here. No server, no API key.
const $ = (id) => document.getElementById(id);

const state = { model: null, days: null, pred: null, dayPred: null };

function setTab(name) {
  for (const t of document.querySelectorAll('.tab')) t.classList.toggle('active', t.dataset.tab === name);
  for (const p of document.querySelectorAll('.panel')) p.classList.toggle('active', p.id === 'panel-' + name);
}
for (const t of document.querySelectorAll('.tab')) t.addEventListener('click', () => setTab(t.dataset.tab));

function rmse(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s / a.length);
}
function mae(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s / a.length;
}
function r2(actual, pred) {
  const mean = actual.reduce((x, y) => x + y, 0) / actual.length;
  let ssRes = 0, ssTot = 0;
  for (let i = 0; i < actual.length; i++) {
    ssRes += (actual[i] - pred[i]) ** 2;
    ssTot += (actual[i] - mean) ** 2;
  }
  return 1 - ssRes / ssTot;
}

function barRow(label, value, cls, max) {
  const row = document.createElement('div');
  row.className = 'bar-row';
  const l = document.createElement('div');
  l.className = 'bar-label';
  l.textContent = label;
  const track = document.createElement('div');
  track.className = 'bar-track';
  const fill = document.createElement('div');
  fill.className = 'bar-fill ' + cls;
  fill.style.width = Math.max(1, Math.min(100, (value / max) * 100)) + '%';
  track.appendChild(fill);
  const v = document.createElement('div');
  v.className = 'bar-value';
  v.textContent = value.toFixed(1);
  row.append(l, track, v);
  return row;
}

function renderDay(index) {
  const day = state.days.days[index];
  const model = state.model;
  const feat = day.features;
  const names = state.days.featureNames;
  const get = (n) => feat[names.indexOf(n)];

  // the network, the better of the two shipped models
  const z = feat.map((v, i) => (v - model.mu[i]) / model.sd[i]);
  const h = model.mlp.b1.map((b, j) => Math.tanh(z.reduce((s, v, i) => s + v * model.mlp.W1[i][j], b)));
  const forecast = h.reduce((s, hv, j) => s + hv * model.mlp.W2[j], model.mlp.b2);

  $('day-date').textContent = day.date + '  ·  forecast for the next 24 hours';
  const max = Math.max(forecast, day.actual, day.persistence) * 1.15;
  const bars = $('bars');
  bars.innerHTML = '';
  bars.append(
    barRow('AirGrid forecast', forecast, 'model', max),
    barRow('Yesterday mean', day.persistence, 'persist', max),
    barRow('What happened', day.actual, 'actual', max),
  );
  const errModel = Math.abs(forecast - day.actual);
  const errPersist = Math.abs(day.persistence - day.actual);
  const better = errModel < errPersist;
  $('verdict').textContent =
    'Off by ' + errModel.toFixed(1) + ' µg/m³. Yesterday’s average was off by ' + errPersist.toFixed(1) +
    ', so the model ' + (better ? 'beat' : 'lost to') + ' it on this day. One day proves nothing; the Evaluation tab has all 282 days and 6,784 hourly origins.';

  const facts = $('facts');
  facts.innerHTML = '';
  const rows = [
    ['PM2.5 at the time', get('pm_lag0').toFixed(1) + ' µg/m³'],
    ['Mean of the last 24h', get('pm_roll24').toFixed(1)],
    ['Wind (cumulative)', get('wind').toFixed(1) + ' units'],
    ['Temperature', get('temp').toFixed(1) + ' C'],
    ['Pressure', get('pres').toFixed(0) + ' hPa'],
    ['Wind from NW', get('wind_nw') > 0.5 ? 'yes' : 'no'],
  ];
  for (const [k, v] of rows) {
    const dt = document.createElement('dt');
    dt.textContent = k;
    const dd = document.createElement('dd');
    dd.textContent = v;
    facts.append(dt, dd);
  }
}

function whatIf() {
  const model = state.model;
  const names = state.days.featureNames;
  const wind = Number($('w-wind').value);
  const temp = Number($('w-temp').value);
  const dewp = Number($('w-dewp').value);
  const pm = Number($('w-pm').value);
  const month = Number($('w-month').value);
  const nw = $('w-nw').checked;

  const base = {};
  for (const n of names) base[n] = 0;
  for (const lag of [0, 1, 2, 3, 6, 12, 24, 48]) base['pm_lag' + lag] = pm;
  base.pm_roll6 = pm; base.pm_roll24 = pm; base.pm_roll48 = pm; base.pm_roll24_std = 0.15 * pm;
  base.temp = temp; base.dewp = dewp; base.pres = 1013; base.wind = wind;
  base.wind_nw = nw ? 1 : 0; base.wind_se = nw ? 0 : 1;
  base.hour_sin = Math.sin((2 * Math.PI * 12) / 24); base.hour_cos = Math.cos((2 * Math.PI * 12) / 24);
  base.month_sin = Math.sin((2 * Math.PI * month) / 12); base.month_cos = Math.cos((2 * Math.PI * month) / 12);

  const z = names.map((n, i) => (base[n] - model.mu[i]) / model.sd[i]);
  const value = z.reduce((s, v, i) => s + v * model.ridge.w[i], model.ridge.b);
  $('whatif-value').textContent = Math.max(0, value).toFixed(1);
  $('whatif-persist').textContent = pm.toFixed(1);
  const delta = value - pm;
  $('whatif-note').textContent = delta < -1
    ? 'Under these conditions the model forecasts ' + Math.abs(delta).toFixed(1) + ' µg/m³ less than yesterday’s average.'
    : delta > 1
      ? 'Under these conditions the model forecasts ' + delta.toFixed(1) + ' µg/m³ more than yesterday’s average.'
      : 'Under these conditions the model barely moves away from yesterday’s average.';
}
for (const id of ['w-wind', 'w-temp', 'w-dewp', 'w-pm', 'w-month']) {
  $(id).addEventListener('input', () => {
    $('o-' + id.slice(2)).textContent = $(id).value;
    whatIf();
  });
}
$('w-nw').addEventListener('change', whatIf);

function renderEvaluation() {
  const hourly = state.pred;
  const daily = state.dayPred;
  const models = [
    ['ridge regression', hourly.ridge, daily.ridge],
    ['one hidden layer (48 tanh)', hourly.mlp, daily.mlp],
    ["yesterday's mean (baseline)", hourly.persistence, daily.persistence],
  ];
  const baseHourly = rmse(hourly.actual, hourly.persistence);
  const baseDaily = rmse(daily.actual, daily.persistence);
  const bestHourly = Math.min(rmse(hourly.actual, hourly.ridge), rmse(hourly.actual, hourly.mlp));
  const bestDaily = Math.min(rmse(daily.actual, daily.ridge), rmse(daily.actual, daily.mlp));

  const cards = $('live-metrics');
  cards.innerHTML = '';
  const add = (label, value) => {
    const el = document.createElement('div');
    el.className = 'metric';
    el.innerHTML = '<div class="label"></div><div class="value"></div>';
    el.querySelector('.label').textContent = label;
    el.querySelector('.value').textContent = value;
    cards.appendChild(el);
  };
  add('hourly origins, 2014', hourly.actual.length.toLocaleString());
  add('RMSE, hourly', bestHourly.toFixed(1));
  add('one origin per day', daily.actual.length.toLocaleString());
  add('RMSE, per day', bestDaily.toFixed(1));
  add('error removed, per day', (100 * (1 - bestDaily / baseDaily)).toFixed(1) + '%');

  const table = $('compare');
  table.innerHTML = '<tr><th>model</th><th>RMSE hourly</th><th>RMSE per day</th><th>skill hourly</th><th>skill per day</th></tr>';
  for (const [label, h, d] of models) {
    const tr = document.createElement('tr');
    const rh = rmse(hourly.actual, h);
    const rd = rmse(daily.actual, d);
    const cells = [label, rh.toFixed(2), rd.toFixed(2),
      ((1 - rh / baseHourly) * 100).toFixed(1) + '%',
      ((1 - rd / baseDaily) * 100).toFixed(1) + '%'];
    for (const c of cells) {
      const td = document.createElement('td');
      td.textContent = c;
      tr.appendChild(td);
    }
    table.appendChild(tr);
  }

  const canvas = $('hist');
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth || 640, hgt = 240;
  canvas.width = w * dpr; canvas.height = hgt * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, hgt);
  const bins = 40, lo = -150, hi = 150;
  // Errors outside the axis are counted, not silently dropped: the note under
  // the chart has to say how many points it is not drawing, or the picture
  // claims a tail it never shows.
  const hist = (preds, actual) => {
    const arr = new Array(bins).fill(0);
    let outside = 0;
    for (let i = 0; i < actual.length; i++) {
      const e = preds[i] - actual[i];
      const b = Math.floor(((e - lo) / (hi - lo)) * bins);
      if (b >= 0 && b < bins) arr[b]++;
      else outside++;
    }
    return { bins: arr, outside };
  };
  const hr = hist(daily.ridge, daily.actual);
  const hpb = hist(daily.persistence, daily.actual);
  const hp = hpb.bins;
  const hm = hr.bins;
  const peak = Math.max(...hm, ...hp);
  const pad = { l: 8, r: 8, t: 10, b: 22 };
  const bw = (w - pad.l - pad.r) / bins;
  for (let b = 0; b < bins; b++) {
    const x = pad.l + b * bw;
    const hmH = (hm[b] / peak) * (hgt - pad.t - pad.b);
    const hpH = (hp[b] / peak) * (hgt - pad.t - pad.b);
    ctx.fillStyle = 'rgba(200,245,106,0.85)';
    ctx.fillRect(x + 1, hgt - pad.b - hmH, bw - 2, hmH);
    ctx.fillStyle = 'rgba(110,168,255,0.45)';
    ctx.fillRect(x + 1, hgt - pad.b - hpH, bw - 2, Math.max(0, hpH - hmH));
  }
  ctx.fillStyle = '#93a395';
  ctx.font = '11px ui-monospace, monospace';
  ctx.fillText('error -150', pad.l, hgt - 6);
  ctx.fillText('0', w / 2 - 3, hgt - 6);
  ctx.fillText('+150 ug/m3', w - 70, hgt - 6);
  const omitted = (n) => (n === 0 ? '' : ` ${n} day${n === 1 ? '' : 's'} fall outside the \u00b1150 axis (ridge ${hr.outside}, yesterday\u2019s mean ${hpb.outside}) and ${n === 1 ? 'is' : 'are'} not drawn.`);
  $('hist-note').textContent = 'Green: ridge regression. Blue: yesterday\u2019s mean. One origin per day, 282 days of 2014, so no two bars share a 24-hour outcome.'
    + omitted(hr.outside + hpb.outside);
}

async function main() {
  const [model, days, pred, dayPred] = await Promise.all([
    fetch('./model.json').then((r) => r.json()),
    fetch('./test-days.json').then((r) => r.json()),
    fetch('./test-predictions.json').then((r) => r.json()),
    fetch('./day-predictions.json').then((r) => r.json()),
  ]);
  state.model = model;
  state.days = days;
  state.pred = pred;
  state.dayPred = dayPred;

  const sel = $('day-select');
  days.days.forEach((d, i) => {
    const o = document.createElement('option');
    o.value = String(i);
    o.textContent = d.date.slice(0, 10);
    sel.appendChild(o);
  });
  sel.addEventListener('change', () => renderDay(Number(sel.value)));
  sel.value = '0';
  renderDay(0);
  whatIf();
  renderEvaluation();
}

main().catch((e) => {
  document.body.insertAdjacentHTML('afterbegin', '<p style="color:#ff8a7a;padding:16px">Could not load the model files: ' + e.message + '</p>');
});
