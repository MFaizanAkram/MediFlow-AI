const $ = id => document.getElementById(id);
const services = ['Check-in','Fill information','Medical record 1','Medical record 2','Medical record 3','Medical record 4','Triage'];
const modes = {normal:'Fixed staffing', ai:'AI-assisted', reactive:'Reactive rule'};
let days, timer, worker, mode = 'ai', active = '', pending = 0;
const clock = t => [Math.floor(t/60),Math.floor(t%60)].map(n=>String(n).padStart(2,'0')).join(':');
const sum = a => a.reduce((x,y)=>x+y,0);
function draw() {
  if (!days) return;
  const i = Number($('minute').value);
  const run = days[mode], f = run.frames[i];
  $('time').textContent = clock(300+i*5);
  $('modeLabel').textContent = modes[mode];
  $('queued').textContent = sum(f.q);
  $('wait').textContent = f.wait.toFixed(2);
  $('moves').textContent = f.moves;
  $('served').textContent = f.served+' / '+f.arrived;
  $('desks').innerHTML = [0,6,1,2,3,4,5].map(j=>{
    const q = f.q[j], flag = f.flags.includes(j), incoming = f.inbound[j];
    const score = f.scores ? f.scores[j].toFixed(3) : '—';
    return `<tr><td>${services[j]}</td><td class="${q>=5?'hot':''}">${q}</td><td>${f.busy[j]} / ${f.staff[j]}${incoming?' <small>+'+incoming+' in</small>':''}</td><td><span class="${flag?'warn':''}">${flag?'⚑ ':''}${score}</span></td></tr>`;
  }).join('');
  $('forecast').textContent = mode==='reactive' ? 'The reactive rule uses queues of three or more. Forecasts are off.' : '⚑ Forecast of 5+ waiting in 15 min. The score is a risk ranking. '+(mode==='normal'?'Staffing stays fixed.':'Cutoff 0.7933.');
  const waits = Object.keys(modes).map(k=>days[k].frames[i].wait);
  const max = Math.max(0.01,...waits);
  Object.keys(modes).forEach((k,j)=>{
    const button = $('pick-'+k);
    button.setAttribute('aria-pressed', k===mode);
    button.querySelector('b').textContent=waits[j].toFixed(2)+' min';
    button.querySelector('em').style.width=100*waits[j]/max+'%';
  });
  const diff = waits[0]-waits[1];
  $('difference').textContent = Math.abs(diff)<0.005 ? 'AI and fixed staffing have equal mean waits so far.' : 'AI-assisted wait is '+Math.abs(diff).toFixed(2)+' min '+(diff>0?'lower':'higher')+' per visit than fixed staffing so far.';
  $('log').innerHTML = run.transfers.slice(0,f.moves).slice(-3).reverse().map(m=>`<div><b>${clock(m.time)}</b> ${services[m.src]} → ${services[m.dst]}</div>`).join('') || '<p>'+(mode==='normal'?'Staff stay at their assigned desks.':'No transfers so far.')+'</p>';
}
function stop() {
  clearInterval(timer); timer=null; $('play').textContent='▶ Play';
}
function play() {
  stop();
  if (+$('minute').value===156) $('minute').value=0;
  draw(); $('play').textContent='Ⅱ Pause';
  timer=setInterval(()=>{
    $('minute').stepUp(); draw();
    if (+$('minute').value===156) stop();
  }, Number($('speed').value));
}
for (const [key,label] of Object.entries(modes)) {
  const b = document.createElement('button');
  b.id='pick-'+key;
  b.innerHTML=label+'<b></b><i><em></em></i>';
  b.onclick=()=>{mode=key;draw();};
  $('modes').append(b);
}
$('play').onclick=()=>timer?stop():play();
$('speed').onchange=()=>{if(timer) play()};
$('minute').oninput=()=>{stop();draw()};
function loadDay() {
  const token=++pending;
  stop();
  const scenario=$('demand').value, policy=$('policy').value, seed=Number($('seed').value);
  const label=scenario.replace('_',' ')+' · '+policy+' · seed '+seed;
  const status=$('status');
  $('run').disabled=true;
  function finish(data) {
    if(token!==pending) return;
    $('run').disabled=false;
    if(!data) {
      status.textContent='Could not load. Reset for seed 42.'+(active?' Showing '+active:'');
      worker?.terminate(); worker=null; return;
    }
    active=label; days=data;
    status.textContent=active+(seed===42?' · Replay':' · Computed in browser');
    $('minute').disabled=$('play').disabled=false;
    $('minute').value=51; draw();
  }
  if(seed===42) {
    status.textContent='Opening replay…';
    fetch(scenario+'-'+policy+'.json').then(r=>r.json()).then(finish).catch(()=>finish(null));
  } else {
    status.textContent='Running Python… First load may take a minute.';
    worker ||= new Worker('worker.js');
    worker.onmessage=e=>finish(e.data.result);
    worker.onerror=()=>finish(null);
    worker.postMessage({scenario,policy,seed});
  }
}
$('settings').onsubmit=e=>{e.preventDefault();loadDay()};
$('reset').onclick=()=>{
  worker?.terminate();worker=null;
  HTMLFormElement.prototype.reset.call($('settings'));mode='ai';$('speed').value='650';loadDay();
};
loadDay();

