
const $=id=>document.getElementById(id);
const E=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const PH={loading:'모델 로드 중',connecting:'로봇 연결 중',running:'추론 중',returning:'시작 자세로 복귀 중',
          done:'종료',error:'오류로 종료',ended:'종료'};
let ARM=null, camsShown='', ALIVE=true;
$('jid').textContent=RO.jid;
window.stopRo=async function(){
  if(!confirm('추론을 중지할까요? (시작 자세로 돌아간 뒤 토크를 끕니다)'))return;
  await fetch('/api/kill/'+RO.jid,{method:'POST'});
};
window.trial=async function(r){
  const res=await fetch('/api/rollout/trial',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({job:RO.jid,result:r})});
  const d=await res.json(); if(d.error){ alert(d.error); return; }
  refresh();
};
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT'||e.target.tagName==='TEXTAREA'||e.repeat) return;
  if(e.ctrlKey||e.metaKey||e.altKey) return;      // Ctrl+F(찾기)·Ctrl+S 가 실패·성공 기록이 되지 않게
  // 한글 입력 상태·CapsLock 에서도 되도록 물리 키(code)로 봅니다
  const k={KeyS:'s',KeyF:'f',KeyU:'u'}[e.code]||e.key.toLowerCase();
  if(k==='s') trial('success'); else if(k==='f') trial('fail'); else if(k==='u') trial('undo');
});
async function mount3d(){
  if(!RO.urdf_ok) return;
  $('r3d').style.display='';
  const views={}; RO.sides.forEach(s=>{ views[s]=RO.views[s]||{x:0,y:(s==='left'?0.12:s==='right'?-0.12:0),yaw_deg:0}; });
  try{ ARM=await window.mountArm3D($('r3d'), RO.sides, views, RO.k3); }catch(e){ $('r3d').style.display='none'; }
}
function fmtT(t){ t=Math.max(0,t||0); return String(Math.floor(t/60)).padStart(2,'0')+':'+String(Math.floor(t%60)).padStart(2,'0'); }
function joints(st){
  const o=st.obs||{}, a=st.act||{}; let h='<tr><th>관절</th><th class=num>실측</th><th class=num>명령</th><th class=num>차이</th></tr>';
  for(const side of Object.keys(o)){
    for(const j of Object.keys(o[side])){
      const ov=o[side][j], av=(a[side]||{})[j], d=(av==null)?null:av-ov;
      const far=d!=null && Math.abs(d)>(j==='gripper'?15:8);
      h+='<tr class="'+(far?'far':'')+'"><td>'+E((side==='main'?'':side+' ')+j)+'</td><td class=num>'+ov.toFixed(1)
        +'</td><td class=num>'+(av==null?'-':av.toFixed(1))+'</td><td class=num>'+(d==null?'-':d.toFixed(1))+'</td></tr>';
    }
  }
  $('jt').innerHTML=h;
  if(ARM) for(const side of Object.keys(o)) ARM.update(side, o[side]);
}
let SEQ=0, APPLIED=0;
async function refresh(){
  const my=++SEQ;      // 응답이 순서를 바꿔 도착하면 이미 반영한 것보다 옛 응답은 버립니다
  let d; try{ d=await (await fetch('/api/rollout/status/'+RO.jid)).json(); }catch(e){ return; }
  if(my<APPLIED) return; APPLIED=my;
  if(d.error){ $('phb').textContent=d.error; return; }
  const st=d.status||{}; ALIVE=d.alive;
  $('phb').textContent=st.estop?'E-STOP — 토크를 풀었습니다':(PH[st.phase]||st.phase||'시작 중');
  $('phb').className='badge '+(st.phase==='running'?'b-run':st.phase==='error'||st.estop?'b-bad':(!d.alive?'':'b-warn'));
  $('engb').textContent=d.engine+(st.device&&d.engine.indexOf(st.device)<0?' → '+st.device:'');
  $('el').textContent=st.elapsed?fmtT(st.elapsed):'';
  $('stopb').style.display=d.alive?'':'none'; $('stopnote').style.display=d.alive?'':'none';
  $('newb').style.display=d.alive?'none':'';
  const cams=(st.cams||[]).join(',');
  if(cams && cams!==camsShown){
    camsShown=cams;
    $('cams').innerHTML=(st.cams||[]).map(c=>{ const n=c.replace('observation.images.','');
      return '<figure><img src="/api/runstream/'+RO.jid+'/'+encodeURIComponent(c)+'"><figcaption>'+E(n)+'</figcaption></figure>'; }).join('');
  }
  if(!d.alive && camsShown && st.phase!=='running'){ /* 마지막 프레임 유지 */ }
  const b=1000/RO.fps;
  $('hz').textContent=st.hz?st.hz+' Hz (목표 '+RO.fps+')':'-';
  $('chunk').textContent=st.chunk_ms!=null?st.chunk_ms+' ms':'-';
  $('tick').textContent=st.tick_ms!=null?st.tick_ms+' ms':'-';
  $('budget').textContent=b.toFixed(0)+' ms';
  let w='';
  if(st.chunk_ms!=null && st.chunk_ms>b) w+='청크 계산이 프레임 예산보다 깁니다 — 청크가 바뀌는 순간 한 박자 멈출 수 있습니다. ';
  if(st.hz && st.hz<RO.fps*0.85) w+='제어 주기가 목표보다 낮습니다 (카메라·USB 대역폭·CPU 부하 확인).';
  $('perfwarn').textContent=w;
  const hs=st.health, hb=$('health');
  if(st.health_stop){ hb.style.display=''; hb.className='badge b-bad';
    hb.textContent='서보 상태 이상으로 자동 정지했습니다: '+st.health_stop; }
  else if(hs&&hs.msgs&&hs.msgs.length){ hb.style.display=''; hb.className='badge '+(hs.level==='stop'?'b-bad':'b-warn');
    hb.textContent='서보 상태: '+hs.msgs.join(' · ')+(hs.minvolt!=null?' (최저 전압 '+hs.minvolt+' V)':''); }
  else if(hs&&hs.maxtemp!=null){ hb.style.display=''; hb.className='badge';
    hb.textContent='서보 상태 정상 — 최고 온도 '+hs.maxtemp+'°C'+(hs.minvolt!=null?' · 최저 전압 '+hs.minvolt+' V':''); }
  else if(st.health_err){ hb.style.display=''; hb.className='badge b-warn'; hb.textContent='서보 상태 감시를 켜지 못했습니다: '+st.health_err; }
  else hb.style.display='none';
  joints(st);
  const tr=d.trials||{}, run=tr.run||{n:0,ok:0}, ck=tr.ckpt||{};
  if(d.virtual){
    const r=d.virtual.result; $('vres').style.display='';
    $('vres').className='badge '+(r==='success'?'b-ok':r==='fail'?'b-bad':'b-virtual');
    $('vres').textContent=r==='success'?'성공으로 자동 기록했습니다':r==='fail'?'실패로 자동 기록했습니다 — 시간 안에 큐브를 놓지 못했습니다'
      :d.alive?'큐브가 초록 칸에 놓이면 성공으로 자동 기록합니다':'자동 기록 없음 — 중간에 끝났습니다';
  }
  $('trun').textContent=run.ok+' 성공 / '+run.n+' 시도';
  $('tck').textContent=ck.n?(ck.ok+' / '+ck.n+' ('+ck.rate+'%)'):'기록 없음';
  $('tail').textContent=(st.err?'!! '+st.err+'\n\n':'')+(d.tail||'');
  const bad=st.estop_err||(d.hint?'원인 추정: '+d.hint:'');
  $('hint').style.display=bad?'':'none'; $('hint').textContent=bad;
  // 원인 추정이 처음 뜰 때 한 번만 로그를 펼칩니다 (매번 열면 닫을 수가 없음 · 첫 details 는 상단바 ☰ 메뉴라 id 로 고름)
  if(d.hint && !window._logOpened){ window._logOpened=true; $('logbox').open=true; }
}
// 주기 갱신은 앞 요청이 끝난 뒤에 다음을 보냅니다 (서버가 느려도 요청이 쌓이지 않게)
async function loop(){ await refresh(); setTimeout(loop, 500); }
mount3d(); loop();
