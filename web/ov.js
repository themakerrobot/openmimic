
function ovTable(d){
  const st=d.status||{}, m=st.meta||{}, res=m.results||{};
  if(st.state==='none') return '<p class=muted>OpenVINO 변환 없음</p>';
  let h='<p class=muted>'+(st.state==='stale'
      ? '<span class="badge b-warn">체크포인트가 변환 후 바뀜 — 다시 변환 필요</span> '
      : '<span class="badge b-ok">변환됨</span> ')
    +'정밀도 '+(st.precisions||[]).join(', ')+' · '+(m.created||'')+' · 검증 입력: '
    +(m.parity_source==='dataset'?'학습 데이터셋 프레임':'임의 입력')
    +' · PyTorch CPU '+(m.torch_cpu_ms??'?')+' ms · 프레임 예산 '+(m.budget_ms??'?')+' ms</p>';
  h+='<table><tr><th>정밀도</th><th>장치</th><th class=num>컴파일 s</th><th class=num>평균 ms</th>'
    +'<th class=num>p95 ms</th><th class=num>최대오차(관절 단위)</th><th>판정</th></tr>';
  for(const p of Object.keys(res)) for(const dev of Object.keys(res[p])){
    const r=res[p][dev];
    if(!r.ok){ h+='<tr><td>'+p+'</td><td>'+dev+'</td><td colspan=4 class=muted>'+ovEsc(r.error||'실패')
      +'</td><td><span class="badge b-bad">실패</span></td></tr>'; continue; }
    const good=r.parity&&r.realtime;
    h+='<tr><td>'+p+'</td><td>'+dev+'</td><td class=num>'+r.compile_s+'</td><td class=num>'+r.mean_ms
      +'</td><td class=num>'+r.p95_ms+'</td><td class=num>'+r.max_abs_units+'</td><td>'
      +'<span class="badge '+(good?'b-ok':'b-warn')+'">'+(good?'OK':(!r.parity?'오차 큼':'예산 초과'))+'</span></td></tr>';
  }
  return h+'</table>'+(d.shape_problem?'<p class="badge b-warn">'+ovEsc(d.shape_problem)+'</p>':'');
}
function ovEsc(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
