
/* 3D 팔 — 제어 · 데이터셋 검토 · 셋업 마법사 · 실행 화면이 같이 씁니다.
   작업대 위 커팅매트(실제 치수, 작은 칸 1cm · 굵은 칸 5cm)에 팔이 서 있는 장면. 색은 css.html 토큰(--desk · --mat …) */
window.mountArm3D = async function(el, sides, views, K3){
  // K3 = 서버 kind3d(): 기종별 URDF, lerobot 관절 → URDF 관절 이름, 단위 → rad (없으면 SO-ARM101)
  K3=K3||{urdf:'/urdf/so101.urdf', scale:Math.PI/180, map:{}, sign:{}, gripper:null, motor_mat:'sts3215'};
  const THREE=await import('three');
  const {OrbitControls}=await import('three/addons/controls/OrbitControls.js');
  const {STLLoader}=await import('three/addons/loaders/STLLoader.js');
  const URDFLoader=(await import('urdf-loader')).default;
  const two=sides.length>1, MW=two?0.70:0.60, MD=two?1.10:0.90, MX=0.13;   // 매트 크기(m)와 앞쪽으로 민 거리

  const ren=new THREE.WebGLRenderer({antialias:true});
  ren.outputColorSpace=THREE.SRGBColorSpace;
  ren.toneMapping=THREE.ACESFilmicToneMapping; ren.toneMappingExposure=1.0;
  ren.shadowMap.enabled=true; ren.shadowMap.type=THREE.PCFSoftShadowMap;
  ren.domElement.style.display='block'; el.appendChild(ren.domElement);
  const scene=new THREE.Scene(), cam=new THREE.PerspectiveCamera(30,1,0.05,12);
  // 팔은 0 자세에서 앞(+X)으로 뻗으므로 시선을 조금 앞으로 (끝이 잘리지 않게)
  const ctl=new OrbitControls(cam,ren.domElement);
  ctl.target.set(two?0.08:0.13,0.115,0); ctl.maxPolarAngle=Math.PI*0.495; ctl.minDistance=0.25; ctl.maxDistance=3;
  let dirty=true, moved=false;
  ctl.addEventListener('change',()=>{ dirty=true; }); ctl.addEventListener('start',()=>{ moved=true; });

  /* 빛 — 사방의 반사광은 조명 상자를 놓은 작은 방에서 뽑고(플라스틱에 비치는 빛), 그림자는 왼쪽 위 주광 하나 */
  const room=new THREE.Scene(), panel=(x,y,z,w,h,k)=>{ const m=new THREE.Mesh(new THREE.PlaneGeometry(w,h),
      new THREE.MeshBasicMaterial({color:new THREE.Color(k,k,k),side:THREE.DoubleSide})); m.position.set(x,y,z); m.lookAt(0,0,0); room.add(m); };
  room.add(new THREE.Mesh(new THREE.BoxGeometry(10,10,10),new THREE.MeshBasicMaterial({color:0x6f7678,side:THREE.BackSide})));
  panel(0,4.8,0,5,5,5); panel(-4.6,2,2.5,3,4,7); panel(4.6,1.5,-1,1.6,5,4); panel(0,1,-4.8,6,1.2,3);
  const pm=new THREE.PMREMGenerator(ren), envRT=pm.fromScene(room,0.03); scene.environment=envRT.texture; pm.dispose();
  room.traverse(o=>{ if(o.isMesh){ o.geometry.dispose(); o.material.dispose(); } });
  const key=new THREE.DirectionalLight(0xfff4e6,2.1), R=two?0.75:0.55;
  key.position.set(0.55,1.25,0.75); key.target.position.set(MX,0,0); key.castShadow=true;
  Object.assign(key.shadow.camera,{left:-R,right:R,top:R,bottom:-R,near:0.3,far:3});
  key.shadow.mapSize.set(2048,2048); key.shadow.radius=4; key.shadow.bias=-0.0004; key.shadow.normalBias=0.0012;
  scene.add(key,key.target);

  /* 작업대와 커팅매트. 작업대는 바탕색 그대로에 그림자만 받아 화면 끝까지 이어집니다 */
  const floor=new THREE.Group(); scene.add(floor);
  const desk=new THREE.Mesh(new THREE.PlaneGeometry(8,8),new THREE.ShadowMaterial({opacity:0.28}));
  desk.rotation.x=-Math.PI/2; desk.position.y=-0.003; desk.receiveShadow=true; floor.add(desk);
  function matTexture(){
    const S=2000/MD, c=document.createElement('canvas'); c.width=Math.round(MW*S); c.height=Math.round(MD*S);
    const g=c.getContext('2d'), cm=S/100, m=3*cm, nx=Math.round(MW*100)-6, ny=Math.round(MD*100)-6;
    g.fillStyle=cssv('--mat'); g.fillRect(0,0,c.width,c.height);
    const ln=(x0,y0,x1,y1)=>{ g.beginPath(); g.moveTo(x0,y0); g.lineTo(x1,y1); g.stroke(); };
    const grid=(st,w,col)=>{ g.lineWidth=w; g.strokeStyle=cssv(col);
      for(let i=0;i<=nx;i+=st) ln(m+i*cm,m,m+i*cm,m+ny*cm); for(let i=0;i<=ny;i+=st) ln(m,m+i*cm,m+nx*cm,m+i*cm); };
    grid(1,1.3,'--mat-line2'); grid(5,2.6,'--mat-line');
    g.strokeStyle=cssv('--mat-line'); g.lineWidth=4; g.strokeRect(m,m,nx*cm,ny*cm);
    g.fillStyle=cssv('--mat-line'); g.font='600 '+Math.round(cm*1.15)+'px IBM Plex Sans, sans-serif'; g.textAlign='center'; g.textBaseline='middle';
    for(let i=0;i<=ny;i+=5){ g.save(); g.translate(c.width-m/2,m+i*cm); g.rotate(-Math.PI/2); g.fillText(i,0,0); g.restore(); }
    for(let i=5;i<=nx;i+=5){ g.save(); g.translate(m+i*cm,c.height-m/2); g.fillText(i,0,0); g.restore(); }
    const t=new THREE.CanvasTexture(c); t.colorSpace=THREE.SRGBColorSpace; t.anisotropy=ren.capabilities.getMaxAnisotropy(); return t;
  }
  const rr=new THREE.Shape(), w=MW/2, d=MD/2, q=0.018;
  rr.moveTo(-w+q,-d); rr.lineTo(w-q,-d); rr.quadraticCurveTo(w,-d,w,-d+q); rr.lineTo(w,d-q); rr.quadraticCurveTo(w,d,w-q,d);
  rr.lineTo(-w+q,d); rr.quadraticCurveTo(-w,d,-w,d-q); rr.lineTo(-w,-d+q); rr.quadraticCurveTo(-w,-d,-w+q,-d);
  const mg=new THREE.ExtrudeGeometry(rr,{depth:0.003,bevelEnabled:false,curveSegments:8}), uv=mg.attributes.uv, mp=mg.attributes.position;
  for(let i=0;i<uv.count;i++) uv.setXY(i,mp.getX(i)/MW+0.5,mp.getY(i)/MD+0.5);
  const mat=new THREE.Mesh(mg,new THREE.MeshStandardMaterial({roughness:0.82,metalness:0,envMapIntensity:0.55}));
  mat.rotation.x=-Math.PI/2; mat.position.set(MX,-0.003,0); mat.receiveShadow=true; mat.castShadow=true; floor.add(mat);
  function theme(){
    scene.background=new THREE.Color(cssv('--desk')); const dk=document.documentElement.dataset.theme==='dark';
    desk.material.opacity=dk?0.5:0.26; key.intensity=dk?2.0:2.5; ren.toneMappingExposure=dk?0.78:0.88;
    if(mat.material.map) mat.material.map.dispose(); mat.material.map=matTexture(); mat.material.needsUpdate=true; dirty=true;
  }
  theme(); window.addEventListener('themechange',theme);

  function resize(){
    const W=el.clientWidth||320, H=el.clientHeight||240, a=W/H;
    ren.setPixelRatio(Math.min(window.devicePixelRatio||1,2)); ren.setSize(W,H); cam.aspect=a; cam.updateProjectionMatrix();
    if(!moved){ const dist=(two?1.25:0.92)*Math.max(1,1.15/a); cam.position.copy(ctl.target).add(new THREE.Vector3(0.60,0.42,0.68).setLength(dist)); ctl.update(); }
    dirty=true;
  }
  const ro=new ResizeObserver(resize); ro.observe(el); resize();

  let color='#ffffff'; try{ color=localStorage.getItem('armColor2')||'#ffffff'; }catch(e){}
  const robots={}, hl={};
  // 관절을 움직이는 서보 = 그 관절의 부모 링크에 붙은 sts3215 메시 (URDF 구조)
  const LINK2JOINT={base_link:'shoulder_pan',shoulder_link:'shoulder_lift',upper_arm_link:'elbow_flex',
                    lower_arm_link:'wrist_flex',wrist_link:'wrist_roll',gripper_link:'gripper'};
  function motorJoint(o){ for(let p=o.parent;p;p=p.parent){ if(p.isURDFLink) return LINK2JOINT[p.name]||null; } return null; }
  function paint(r, side){
    r.traverse(o=>{
      if(!o.isMesh) return;
      // URDF 가 본체(3d_printed)와 서보(sts3215)를 material 이름으로 나눠 놨습니다. 교체하면 이름이 사라지니 먼저 적어 둡니다
      if(!o.userData.rc){ o.userData.m=(o.material&&o.material.name)||''; o.userData.j=motorJoint(o);
        o.material=new THREE.MeshPhysicalMaterial({metalness:0}); o.castShadow=o.receiveShadow=true; o.userData.rc=1; }
      const M=o.material;
      if(K3.motor_mat && o.userData.m===K3.motor_mat){       // 서보 케이스 — 매끈한 검은 플라스틱
        const c=(hl[side]||{})[o.userData.j];
        M.color.set(c||'#17191a'); M.roughness=0.34; M.clearcoat=0.25; M.clearcoatRoughness=0.4;
        M.emissive.set(c||'#000000'); M.emissiveIntensity=c?0.3:0; M.envMapIntensity=c?0.45:1; if(c) M.color.multiplyScalar(0.75);   // 강조색이 하얗게 뜨지 않게
      } else { M.color.set(color).multiplyScalar(0.86); M.roughness=0.5; M.clearcoat=0.12; M.clearcoatRoughness=0.55; }   // 출력물 (PLA)
    });
    dirty=true;
  }
  /* STL 은 면마다 법선이 따로라 둥근 곳이 각져 보입니다 — 35° 안쪽으로 이어진 면끼리만 법선을 평균해 모서리는 살리고 곡면은 매끈하게 */
  function smooth(geo){
    const p=geo.attributes.position.array, n=p.length/3, id=new Uint32Array(n), map=new Map(), fn=new Float32Array(n);
    geo.computeBoundingBox(); const b=geo.boundingBox, k=100000/Math.max(b.max.x-b.min.x,b.max.y-b.min.y,b.max.z-b.min.z,1e-9);
    for(let i=0;i<n;i++){ const h=(Math.round((p[3*i]-b.min.x)*k)*131072+Math.round((p[3*i+1]-b.min.y)*k))*131072+Math.round((p[3*i+2]-b.min.z)*k);
      let v=map.get(h); if(v===undefined){ v=map.size; map.set(h,v); } id[i]=v; }
    for(let i=0;i<n;i+=3){ const a=3*i, ux=p[a+3]-p[a],uy=p[a+4]-p[a+1],uz=p[a+5]-p[a+2], vx=p[a+6]-p[a],vy=p[a+7]-p[a+1],vz=p[a+8]-p[a+2];
      fn[i]=uy*vz-uz*vy; fn[i+1]=uz*vx-ux*vz; fn[i+2]=ux*vy-uy*vx; }                    // 길이 = 넓이×2 → 넓은 면이 더 크게
    const start=new Uint32Array(map.size+1); for(let i=0;i<n;i++) start[id[i]+1]++; for(let i=1;i<start.length;i++) start[i]+=start[i-1];
    const at=start.slice(), of=new Uint32Array(n); for(let i=0;i<n;i++) of[at[id[i]]++]=i-i%3;
    const out=new Float32Array(p.length), len=f=>Math.hypot(fn[f],fn[f+1],fn[f+2]), C=Math.cos(35*Math.PI/180);
    for(let i=0;i<n;i++){ const f=i-i%3, lf=len(f); let x=0,y=0,z=0;
      for(let j=start[id[i]];j<start[id[i]+1];j++){ const e=of[j];
        if(fn[f]*fn[e]+fn[f+1]*fn[e+1]+fn[f+2]*fn[e+2]>=C*lf*len(e)){ x+=fn[e]; y+=fn[e+1]; z+=fn[e+2]; } }
      const l=Math.hypot(x,y,z)||1; out[3*i]=x/l; out[3*i+1]=y/l; out[3*i+2]=z/l; }
    geo.setAttribute('normal',new THREE.BufferAttribute(out,3)); return geo;
  }
  // 매트 윗면을 팔 받침 바닥에 맞춤 — 첫 번째로 모양이 있는 링크의 아랫면
  function settle(){
    let y=Infinity; scene.updateMatrixWorld(true);
    Object.values(robots).forEach(r=>{ let base=null; r.traverse(o=>{ if(!base && o.isURDFLink && o.children.some(c=>c.isURDFVisual)) base=o; });
      if(base) base.children.filter(c=>c.isURDFVisual).forEach(c=>{ y=Math.min(y,new THREE.Box3().setFromObject(c).min.y); }); });
    if(isFinite(y)) floor.position.y=y; dirty=true;
  }
  const mgr=new THREE.LoadingManager(); let ready=false;
  mgr.onLoad=()=>{ if(!Object.keys(robots).length) return; ready=true; settle();
    Object.keys(robots).forEach(s=>{ paint(robots[s],s); robots[s].visible=true; }); };      // 다 받은 뒤에 칠해서 한 번에 보이게
  const stl={};                 // 같은 서보가 여러 번 나오므로 STL 은 한 번만 받아 같이 씁니다
  let failed=null;
  await Promise.all(sides.map(side=>new Promise(res=>{
    const loader=new URDFLoader(mgr); loader.workingPath='/urdf/'; loader.packages='/urdf';
    const other=loader.loadMeshCb;
    loader.loadMeshCb=(path,m,done)=>{
      if(!/[.]stl$/i.test(path)) return other(path,m,done);
      m.itemStart(path);
      (stl[path]=stl[path]||new STLLoader().loadAsync(path).then(smooth))
        .then(g=>done(new THREE.Mesh(g,new THREE.MeshStandardMaterial())), e=>done(null,e)).finally(()=>m.itemEnd(path));
    };
    loader.load(K3.urdf, r=>{
      // URDF 는 Z-up / X-forward. -90° 눕히면 URDF X → three X(앞), URDF Y → three -Z(왼쪽)
      const v=views[side]||{x:0,y:0,yaw_deg:0};
      r.rotation.set(-Math.PI/2, 0, (v.yaw_deg||0)*Math.PI/180);
      r.position.set(v.x||0, 0, -(v.y||0));
      r.visible=ready; robots[side]=r; scene.add(r); res();
    }, undefined, e=>{ console.error(e); failed=e; res(); });
  })));
  // 화면에서 떨어져 나가면(단계 이동·다시 그리기) 렌더 루프를 멈추고 WebGL 컨텍스트를 돌려줍니다.
  // 안 그러면 브라우저 한도(약 16개)를 넘어 오래된 3D 가 검게 죽습니다.
  function dispose(){ ro.disconnect(); window.removeEventListener('themechange',theme); envRT.dispose(); ren.dispose(); try{ ren.forceContextLoss(); }catch(e){} }
  if(!Object.keys(robots).length){ dispose(); ren.domElement.remove(); throw failed||new Error('URDF'); }
  (function anim(){
    if(!ren.domElement.isConnected){ dispose(); return; }
    requestAnimationFrame(anim); ctl.update();
    if(dirty){ dirty=false; ren.render(scene,cam); }      // 팔·시점이 바뀐 때만 그립니다 (그림자까지 매번 그리지 않게)
  })();
  return {
    // 모터 강조: {관절: '#rrggbb' | null} — 진단 결과·캘리브레이션 진행 표시용
    highlight(side, map){ hl[side]=map||{}; if(robots[side] && ready) paint(robots[side], side); },
    setColor(hex){ color=hex; try{ localStorage.setItem('armColor2',hex); }catch(e){} if(ready) Object.keys(robots).forEach(s=>paint(robots[s],s)); },
    update(side, joints){
      const r=robots[side]; if(!r) return;
      for(const j in joints){
        const jt=r.joints&&r.joints[(K3.map&&K3.map[j])||j], v=joints[j];
        if(!jt || v==null) continue;
        let a;
        if(j==='gripper'){
          const g=K3.gripper, lo=g?g.lo:(jt.limit?jt.limit.lower:0), hi=g?g.hi:(jt.limit?jt.limit.upper:1);
          a=lo+(hi-lo)*(v/100);
        }
        else a=((K3.sign&&K3.sign[j])||1)*v*K3.scale;
        if(jt.setJointValue(a)) dirty=true;
      }
    }
  };
};
