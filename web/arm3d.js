
window.mountArm3D = async function(el, sides, views, K3){
  // K3 = 서버 kind3d(): 기종별 URDF, lerobot 관절 → URDF 관절 이름, 단위 → rad (없으면 SO-ARM101)
  K3=K3||{urdf:'/urdf/so101.urdf', scale:Math.PI/180, map:{}, sign:{}, gripper:null, motor_mat:'sts3215'};
  const THREE=await import('three');
  const {OrbitControls}=await import('three/addons/controls/OrbitControls.js');
  const URDFLoader=(await import('urdf-loader')).default;
  const scene=new THREE.Scene(); scene.background=new THREE.Color(0x0a0d10);
  const cam=new THREE.PerspectiveCamera(50,1,0.01,10);
  const zoom=sides.length>1?1.7:1.0;
  // 팔은 0 자세에서 앞(+X)으로 뻗으므로 한팔이면 시선을 조금 앞으로 (끝이 잘리지 않게)
  const fx=sides.length>1?0:0.12;
  cam.position.set(0.4*zoom+fx,0.38*zoom,0.5*zoom);
  const ren=new THREE.WebGLRenderer({antialias:true}); el.appendChild(ren.domElement);
  const ctl=new OrbitControls(cam,ren.domElement); ctl.target.set(fx,0.1,0);
  scene.add(new THREE.HemisphereLight(0xffffff,0x223344,1.1));
  const dl=new THREE.DirectionalLight(0xffffff,1.2); dl.position.set(1,2,1); scene.add(dl);
  scene.add(new THREE.GridHelper(sides.length>1?1.6:1, sides.length>1?32:20, 0x28303a, 0x1b222a));
  function resize(){ const w=el.clientWidth||320, h=el.clientHeight||240; ren.setSize(w,h); cam.aspect=w/h; cam.updateProjectionMatrix(); }
  new ResizeObserver(resize).observe(el); resize();
  let color='#ffffff'; try{ color=localStorage.getItem('armColor2')||'#ffffff'; }catch(e){}
  const robots={}, hl={};
  // 관절을 움직이는 서보 = 그 관절의 부모 링크에 붙은 sts3215 메시 (URDF 구조)
  const LINK2JOINT={base_link:'shoulder_pan',shoulder_link:'shoulder_lift',upper_arm_link:'elbow_flex',
                    lower_arm_link:'wrist_flex',wrist_link:'wrist_roll',gripper_link:'gripper'};
  function motorJoint(o){ for(let p=o.parent;p;p=p.parent){ if(p.isURDFLink) return LINK2JOINT[p.name]||null; } return null; }
  function paint(r, side){
    r.traverse(o=>{
      if(!o.isMesh) return;
      if(!o.userData.rc){ o.userData.m=(o.material&&o.material.name)||''; o.userData.j=motorJoint(o);
        o.material=new THREE.MeshStandardMaterial({metalness:0.15,roughness:0.55}); o.userData.rc=1; }
      if(K3.motor_mat && o.userData.m===K3.motor_mat){
        const c=(hl[side]||{})[o.userData.j];
        o.material.color.set(c||'#1a1a1a'); o.material.roughness=0.35;
        o.material.emissive.set(c||'#000000'); o.material.emissiveIntensity=c?0.5:0;
      } else o.material.color.set(color);
    });
  }
  const mgr=new THREE.LoadingManager(); mgr.onLoad=()=>Object.keys(robots).forEach(s=>paint(robots[s],s));
  await Promise.all(sides.map(side=>new Promise(res=>{
    const loader=new URDFLoader(mgr); loader.workingPath='/urdf/'; loader.packages='/urdf';
    loader.load(K3.urdf, r=>{
      const v=views[side]||{x:0,y:0,yaw_deg:0};
      r.rotation.set(-Math.PI/2, 0, (v.yaw_deg||0)*Math.PI/180);
      r.position.set(v.x||0, 0, -(v.y||0));
      robots[side]=r; scene.add(r); res();
    }, undefined, e=>{ console.error(e); res(); });
  })));
  // 화면에서 떨어져 나가면(단계 이동·다시 그리기) 렌더 루프를 멈추고 WebGL 컨텍스트를 돌려줍니다.
  // 안 그러면 브라우저 한도(약 16개)를 넘어 오래된 3D 가 검게 죽습니다.
  let alive=false;
  (function anim(){
    const on=ren.domElement.isConnected;
    if(alive && !on){ ren.dispose(); try{ ren.forceContextLoss(); }catch(e){} return; }
    if(on) alive=true;
    requestAnimationFrame(anim); ctl.update(); ren.render(scene,cam);
  })();
  return {
    // 모터 강조: {관절: '#rrggbb' | null} — 진단 결과·캘리브레이션 진행 표시용
    highlight(side, map){ hl[side]=map||{}; if(robots[side]) paint(robots[side], side); },
    update(side, joints){
      const r=robots[side]; if(!r) return;
      for(const j in joints){
        const jt=r.joints&&r.joints[(K3.map&&K3.map[j])||j], v=joints[j];
        if(!jt || v==null) continue;
        if(j==='gripper'){
          const g=K3.gripper, lo=g?g.lo:(jt.limit?jt.limit.lower:0), hi=g?g.hi:(jt.limit?jt.limit.upper:1);
          jt.setJointValue(lo+(hi-lo)*(v/100));
        }
        else jt.setJointValue(((K3.sign&&K3.sign[j])||1)*v*K3.scale);
      }
    }
  };
};
