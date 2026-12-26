// The releases once more with every step after them kept: which particles leave, for how long and how far, every touch
// with its speed, and in how many pieces the body is drawn. One line of JSON for each run, added up by bare.py.

extern "C" { fn drawn_pieces(places:*const f64,spacing:f64)->i32; }
fn pieces(x:&[V],spacing:f64)->i32{ assert!(x.len()==250); unsafe{drawn_pieces(x.as_ptr().cast::<f64>(),spacing)} }
/// every step of these starts is drawn, whatever happens in it
const EVERY:[u64;2]=[8,9];
/// what one run left: for each step the places, the middle's height and upward speed, the particles away, the speeds of
/// these, and whether the soft landing pushed; the steps before which a tap came; how often the limit of every speed acted
#[derive(Clone)] struct Log{ on:bool, u0:f64, m0:f64, x:Vec<Vec<V>>, mid:Vec<[f64;2]>, away:Vec<Vec<usize>>, fast:Vec<Vec<f64>>, soft:usize, over:[usize;2], taps:Vec<usize>, back:Vec<[f64;3]>, now:[f64;3] }
impl Log{ fn new(h:&Hand)->Log{ Log{on:h.floor,u0:mean(&h.v)[1],m0:mean(&h.x)[1],x:vec![],mid:vec![],away:vec![],fast:vec![],soft:0,over:[0;2],taps:vec![],back:vec![],now:[0.0;3]} }
 fn add(&mut self,h:&Hand,over:usize){ let l=loose(&h.x); self.fast.push(l.iter().map(|&i|h.v[i].iter().map(|c|c*c).sum::<f64>().sqrt()).collect()); self.away.push(l); self.mid.push([mean(&h.x)[1],mean(&h.v)[1]]); self.x.push(h.x.clone()); self.back.push(self.now); self.soft+=usize::from(h.soft); self.over[0]+=usize::from(over>0); self.over[1]+=over; } }
/// distance of particle `i` from the nearest one of the largest group
fn from_body(x:&[V],away:&[usize],i:usize)->f64{ (0..x.len()).filter(|j|!away.contains(j)).map(|j|(0..3).map(|c|(x[i][c]-x[j][c]).powi(2)).sum::<f64>()).fold(f64::MAX,f64::min).sqrt() }
/// a list as JSON
fn list<T:std::fmt::Display>(of:impl IntoIterator<Item=T>)->String{ format!("[{}]",of.into_iter().map(|t|t.to_string()).collect::<Vec<_>>().join(",")) }
impl Log{
 /// the steps a body comes down to the floor in, as `Hand::touches` counts them
 fn landings(&self)->Vec<usize>{ let mut on=self.on; let mut out=vec![]; for (n,x) in self.x.iter().enumerate(){ let f=low(x)<0.01; if f&&!on {out.push(n);} on=f; } out }
 /// the steps in which the surface is drawn: all without taps and in the starts of EVERY; else the windows
 fn windows(&self,lands:&[usize])->Vec<bool>{ let n=self.x.len(); if self.taps.is_empty() {return vec![true;n];} let mut d=vec![false;n]; let mut set=|a:usize,b:usize|for k in a..=b.min(n-1){d[k]=true;};
  set(0,59); for &t in lands.iter().chain(&self.taps){set(t.saturating_sub(5),t+15);} for (t,a) in self.away.iter().enumerate(){ if !a.is_empty(){set(t,t+12);} } d }
 fn told(&self,scene:&str,h:&Hand,seed:u64)->String{
  let n=self.x.len(); assert!(n>0&&self.mid.len()==n&&self.away.len()==n); let lands=self.landings(); let window=self.windows(&lands); let all=EVERY.contains(&seed);
  // drawn: 1 where it is one piece at 1 cm or at 0.5 cm, 0 where at neither, 2 where it was not looked at
  let (mut drawn,mut coarse)=(vec![2u8;n],0); for k in 0..n { if window[k]||all { let one=pieces(&self.x[k],1.0)==1; coarse+=usize::from(!one); drawn[k]=u8::from(one||pieces(&self.x[k],0.5)==1); } }
  let broken:Vec<usize>=(0..n).filter(|&k|drawn[k]==0).collect(); let (inside,outside):(Vec<usize>,Vec<usize>)=broken.iter().partition(|&&k|window[k]);
  let most=|a:usize,b:usize|self.away[a..b].iter().map(Vec::len).max().unwrap_or(0); let first=lands.first().copied().unwrap_or(n);
  let down=|t:usize|if t==0{-self.u0}else{-self.mid[t-1][1]};
  let touch=lands.iter().enumerate().map(|(i,&t)|{ let end=lands.get(i+1).copied().unwrap_or(n); let flat=self.x[t..n.min(t+40)].iter().map(|x|tall(x)).fold(f64::MAX,f64::min); format!("[{t},{:.4},{},{},{:.4}]",down(t),most(t,end),broken.iter().filter(|&&b|(t..end).contains(&b)).count(),flat) });
  // the largest speed downward until the middle goes up after the first touch, and the highest it gets before the next
  let turn=(first..n).find(|&k|self.mid[k][1]>0.0).unwrap_or(n); let fastest=self.mid[..turn].iter().map(|m|-m[1]).fold(-self.u0,f64::max);
  let rebound=(turn<n).then(||self.mid[turn..lands.get(1).copied().unwrap_or(n).max(turn+1)].iter().map(|m|m[0]).fold(f64::MIN,f64::max));
  // every time a particle is away: number, first step, steps, largest distance, speed after the step it left in, back or not
  let mut times=vec![]; for i in 0..250 { let mut k=0; while k<n { if let Some(at)=self.away[k].iter().position(|&a|a==i) { let from=k; let mut far=0.0f64; while k<n&&self.away[k].contains(&i) {far=far.max(from_body(&self.x[k],&self.away[k],i)); k+=1;} times.push(format!("[{i},{from},{},{far:.4},{:.4},{}]",k-from,self.fast[from][at],u8::from(k<n))); } else {k+=1;} } }
  let mut row=0; let mut longest=0; for a in &self.away { row=if a.is_empty(){0}else{row+1}; longest=longest.max(row); }
  format!("{{\"pull\":{},\"scene\":\"{scene}\",\"start\":{seed},\"body\":\"{}\",\"steps\":{n},\"on_floor\":{},\"top\":{:.4},\"at\":[{:.4},{:.4}],\"touches\":{},\"before\":[{},{}],\"most\":{},\"over\":{},\"end\":{},\"longest\":{longest},\"drawn\":{},\"coarse\":{coarse},\"broken\":{},\"outside\":{},\"fastest\":{fastest:.4},\"rebound\":{},\"rest\":{:.4},\"times\":{},\"soft\":{},\"limit\":[{},{}]}}",
   way().0,if h.whole{"whole"}else{"band"},self.on,self.m0+if self.u0>0.0{self.u0*self.u0/(2.0*G)}else{0.0},self.m0,self.u0,list(touch),most(0,first),broken.iter().filter(|&&b|b<first).count(),most(0,n),self.away.iter().filter(|a|a.len()>2).count(),self.away[n-1].len(),drawn.iter().filter(|&&d|d<2).count(),list(inside),list(outside),rebound.map_or("null".into(),|r|format!("{r:.4}")),tall(&self.x[n-1]),list(times),self.soft,self.over[0],self.over[1])
 }
}
/// the scene that is recorded, if one is, and where to
static FILM:std::sync::OnceLock<(String,String)>=std::sync::OnceLock::new();
fn film(h:&Hand,g:&Log,scene:&str,seed:u64,out:&str){
  let past=&h.past; assert!(!past.is_empty()&&past.len()<=61); let gone=past.len()-1; let name=format!("pull{:.0}-{}-{seed:03}",way().0,if h.whole{"whole"}else{"band"});
  std::fs::create_dir_all(out).expect("dir"); let mut f=std::io::BufWriter::new(std::fs::File::create(format!("{out}/{name}.f32")).expect("file"));
  for x in past{centimetres(&mut f,x);} for (x,b) in g.x.iter().zip(&g.back){ centimetres(&mut f,&x.iter().map(|p|[0,1,2].map(|c|p[c]+b[c])).collect::<Vec<V>>()); } f.flush().expect("write");
  let still=h.rest.map(|r|gone+g.taps.last().copied().unwrap_or(0)+r); let forces=moves().iter().map(|(n,on,what)|format!("  {{\"name\": \"{n}\", \"on\": {on}, \"what\": \"{what}\"}}")).collect::<Vec<_>>().join(",\n");
  let away=g.away.iter().enumerate().filter(|a|!a.1.is_empty()).map(|(n,a)|format!("  {{\"frame\": {}, \"particles\": {}}}",gone+1+n,list(a))).collect::<Vec<_>>().join(",\n");
  std::fs::write(format!("{out}/{name}.json"),format!("{{\n \"file\": \"{name}.f32\",\n \"frames\": {},\n \"start\": {seed},\n \"pull_toward_middle_per_s2\": {},\n \"scene\": \"{scene}\",\n \"let_go_frame\": {gone},\n \"let_go_s\": {:.4},\n \"tap_frames\": {},\n \"at_rest_frame\": {},\n \"at_rest_s\": {},\n \"hand\": \"{} up and down, no soft landing\",\n \"forces\": [\n{forces}\n ],\n \"frames_with_particles_away\": [\n{away}\n ],\n \"most_particles_away\": {}\n}}\n",past.len()+g.x.len(),way().0,gone as f64/60.0,list(g.taps.iter().map(|t|gone+t)),still.map_or("null".into(),|s|s.to_string()),still.map_or("null".into(),|s|format!("{:.4}",s as f64/60.0)),if h.whole{"whole damping"}else{"damping by the band"},h.away)).expect("write");
  println!("FILM {name}: {} frames, {scene}",past.len()+g.x.len());
}
/// a body over the floor with nothing beside its weight: the middle's speed changes by the weight's share alone
fn falls(all:&mut All,held:&Hand){
  let mut h=held.copy(held.name.clone()); let (mut steps,mut off)=(0,0.0f64);
  while low(&h.x)>0.12 { let u=mean(&h.v); all.step(&mut h,None,"falls by itself"); let v=mean(&h.v); for c in 0..3 {off=off.max((v[c]-u[c]+if c==1{G*DT}else{0.0}).abs());} steps+=1; }
  println!("FALLS start {}: {steps} steps, off by at most {off:.2e} m/s a step",h.name); assert!(steps>=5&&off<=1e-12,"the fall is not the weight's");
}
/// every particle's speed changed by the same amount, so that the middle has `to` where it is given
fn set(h:&Hand,to:[Option<f64>;3])->Hand{ let mut out=h.copy(h.name.clone()); out.past.clone_from(&h.past); let u=mean(&h.v); for v in &mut out.v{for c in 0..3{ if let Some(t)=to[c]{v[c]+=t-u[c];} }} out }
fn bare(all:&mut All,rest:&Hand,start:&dyn Fn(String)->Hand,seed:u64,picks:&[Option<usize>],one:Option<&str>){
  let want=|row:&str|one.is_none_or(|o|o==row)&&FILM.get().is_none_or(|f|f.0.starts_with(row)||f.0.starts_with(&format!("pull {row}, ")));
  let name=format!("{seed:02}"); let mut rows=0;
  { let one=pieces(&rest.x,1.0); let mut two=rest.x.clone(); let m=mean(&two); for p in &mut two{ if p[0]>m[0]{p[0]+=0.6;} } let two=pieces(&two,1.0); println!("PLANT start {name}: the body {one} piece, half of it moved away {two}"); assert!(one==1&&two==2); }
  let held_at=|all:&mut All,high:f64|{ let mut h=start(name.clone()); let m=mean(&h.x); for _ in 0..180{all.step(&mut h,Some([m[0],high+G/45.0,m[2]]),"held for the release");} assert!((mean(&h.x)[1]-high).abs()<0.01); h };
  { let h=held_at(all,0.49); falls(all,&h); }
  // thrown: the ladder's throws at 2.2 m/s, and four at the speeds a hand reaches, each with the middle's speed set
  let t=PAGE; let thrown:Vec<(String,f64,V)>=[0.43,0.49].iter().flat_map(|&h|[("down",[0.0,-t,0.0]),("up",[0.0,t,0.0]),("up and one axis",[t,t,0.0]),("up and both axes",[t,t,t]),("one axis",[t,0.0,0.0]),("both axes level",[t,0.0,t])].map(|(d,to)|(format!("ladder {h:.2} m, {d}, 2.2 m/s"),h,to)))
   .chain([(0.34,-2.2),(0.41,-2.2),(0.43,0.93),(0.43,-1.6)].map(|(h,v):(f64,f64)|(format!("set {h:.2} m, {} {:.2} m/s",if v<0.0{"down"}else{"up"},v.abs()),h,[0.0,v,0.0]))).collect();
  for (row,high,to) in &thrown { if !want(row){continue;} let h=held_at(all,*high); let mut h=set(&h,to.map(Some)); for v in &mut h.v{for c in v{*c=c.clamp(-CUT,CUT);}} runs(all,&h,row,seed); rows+=1; }
  // the page's three releases
  let ways:[(&str,[Option<f64>;3]);3]=[("as it is",[None;3]),("2.2 level",[Some(t),None,None]),("2.2 level on both axes",[Some(t),None,Some(t)])];
  if ["R1","R2","R3 from rest","R3 from the top"].iter().any(|r|ways.iter().any(|w|want(&format!("{r}, {}",w.0)))) {
   let mut held=start(name.clone()); let m=mean(&held.x); for _ in 0..180{all.step(&mut held,Some([m[0],TOP,m[2]]),"held for the release");}
   let mut up=start(name.clone()); let mut n=0; let met=loop { let was=mean(&up.v)[1]; all.step(&mut up,Some([m[0],TOP,m[2]]),"led up for the release"); n+=1; let (h,u)=(mean(&up.x)[1],mean(&up.v)[1]); if u>0.0&&h+u*u/(2.0*G)>=0.487 {break true;} if was>0.0&&u<=0.0&&!up.floor {break false;} assert!(n<600,"never up"); };
   let mut top=up.copy(name.clone()); top.past.clone_from(&up.past); let mut fly=0; while mean(&top.v)[1]>0.0 {all.step(&mut top,None,"to the highest point"); fly+=1; assert!(fly<120);}
   println!("LED R2 start {name}: let go after {n} steps, {}, middle at {:.4} m going {:.4} m/s, highest {:.4} m after {fly} steps",if met{"the top comes to 0.487 m"}else{"at the highest point"},mean(&up.x)[1],mean(&up.v)[1],mean(&top.x)[1]);
   let led=|all:&mut All,from:&Hand,what:&str|{ let mut h=from.copy(name.clone()); h.past.clone_from(&from.past); let mut g=TOP; let mut n=0; loop { g-=GOAL*DT; all.step(&mut h,Some([m[0],g,m[2]]),"led down for the release"); n+=1; let fast=mean(&h.v)[1]<=-PAGE; if fast||low(&h.x)<0.01 { println!("LED {what} start {name}: let go after {n} steps, {}, middle at {:.4} m going {:.4} m/s",if fast{"at 2.2 m/s"}else{"at the floor"},mean(&h.x)[1],mean(&h.v)[1]); return h; } assert!(n<600,"never down"); } };
   let (a,b)=(led(all,&held,"R3 from rest"),led(all,&top,"R3 from the top"));
   for (r,h) in [("R1",&held),("R2",&up),("R3 from rest",&a),("R3 from the top",&b)] { for (w,to) in ways { let row=format!("{r}, {w}"); if !want(&row){continue;} let h=set(h,to); let (cut,..)=cut_at(&h,"the middle"); let mut cut=cut; cut.past.clone_from(&h.past); runs(all,&cut,&row,seed); rows+=1; } }
  }
  let pulls=pulls();
  for ((row,_,go),pick) in ROWS.iter().zip(picks) { if !want(row){continue;} rows+=1; match pick.and_then(|n|spin(all,rest,pulls[n],&[*go],&format!("pulling {row}")).remove(0)) { Some((_,h))=>let_go(all,&h,row,seed), None=>{ println!("NEVER {row}, start {name}: the middle does not come there by the pull tried"); if let Some((to,_))=BARE.get() {writeln!(to.lock().expect("one thread"),"{{\"pull\":{},\"never\":\"{row}\",\"start\":{seed},\"body\":\"{}\"}}",way().0,if rest.whole{"whole"}else{"band"}).expect("write");} } } }
  if ACROSS.iter().any(|a|want(a.0)) { let mut held=start(name.clone()); let m=mean(&held.x); for _ in 0..180{all.step(&mut held,Some([m[0],TOP,m[2]]),"held for the pull");}
   for (row,far,wait,legs) in ACROSS { if !want(row){continue;} rows+=1; let h=across(all,&held,m,row,far,wait,legs); let_go(all,&h,row,seed); } }
  println!("START {name}: {rows} rows");
}
/// one row: without taps, then with taps from above and from any side at eight clocks
fn runs(all:&mut All,h:&Hand,row:&str,seed:u64){
  let m=mean(&h.x); let at:Vec<V>=h.x.iter().map(|x|[0,1,2].map(|c|x[c]-m[c])).collect();
  for (taps,clock) in std::iter::once(("none",0)).chain(["above","any side"].into_iter().flat_map(|taps|(0..8).map(move |c|(taps,c)))) { let mut h2=h.copy(h.name.clone()); h2.past.clone_from(&h.past); h2.w.at.clone_from(&at); after(all,&mut h2,&format!("{row}, taps {taps}, clock {clock}"),taps,seed,clock); }
}
