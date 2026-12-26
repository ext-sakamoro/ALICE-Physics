//! The five sizes of the step over the hard throws of the held body, one step of 1/60 s. The body's pull toward its middle
//! and two of the things that act on it are taken from anywhere among the arguments: `--pull 85|75|95|58`,
//! `--brake on|off` and `--free-limit on|off`. With none of them it is pull 85 with both on, and every line is the one the
//! program gave before it had them. `--brake off` takes the soft landing out of every step, held or free. `--free-limit
//! off` takes the limit of 4.2 m/s on every particle's speed out of the steps without a hand; held it stays.
#[path = "../../../tests/fluid_f64/ball.rs"] mod ball;
#[path = "reference.rs"] mod reference;
#[path = "quick_step.rs"] mod quick_step;
use quick_step::{whole::{Law as Step,Body}, Scene}; use reference::{Floor, KERNEL, LOW, SPACING, REST, V, mass, lattice_squares};
use std::io::Write;
const DT:f64=1.0/60.0; const G:f64=7.6; const SOFT:f64=1.5; const CUT:f64=4.2;
const LIMITS:[f64;5]=[5.0,8.0,KERNEL,KERNEL,24.0];
const SIZES:[&str;5]=["place","speed","corrections","push","bonds"];
/// the pull toward the middle (1/s^2), whether the soft landing acts and whether the limit of every speed acts without a
/// hand, set once before the first step
static WAY:std::sync::OnceLock<(f64,bool,bool)>=std::sync::OnceLock::new();
/// whether a switch was given: only then the lines about them are printed
static TOLD:std::sync::OnceLock<bool>=std::sync::OnceLock::new();
fn way()->(f64,bool,bool){ *WAY.get().expect("set at the start") }
fn gains()->V{ let (g,..)=way(); [g,0.55*g,g] }
/// the arguments without the three switches; anything not listed ends the program
fn arguments()->Vec<String>{
  let (mut pull,mut brake,mut limit)=(None,None,None); let mut rest=vec![]; let mut given=std::env::args();
  while let Some(a)=given.next() { match a.as_str() {
    "--pull"=>{ let v=match given.next().as_deref(){Some("85")=>85.0,Some("75")=>75.0,Some("95")=>95.0,Some("58")=>58.0,other=>panic!("--pull takes 85, 75, 95 or 58, not {other:?}")}; assert!(pull.replace(v).is_none(),"--pull twice"); }
    "--brake"=>{ let v=match given.next().as_deref(){Some("on")=>true,Some("off")=>false,other=>panic!("--brake takes on or off, not {other:?}")}; assert!(brake.replace(v).is_none(),"--brake twice"); }
    "--free-limit"=>{ let v=match given.next().as_deref(){Some("on")=>true,Some("off")=>false,other=>panic!("--free-limit takes on or off, not {other:?}")}; assert!(limit.replace(v).is_none(),"--free-limit twice"); }
    other=>{ assert!(!other.starts_with("--"),"no switch {other}"); rest.push(a); } } }
  let told=pull.is_some()||brake.is_some()||limit.is_some(); let of=(pull.unwrap_or(85.0),brake.unwrap_or(true),limit.unwrap_or(true)); TOLD.set(told).expect("set once"); WAY.set(of).expect("set once");
  if told { let word=|on:bool|if on{"on"}else{"off"}; println!("WAY pull {} brake {} free limit {}",of.0,word(of.1),word(of.2)); for (name,on,what) in moves() { println!("MOVES {name}: {}, {what}",if on{"on"}else{"off"}); } }
  rest
}
/// everything in this program that changes a speed or a place, whether it acts in this run, and how
fn moves()->Vec<(&'static str,bool,String)>{ let ([a,b,_],(_,soft,free))=(gains(),way()); vec![
  ("weight",true,format!("{G} m/s^2 down")),
  ("the fluid's step",true,"pressure in four passes, the floor's push, a stop at the floor, viscosity 1.0, cohesion 0.01".into()),
  ("pull toward the middle",true,format!("{a} 1/s^2 level, {b} upright, on every particle in every step")),
  ("hand",true,"only while held: 45 1/s^2 of the way from the middle to the goal, damping 6.7 1/s, upright by the share of height in the body band and whole in the body whole, at most 15 m/s^2 on each axis".into()),
  ("soft landing",soft,format!("held and free: an upward push of at most 15 m/s^2 on the falling body, for {SOFT} m/s at the touch; it begins when 10 m/s^2 are needed and ends when the body rises or its lowest particle is under 1 cm")),
  ("ground resistance",true,"held and free: level only, at most 10 1/s of the middle's speed, by the floor's push over the weight".into()),
  ("limit of every speed, held",true,format!("{CUT} m/s on each axis, each particle, after hand and pull, before the fluid's step")),
  ("limit of every speed, free",free,format!("the same {CUT} m/s in the steps without a hand; the lines LIMIT count where a speed is over it, on or off")),
  ("cut at letting go",true,format!("{PAGE} m/s on each axis, once, only in the scenes let go from a pull; the line of the run names its form")),
  ("speed given at letting go",true,"only in the thrown scenes: every particle gets the scene's speed in place of the middle's, at most 4.2 m/s on each axis at that moment".into()),
  ("taps",true,"only in the scenes with taps: 2.6 m/s through the tapped point, less with the distance from the line, 0 at 0.13 m, and 0.15 of it upward".into()),
  ("level pull back into the page's range",false,"on the page after a release, at most 15 m/s^2 with its own level damping of 6.7 1/s, never up or down; not in this program".into()),
  ("level guard at the page's edge",false,"on the page, at most 15 m/s^2, and it weakens a tap that would send the body out; not in this program".into()),
  ("moved back",true,"the whole body by a multiple of 2 m level when it is over 2 m from the origin, in the scenes with taps; no speed changes".into()),
 ] }
struct Rng(u64);
impl Rng{ fn next(&mut self)->f64{ self.0=self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); (self.0>>33) as f64/(1u64<<31) as f64-0.5 } }
fn mean(v:&[V])->V{[0,1,2].map(|c|v.iter().map(|p|p[c]).sum::<f64>()/v.len() as f64)}
fn low(x:&[V])->f64{x.iter().map(|p|p[1]).fold(f64::MAX,f64::min)}
fn l0(x:&[V])->f64{low(x)}
fn share(x:&[V])->f64{ let mut y:Vec<f64>=x.iter().map(|p|p[1]).collect(); y.sort_by(f64::total_cmp); let z=y[..13].iter().sum::<f64>()/13.0; let u=((z-0.018)/0.05).clamp(0.0,1.0); u*u*(3.0-2.0*u) }
#[derive(Clone)] struct Top{ value:f64,axis:usize,start:String,step:usize,x:Vec<V>,v:Vec<V>,over:usize,steps:usize }
impl Hand{ fn copy(&self,name:String)->Hand{ Hand{x:self.x.clone(),v:self.v.clone(),load:self.load,soft:self.soft,whole:self.whole,n:self.n,touches:self.touches,floor:self.floor,name,row:0,free:0,after:0.0,slow:0,rest:None,away:0,q:Quiet::default(),w:Whence::default(),past:vec![],log:None} }
 fn input(&mut self){ self.free=0; self.after=0.0; self.slow=0; self.rest=None; self.q=Quiet::default(); } }
fn tap(h:&mut Hand,o:V,to:V){ h.input(); for i in 0..250{ let o=[0,1,2].map(|c|h.x[i][c]-o[c]); let al=(0..3).map(|c|o[c]*to[c]).sum::<f64>(); let e=(0..3).map(|c|(o[c]-al*to[c]).powi(2)).sum::<f64>().sqrt(); if e<0.13{let f=2.6*(1.0-e/0.13); for c in 0..3{h.v[i][c]+=to[c]*f;} h.v[i][1]+=0.15*f;} } }
struct Hand{ x:Vec<V>,v:Vec<V>,load:f64,soft:bool,whole:bool,n:usize,touches:usize,floor:bool,name:String,row:usize,free:usize,after:f64,slow:usize,rest:Option<usize>,away:usize,q:Quiet,w:Whence,past:Vec<Vec<V>>,log:Option<Box<Log>> }
/// where the particles were at letting go, seen from the middle, and which were away when the most were
#[derive(Clone,Default)] struct Whence{ at:Vec<V>, loose:Vec<usize>, step:usize }
#[derive(Clone,Default)] struct Quiet{ topstep:usize, e0:f64, emax:f64, estep:usize, soft:usize, at:[Vec<V>;4], tall:Vec<f64>, still:Option<usize> }
/// energy per kg, the pull toward the middle in it
fn energy(x:&[V],v:&[V])->f64{ let m=mean(x); let k=gains(); x.iter().zip(v).map(|(x,v)|(0..3).map(|c|v[c]*v[c]/2.0+k[c]*(x[c]-m[c]).powi(2)/2.0).sum::<f64>()+G*x[1]).sum::<f64>()/x.len() as f64 }
/// the height under which 95 % of the particles are
fn tall(x:&[V])->f64{ let mut y:Vec<f64>=x.iter().map(|p|p[1]).collect(); y.sort_by(f64::total_cmp); y[237] }
struct Rung{ scene:String, starts:usize, any:usize, over:usize, most:usize, end:usize, row:usize }
struct Calm{ scene:String, top:(f64,usize,String), still:Vec<usize>, never:usize, ratio:(f64,f64,f64,usize,String), at:[Vec<V>;4], soft:usize, more:usize }
/// one tap as it was given: before it, after it, and what the last step left
struct Tapped{ step:usize, x:Vec<V>, before:Vec<V>, after:Vec<V>, load:f64, density:Vec<f64> }
/// one step taken apart: places and speeds before it (a tap already in the speeds), what each term gave each particle's
/// speed, places and speeds after it, the largest place and speed met on the way. The terms: drag of the floor, pull to the middle, soft landing, the cut at CUT,
/// weight, then the step's own eleven
struct Apart{ x:Vec<V>, v:Vec<V>, terms:Vec<[V;16]>, after:[Vec<V>;2], load:f64, density:Vec<f64>, most:[f64;2] }
/// the taps of one run, which particles were away after each step, and with `tell` every step taken apart
#[derive(Default)] struct Trace{ taps:Vec<Tapped>, away:Vec<Vec<usize>>, tell:bool, steps:Vec<Apart>, sum:u64, rest:Option<usize>, changed:[usize;2] }
fn fold(mut sum:u64,of:&[V])->u64{ for c in of.iter().flatten(){ for b in c.to_le_bytes(){ sum=(sum^u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3); } } sum }
struct All{ tell:bool, past:Vec<Vec<V>>, hand:Vec<[V;5]>, trace:Option<Trace>, density:Vec<f64>, rungs:Vec<Rung>, law:Step, tops:Vec<(String,Vec<Top>,usize,usize,usize)>, lowest:f64, missed:usize, over:Vec<(String,[[usize;4];2])>, quiet:Vec<(String,f64,Vec<usize>,usize)>, calm:Vec<Calm>, middle:Vec<(String,[f64;3],String)>, torn:Vec<(String,usize,usize,usize,usize,usize,usize,std::collections::BTreeSet<String>)> }
/// sizes of the groups linked by less than the kernel, the largest first
fn groups(x:&[V])->Vec<usize>{ let mut left:Vec<usize>=(0..x.len()).collect(); let mut out=vec![]; while let Some(f)=left.pop(){ let mut open=vec![f]; let mut n=0; while let Some(a)=open.pop(){ n+=1; left.retain(|&b|{ let d=[0,1,2].map(|c|x[a][c]-x[b][c]); let near=d[0]*d[0]+d[1]*d[1]+d[2]*d[2]<KERNEL*KERNEL; if near{open.push(b);} !near}); } out.push(n);} out.sort_by(|a,b|b.cmp(a)); out }
/// the particles outside the largest group
fn loose(x:&[V])->Vec<usize>{ let mut left:Vec<usize>=(0..x.len()).collect(); let mut all:Vec<Vec<usize>>=vec![]; while let Some(f)=left.pop(){ let mut open=vec![f]; let mut of=vec![]; while let Some(a)=open.pop(){ of.push(a); left.retain(|&b|{ let d=[0,1,2].map(|c|x[a][c]-x[b][c]); let near=d[0]*d[0]+d[1]*d[1]+d[2]*d[2]<KERNEL*KERNEL; if near{open.push(b);} !near}); } all.push(of); } all.sort_by_key(|g|std::cmp::Reverse(g.len())); let mut out=all[1..].concat(); out.sort_unstable(); out }
impl All{
 fn step(&mut self,h:&mut Hand,goal:Option<V>,scene:&str){
  let (x,mut v)=(h.x.clone(),h.v.clone()); let (m,u)=(mean(&x),mean(&v));
  let s=if h.whole{1.0}else{share(&x)}; let mut a=[0.0;3];
  if let Some(g)=goal { for k in 0..3 { let d=if k==1{s}else{1.0}; a[k]=((g[k]-m[k])*45.0-d*6.7*u[k]).clamp(-15.0,15.0); } }
  // the largest speed of the middle over the floor by itself: level, down, up
  if l0(&x)>=0.01 { let at=match self.middle.iter().position(|t|t.0==scene){Some(a)=>a,None=>{self.middle.push((scene.into(),[0.0;3],String::new()));self.middle.len()-1}}; let t=&mut self.middle[at]; let now=[u[0].abs().max(u[2].abs()),-u[1],u[1]]; if now[1]>t.1[1]{t.2=format!("{} step {} middle at {:.3} m",h.name,h.n,m[1]);} for c in 0..3{t.1[c]=t.1[c].max(now[c]);} }
  let l=low(&x);
  if way().1&&l>=0.01&&u[1]<0.0 { let need=(u[1]*u[1]+2.0*G*l-SOFT*SOFT)/(2.0*l); h.soft|=need>=10.0; if h.soft {a[1]=a[1].max(need.clamp(0.0,15.0));} } else {h.soft=false;}
  let weight=mass()*250.0*G; let lost=10.0*DT*(h.load/(weight*DT)).clamp(0.0,1.0);
  let gain=gains();
  let tell=self.trace.as_ref().is_some_and(|t|t.tell); let mut hand=vec![]; let was=v.clone();
  let limit=goal.is_some()||way().2; let mut over=0;
  for (v,x) in v.iter_mut().zip(&x){ let mut past=false; for c in 0..3 { let r=if c==1{0.0}else{u[c]*lost}; let w=v[c]-r+((m[c]-x[c])*gain[c]+a[c])*DT; v[c]=if limit{w.clamp(-CUT,CUT)}else{w}; past|=w.abs()>CUT; } over+=usize::from(past); }
  { let at=match self.over.iter().position(|t|t.0==scene){Some(a)=>a,None=>{self.over.push((scene.into(),[[0;4];2]));self.over.len()-1}}; let t=&mut self.over[at].1[usize::from(goal.is_some())]; t[0]+=1; t[1]+=usize::from(over>0); t[2]+=over; t[3]=t[3].max(over); }
  if tell { for ((v,x),was) in v.iter().zip(&x).zip(&was) { let drag=[0,1,2].map(|c|if c==1{0.0}else{-u[c]*lost}); let pull=[0,1,2].map(|c|(m[c]-x[c])*gain[c]*DT); let soft=a.map(|a|a*DT); hand.push([drag,pull,soft,[0,1,2].map(|c|v[c]-(was[c]+drag[c]+pull[c]+soft[c])),[0.0,-G*DT,0.0]]); } self.hand=hand; }
  if goal.is_some(){h.input();}
  if goal.is_none()&&h.free==0 { h.q.e0=energy(&h.x,&h.v); h.q.at=[h.x.clone(),h.v.clone(),h.x.clone(),h.v.clone()]; h.q.emax=f64::MIN; }
  let soft=h.soft; let top=self.apply(h,x,v,scene); if let Some(r)=&mut self.trace { r.sum=fold(fold(r.sum,&h.x),&h.v); }
  if let Some(mut g)=h.log.take() { assert!(goal.is_none()); g.add(h,over); h.log=Some(g); }
  if goal.is_some()&&FILM.get().is_some() { h.past.push(h.x.clone()); if h.past.len()>61 {h.past.remove(0);} }
  if goal.is_none(){ h.free+=1; h.q.soft+=usize::from(soft); if top>h.after {h.q.topstep=h.free;} let e=energy(&h.x,&h.v); if e>h.q.emax {h.q.emax=e; h.q.estep=h.free; h.q.at[2]=h.x.clone(); h.q.at[3]=h.v.clone();}
   h.q.tall.push(tall(&h.x)); if h.q.still.is_none()&&h.q.tall.len()>=60 { let w=&h.q.tall[h.q.tall.len()-60..]; if w.iter().fold(f64::MIN,|a,b|a.max(*b))-w.iter().fold(f64::MAX,|a,b|a.min(*b))<0.0033 {h.q.still=Some(h.free-60);} } h.after=h.after.max(top); let u=mean(&h.v); if h.floor&&u.iter().map(|c|c*c).sum::<f64>()<0.01 {h.slow+=1;} else {h.slow=0;} if h.slow==15&&h.rest.is_none(){h.rest=Some(h.free);} }
 }
 fn apply(&mut self,h:&mut Hand,x:Vec<V>,v:Vec<V>,scene:&str)->f64{
  let mut b=Body::new(); b.set(&x,&v); b.tell=self.trace.as_ref().is_some_and(|t|t.tell); b.step::<false,true>(&self.law); self.missed+=b.missed;
  let mut most=b.most;
  // the speed at the beginning of the step too, after hand and pull, before and after the step's weight
  for v in &v { for c in 0..3 { most[1][c]=most[1][c].max(v[c].abs()); } most[1][1]=most[1][1].max((v[1]-G*DT).abs()); }
  for x in &x { for c in 0..3 { most[0][c]=most[0][c].max(x[c].abs()); } }
  self.lowest=self.lowest.max(b.deepest);
  let at=match self.tops.iter().position(|t|t.0==scene){Some(a)=>a,None=>{self.tops.push((scene.into(),vec![Top{value:-1.0,axis:0,start:String::new(),step:0,x:vec![],v:vec![],over:0,steps:0};5],0,0,0));self.tops.len()-1}};
  for (i,t) in self.tops[at].1.iter_mut().enumerate(){ t.steps+=1; let mut over=false; for c in 0..3 { assert!(most[i][c].is_finite()); over|=most[i][c]>LIMITS[i]; if most[i][c]>t.value { *t=Top{value:most[i][c],axis:c,start:h.name.clone(),step:h.n,x:x.clone(),v:v.clone(),..t.clone()}; } } t.over+=usize::from(over); }
  if b.tell { let terms=self.hand.iter().zip(&b.terms).map(|(a,b)|std::array::from_fn(|i|if i<5{a[i]}else{b[i-5]})).collect(); let one=Apart{x:h.x.clone(),v:h.v.clone(),terms,after:[b.places(),b.speeds()],load:b.given[1],density:b.densities.clone(),most:[most[0],most[1]].map(|m|m.iter().fold(0.0,|a:f64,b|a.max(*b)))}; self.trace.as_mut().expect("told").steps.push(one); }
  self.density.clone_from(&b.densities); h.load=b.given[1].abs(); h.x=b.places(); h.v=b.speeds(); h.n+=1;
  let g=groups(&h.x); let at=match self.torn.iter().position(|t|t.0==scene){Some(a)=>a,None=>{self.torn.push((scene.into(),0,1,0,0,0,0,Default::default()));self.torn.len()-1}}; let t=&mut self.torn[at];
  if 250-g[0]>h.away { h.away=250-g[0]; h.w.loose=loose(&h.x); h.w.step=h.free+1; }
  if g.len()>1 { h.row+=1; t.1+=1; t.2=t.2.max(g.len()); t.3=t.3.max(250-g[0]); t.6=t.6.max(h.row); t.7.insert(h.name.clone()); } else {h.row=0;}
  let f=low(&h.x)<0.01; if f&&!h.floor {h.touches+=1;} h.floor=f; most[1].iter().fold(0.0,|a,b|a.max(*b))
 }
 fn ran(&mut self,scene:&str,h:&mut Hand,touched:bool){
  if scene!="plant" { while (h.rest.is_none()||h.q.still.is_none())&&h.free<360 {self.step(h,None,scene);} let at=match self.quiet.iter().position(|t|t.0==scene){Some(a)=>a,None=>{self.quiet.push((scene.into(),0.0,vec![],0));self.quiet.len()-1}}; let t=&mut self.quiet[at]; t.1=t.1.max(h.after); match h.rest{Some(n)=>t.2.push(n),None=>t.3+=1}
   let i=match self.calm.iter().position(|t|t.scene==scene){Some(i)=>i,None=>{self.calm.push(Calm{scene:scene.into(),top:(-1.0,0,String::new()),still:vec![],never:0,ratio:(f64::MIN,0.0,0.0,0,String::new()),at:Default::default(),soft:0,more:0});self.calm.len()-1}}; let t=&mut self.calm[i]; if h.after>t.top.0 {t.top=(h.after,h.q.topstep,h.name.clone());} match h.q.still{Some(n)=>t.still.push(n),None=>t.never+=1} let by=h.q.emax-h.q.e0; t.more+=usize::from(by>0.0); if by>t.ratio.0 {t.ratio=(by,h.q.e0,h.q.emax,h.q.estep,h.name.clone()); t.at=h.q.at.clone();} t.soft=t.soft.max(h.q.soft); }
  if scene!="plant" { let end=250-groups(&h.x)[0]; let i=match self.rungs.iter().position(|t|t.scene==scene){Some(i)=>i,None=>{self.rungs.push(Rung{scene:scene.into(),starts:0,any:0,over:0,most:0,end:0,row:0});self.rungs.len()-1}}; let t=&mut self.rungs[i]; t.starts+=1; t.any+=usize::from(h.away>0); t.over+=usize::from(h.away>2); t.most=t.most.max(h.away); t.end+=usize::from(end>0);
   if (h.away>2||end>0)&&!h.w.at.is_empty() { let of:Vec<V>=h.w.loose.iter().map(|&i|h.w.at[i]).collect(); let m=if of.is_empty(){[0.0;3]}else{mean(&of)}; let far=h.w.at.iter().map(|p|p.iter().map(|c|c*c).sum::<f64>().sqrt()).fold(0.0,f64::max); println!("LOOSE {scene}, start {}: {} away in step {} after the last input, {end} at the end; at letting go they were, from the middle, at x {:.3} y {:.3} z {:.3} m on average, the farthest particle of all at {far:.3} m; numbers {:?}",h.name,h.away,h.w.step,m[0],m[1],m[2],h.w.loose); } }
  let h=&*h; let t=self.tops.iter_mut().find(|t|t.0==scene).expect("ran"); t.2+=1; t.3+=usize::from(touched); let g=groups(&h.x); let t=self.torn.iter_mut().find(|t|t.0==scene).expect("ran"); if g.len()>1 {t.4+=1; t.5=t.5.max(250-g[0]);} }
}
/// the speed no particle or no middle has on an axis after letting go (m/s)
const PAGE:f64=2.2;
/// the goal's height and speed on the page (m, m/s)
const TOP:f64=0.60; const GOAL:f64=3.0;
/// a pull up and down: the goal rises to 0.60 m, waits, sinks to `low`, waits, three times, always at 3.0 m/s; slanting
/// it goes across as fast as down while it sinks
#[derive(Clone,Copy,PartialEq,Debug)] struct Pull{ low:f64, up:usize, down:usize, slant:bool }
/// where the body is let go: at the largest speed down or up, or where the middle comes down through a height
#[derive(Clone,Copy,PartialEq,Debug)] enum Go{ Down, Up, Through(f64) }
fn spin(all:&mut All,rest:&Hand,of:Pull,gos:&[Go],scene:&str)->Vec<Option<(f64,Hand)>>{
  let mut h=rest.copy(rest.name.clone()); let mut best:Vec<Option<(f64,Hand)>>=gos.iter().map(|_|None).collect(); let mut g=mean(&h.x);
  let w=if of.slant{std::f64::consts::FRAC_1_SQRT_2}else{1.0}; // with `tell` the pull goes on from the last steps of the body lying by itself, which end in its state here
  let mut past=std::mem::take(&mut all.past); assert!(past.last().is_none_or(|x|*x==rest.x));
  for _ in 0..3 { for sinks in [false,true] { let mut wait=if sinks{of.down}else{of.up}; loop {
    if sinks { if g[1]>of.low { g[1]=(g[1]-GOAL*w*DT).max(of.low); if of.slant{g[0]+=GOAL*w*DT;} } else if wait==0 {break;} else {wait-=1;} } else if g[1]<TOP { g[1]=(g[1]+GOAL*DT).min(TOP); } else if wait==0 {break;} else {wait-=1;}
    let was=mean(&h.x)[1]; all.step(&mut h,Some(g),scene); if all.tell{past.push(h.x.clone());} let (m,u)=(mean(&h.x)[1],mean(&h.v)[1]);
    for (go,best) in gos.iter().zip(&mut best) { let v=match *go{Go::Down=>-u,Go::Up=>u,Go::Through(at)=>if was>at&&m<=at{-u}else{f64::MIN}}; if v>best.as_ref().map_or(0.0,|b|b.0) {{ let mut c=h.copy(h.name.clone()); c.past.clone_from(&h.past); *best=Some((v,c)); } if all.tell{all.past=past[past.len().saturating_sub(61)..].to_vec();}} }
  } } }
  best
}
fn pulls()->Vec<Pull>{ let mut out=vec![]; for slant in [false,true] { for low in [0.0,0.2] { for up in [0,3,6,9,12,18,24,60] { for down in [0,3,6,9,12,18] { out.push(Pull{low,up,down,slant}); } } } } out }
const ROWS:[(&str,bool,Go);7]=[("down, let go at 0.43 m",false,Go::Through(0.43)),("down, let go at 0.49 m",false,Go::Through(0.49)),("down, let go at the fastest",false,Go::Down),("slanting, let go at 0.43 m",true,Go::Through(0.43)),("slanting, let go at 0.49 m",true,Go::Through(0.49)),("slanting, let go at the fastest",true,Go::Down),("up, let go at the fastest",false,Go::Up)];
const ACROSS:[(&str,f64,usize,usize);5]=[("across, one pull",f64::MAX,0,1),("to and fro 0.67 m",0.67,18,8),("to and fro 0.90 m",0.90,0,5),("to and fro 1.80 m",1.80,0,5),("to and fro 3.08 m",3.08,0,5)];
/// for every row the pull that comes there in the most starts, and of these the one whose slowest start is the fastest
fn search(all:&mut All,rests:&[Hand]){
  let pulls=pulls(); println!("SEARCH {} pulls, {} starts, goal from the body's middle to 0.60 m and down to 0 or 0.20 m",pulls.len(),rests.len());
  let mut best:Vec<Option<(usize,f64,usize)>>=vec![None;ROWS.len()];
  for (n,of) in pulls.iter().enumerate() { let gos:Vec<Go>=ROWS.iter().map(|r|r.2).collect(); let mut slowest=vec![(0usize,f64::MAX);ROWS.len()];
    for rest in rests { for (s,b) in slowest.iter_mut().zip(spin(all,rest,*of,&gos,"search")) { if let Some(b)=b { s.0+=1; s.1=s.1.min(b.0); } } }
    for ((b,s),row) in best.iter_mut().zip(&slowest).zip(ROWS) { if row.1==of.slant&&s.0>0&&b.is_none_or(|b|s.0>b.0||s.0==b.0&&s.1>b.1) {*b=Some((s.0,s.1,n));} } }
  for (b,row) in best.iter().zip(ROWS) { match b{Some((k,v,n))=>println!("PICK {n} for {}: reached in {k} of {} starts, {v:.3} m/s in the slowest of these, {:?}",row.0,rests.len(),pulls[*n]),None=>println!("PICK none for {}: no pull tried comes there in any start",row.0)} }
}
fn spread(v:&[V])->(f64,f64){ let u=mean(v); let d:Vec<f64>=v.iter().map(|v|(0..3).map(|c|(v[c]-u[c]).powi(2)).sum::<f64>()).collect(); ((d.iter().sum::<f64>()/d.len() as f64).sqrt(),d.iter().fold(0.0,|a:f64,b|a.max(*b)).sqrt()) }
/// the body let go with its speeds cut, how many particles that changed and by how much at most
fn cut_at(h:&Hand,form:&str)->(Hand,usize,f64){
    let mut cut=h.copy(h.name.clone()); let u=mean(&h.v); let mut changed=0; let mut most=0.0f64;
    let by=u.map(|c|c-c.clamp(-PAGE,PAGE));
    for v in &mut cut.v { let was=*v; for c in 0..3 { v[c]=if form=="the middle"{v[c]-by[c]}else{v[c].clamp(-PAGE,PAGE)}; most=most.max((v[c]-was[c]).abs()); } changed+=usize::from(*v!=was); }
    (cut,changed,most)
}
/// one row: the body as it is let go, cut in both forms, then the taps
fn let_go(all:&mut All,h:&Hand,row:&str,seed:u64){
  let radius=|h:&Hand|spread(&h.x).0;
  for form in ["each particle","the middle"] { if form=="each particle"&&TOLD.get()==Some(&true) {continue;}
    let u=mean(&h.v); let (mut cut,changed,most)=cut_at(h,form); cut.past.clone_from(&h.past);
    let acted=if changed>0{"cut acted"}else{"cut idle"}; let (a,b,c)=(spread(&h.v),spread(&cut.v),mean(&cut.v));
    let shape=[h,&cut].map(|h|{ let mut h=h.copy(h.name.clone()); let mut out=vec![radius(&h)]; for n in 1..=12{ all.step(&mut h,None,"shape"); if [3,6,12].contains(&n){out.push(radius(&h));} } out });
    println!("RELEASE {row}, form {form}, start {}: middle {:.4} {:.4} {:.4} m/s at height {:.4} m, after the cut {:.4} {:.4} {:.4}; {acted}, particles changed {changed} by at most {most:.4}; spread of the speeds {:.4} (largest {:.4}) before and {:.4} ({:.4}) after; loose {}; radius now and after 3, 6, 12 steps without the cut {:.4?} and with it {:.4?} m",h.name,u[0],u[1],u[2],mean(&h.x)[1],c[0],c[1],c[2],a.0,a.1,b.0,b.1,250-groups(&h.x)[0],shape[0],shape[1]);
    let m=mean(&cut.x); let at:Vec<V>=cut.x.iter().map(|x|[0,1,2].map(|c|x[c]-m[c])).collect();
    for (taps,clock) in std::iter::once(("none",0)).chain(["above","any side"].into_iter().flat_map(|taps|(0..8).map(move |c|(taps,c)))) {
      let mut h=cut.copy(h.name.clone()); h.past.clone_from(&cut.past); h.w.at.clone_from(&at); after(all,&mut h,&format!("pull {row}, form {form}, {acted}, taps {taps}, clock {clock}"),taps,seed,clock); }
  }
}
fn release(all:&mut All,rest:&Hand,start:&dyn Fn(String)->Hand,seed:u64,picks:&[Option<usize>]){
  // thrown: every particle gets the same speed on top of its own share, as in the ladder
  for (hs,high) in [("0.43",0.43),("0.49",0.49)] {
    let mut held=start(format!("{seed:02}")); let m=mean(&held.x); for _ in 0..180{all.step(&mut held,Some([m[0],high+G/45.0,m[2]]),"held for the release");} assert!((mean(&held.x)[1]-high).abs()<0.01);
    for (d,to) in [("down",[0.0,-1.0,0.0]),("up",[0.0,1.0,0.0]),("up and one axis",[1.0,1.0,0.0]),("up and both axes",[1.0,1.0,1.0]),("one axis",[1.0,0.0,0.0]),("both axes level",[1.0,0.0,1.0])] { for (taps,clock) in std::iter::once(("none",0)).chain(["above","any side"].into_iter().flat_map(|taps|(0..8).map(move |c|(taps,c)))).filter(|t|d!="down"||t.1==0) {
      let mut h=held.copy(format!("{seed:02}")); let u=mean(&h.v); for v in &mut h.v{for c in 0..3{v[c]=(v[c]-u[c]+PAGE*to[c]).clamp(-CUT,CUT);}}
      let m=mean(&h.x); h.w.at=h.x.iter().map(|x|[0,1,2].map(|c|x[c]-m[c])).collect();
      after(all,&mut h,&format!("ladder {hs} m, {d}, {PAGE:.1} m/s, taps {taps}, clock {clock}"),taps,seed,clock); } }
  }
  let pulls=pulls();
  for ((row,_,go),pick) in ROWS.iter().zip(picks) { match pick.and_then(|n|spin(all,rest,pulls[n],&[*go],&format!("pulling {row}")).remove(0)) { Some((_,h))=>let_go(all,&h,row,seed), None=>println!("NEVER {row}, start {seed:02}: the middle does not come there by the pull tried") } }
  // across, from rest under the goal at 0.60 m, let go at the largest speed along it
  let mut held=start(format!("{seed:02}")); let m=mean(&held.x); for _ in 0..180{all.step(&mut held,Some([m[0],TOP,m[2]]),"held for the pull");}
  // the goal goes `far` metres from where the body hangs and back, `legs` times from end to end, with a wait at each end;
  // the last push goes on for 40 steps
  for (row,far,wait,legs) in ACROSS.into_iter().chain([("goal jumps 2.1 m, not possible on the page",0.0,0,0)].into_iter().filter(|_|TOLD.get()!=Some(&true))) {
    let h=across(all,&held,m,row,far,wait,legs); let_go(all,&h,row,seed); }
}
/// the goal goes `far` metres off and back; the body as it is at its largest speed along that
fn across(all:&mut All,held:&Hand,m:V,row:&str,far:f64,wait:usize,legs:usize)->Hand{
    let mut h=held.copy(held.name.clone()); let mut off=if legs==0{2.1}else{0.0}; let mut best:Option<(f64,Hand)>=None; let (mut turns,mut left,mut way,mut more,mut n)=(0,0,1.0,40,0);
    while more>0&&!(far==f64::MAX&&n==60) { n+=1;
      if turns>=legs {more-=1;} else if left>0 {left-=1;} else { off+=way*GOAL*DT; if off>=far-1e-12 {off=far;way=-1.0;left=wait;turns+=1;} else if off<=1e-12 {off=0.0;way=1.0;left=wait;turns+=1;} }
      all.step(&mut h,Some([m[0]+off,TOP,m[2]]),&format!("pulling {row}")); let v=mean(&h.v)[0].abs(); if v>best.as_ref().map_or(0.0,|b|b.0) {let mut c=h.copy(h.name.clone()); c.past.clone_from(&h.past); best=Some((v,c));} }
    best.expect("it moves").1
}
fn dir(d:&str)->V{ match d{"down"=>[0.0,-1.0,0.0],"slanting"=>[1.0,-1.0,0.0],_=>[1.0,-1.0,1.0]} }
/// after the release: nothing, or eight taps a second for 10 s through the middle, from above or from any side
fn after(all:&mut All,h:&mut Hand,s:&str,taps:&str,seed:u64,clock:usize){
  let from=h.touches; let on=h.floor; // let go on the floor counts as touching it
  if FILM.get().is_some_and(|f|f.0!=s) {return;}
  if BARE.get().is_some() { h.log=Some(Box::new(Log::new(h))); }
  if taps=="none" { for _ in 0..110{all.step(h,None,s);} let ok=on||h.touches>from; all.ran(s,h,ok); tell(h,s,seed); return; }
  let mut r=Rng((seed*977+taps.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)|1); for _ in 0..5{r.next();}
  let mut done=0; for t in 0..660 { if done<80&&t==clock+15*done/2 { let m=mean(&h.x); if taps=="above"{ let (x,before)=(h.x.clone(),h.v.clone()); tap(h,m,[0.0,-1.0,0.0]); if let Some(r)=&mut all.trace { r.taps.push(Tapped{step:t,x,before,after:h.v.clone(),load:h.load,density:all.density.clone()}); } } else { let a=r.next()*std::f64::consts::TAU; let (z,x)=a.sin_cos(); let (side,up)=(0.2*r.next(),0.2*r.next()); tap(h,[m[0]-z*side,m[1]+up,m[2]+x*side],[x,0.0,z]); } if let Some(g)=&mut h.log {g.taps.push(t);} done+=1; }
   all.step(h,None,s); if let Some(r)=&mut all.trace { r.away.push(loose(&h.x)); } let m=mean(&h.x); for c in [0,2]{ if m[c].abs()>2.0{ let by=2.0*(m[c]/2.0).round(); for p in &mut h.x{p[c]-=by;} if let Some(g)=&mut h.log {g.now[c]+=by;} } } }
  assert!(done==80); let ok=on||h.touches>from; all.ran(s,h,ok); tell(h,s,seed);
}
/// where the lines of the runs go, if they are told
static BARE:std::sync::OnceLock<(std::sync::Mutex<std::io::BufWriter<std::fs::File>>,String)>=std::sync::OnceLock::new();
fn tell(h:&mut Hand,scene:&str,seed:u64){ let (Some(g),Some((to,out)))=(h.log.take(),BARE.get()) else {return}; writeln!(to.lock().expect("one thread"),"{}",g.told(scene,h,seed)).expect("write"); if FILM.get().is_some(){film(h,&g,scene,seed,out);} }
fn climb(all:&mut All,start:&dyn Fn(String)->Hand,seed:u64){
  for (hs,high) in [("0.43",0.43),("0.49",0.49)] {
    let mut held=start(format!("{seed:02}")); let m=mean(&held.x); for _ in 0..180{all.step(&mut held,Some([m[0],high+G/45.0,m[2]]),"held for the release");} assert!((mean(&held.x)[1]-high).abs()<0.01);
    for k in -4..3 { let sp=2.6+0.2*f64::from(k); for d in ["down","slanting","both axes"] { let to=dir(d); for (taps,clock) in std::iter::once(("none",0)).filter(|_|k<0).chain(["above","any side"].into_iter().flat_map(|taps|(0..8).map(move |c|(taps,c)))) {
      let mut h=held.copy(format!("{seed:02}")); let u=mean(&h.v); for v in &mut h.v{for c in 0..3{v[c]=(v[c]-u[c]+sp*to[c]).clamp(-CUT,CUT);}}
      after(all,&mut h,&format!("ladder {hs} m, {d}, {sp:.1} m/s, taps {taps}, clock {clock}"),taps,seed,clock); } } } }
}
/// the block of this start after 600 steps by itself, its middle over the origin
fn gathered(all:&mut All,seed:u64,whole:bool)->Hand{
  let mut r=Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)|1); for _ in 0..5{r.next();}
  let turn=r.next()*3.0; let (sn,cs)=turn.sin_cos(); let tip=r.next(); let (st,ct)=tip.sin_cos();
  let mut x:Vec<V>=Vec::new(); for b in 0..10{for a in 0..5{for c in 0..5{ let p=[(a as f64-2.0)*SPACING+r.next()*4e-3,(b as f64-4.5)*SPACING+r.next()*4e-3,(c as f64-2.0)*SPACING+r.next()*4e-3]; let q=[cs*p[0]+sn*p[2],p[1],-sn*p[0]+cs*p[2]]; x.push([ct*q[0]-st*q[1],st*q[0]+ct*q[1],q[2]]);}}}
  let l=low(&x); for p in &mut x{p[1]+=0.0265-l;}
  let mut rest=Hand{x,v:vec![[0.0;3];250],load:0.0,soft:false,whole,n:0,touches:0,floor:false,name:format!("{seed:02}"),row:0,free:0,after:0.0,slow:0,rest:None,away:0,q:Quiet::default(),w:Whence::default(),past:vec![],log:None};
  let mut past=vec![]; for n in 0..600{all.step(&mut rest,None,"gather"); if all.tell&&n>=600-61{past.push(rest.x.clone());}} all.ran("gather",&mut rest,true); { let c=mean(&rest.x); for p in rest.x.iter_mut().chain(past.iter_mut().flatten()){p[0]-=c[0];p[2]-=c[2];} } all.past=past;
  rest
}
include!("replay.rs");
include!("apart.rs");
include!("bare.rs");
/// every sine and cosine the ladder uses, folded: the platform's library makes them, so two machines are compared by this
fn angles(){ let mut sum=0xcbf2_9ce4_8422_2325u64; let mut n=0; let mut fold=|p:(f64,f64)|{ for c in [p.0,p.1]{ for b in c.to_le_bytes(){ sum=(sum^u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3); } } n+=1; };
 for seed in 1..=20u64 { let mut r=Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)|1); for _ in 0..5{r.next();} fold((r.next()*3.0).sin_cos()); fold(r.next().sin_cos());
  let mut r=Rng((seed*977+"any side".len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)|1); for _ in 0..5{r.next();} for _ in 0..80 { fold((r.next()*std::f64::consts::TAU).sin_cos()); r.next(); r.next(); } }
 println!("ANGLES {n} of them, {sum:016x}"); }
impl Drop for All{ fn drop(&mut self){ if TOLD.get()==Some(&true)&&!std::thread::panicking() { for (scene,of) in &self.over { for (t,word) in of.iter().zip(["free","held"]) { if t[0]>0 { println!("LIMIT {word} {scene}: {} steps, in {} of them a speed over {CUT} m/s, {} particles over all steps, at most {} in one",t[0],t[1],t[2],t[3]); } } } } } }
fn main(){
 let args=arguments();
 if args.get(1).map(String::as_str)==Some("angles") { angles(); return; }
 let seeds=args.get(1).expect("starts"); let (first,last)=seeds.split_once('-').expect("first-last"); let seeds=first.parse::<u64>().expect("n")..=last.parse::<u64>().expect("n"); let whole=args.get(2).expect("damping")=="whole"; let out=args.get(3).expect("dir").clone();
 let what=args.get(4).cloned().unwrap_or_default(); let ladder=what=="ladder";
 let picks:Vec<Option<usize>>=args.get(5).map(|p|p.split(',').map(|n|n.parse().ok()).collect()).unwrap_or_default(); assert!(!["release","bare"].contains(&what.as_str())||picks.len()==ROWS.len()); let mut rests=vec![];
 // bare: argument 6 is one row alone, or "film" and in 7 the scene that is recorded
 let one=args.get(6).filter(|a|*a!="film").cloned(); if what=="bare" { std::fs::create_dir_all(&out).expect("dir"); let f=std::fs::File::create(format!("{out}/runs.jsonl")).expect("file"); assert!(BARE.set((std::sync::Mutex::new(std::io::BufWriter::new(f)),out.clone())).is_ok()); if args.get(6).is_some_and(|a|a=="film") { FILM.set((args.get(7).expect("a scene").clone(),out.clone())).expect("once"); } }
 let floor=Floor::new(); let step=SPACING/4.0; let mut nodes=Vec::new(); for _ in 0..3{for r in &floor.rows{for _ in 0..3{nodes.push([r[0],0.0,r[1],0.0]);}}}
 let sc=Scene{h:KERNEL,mass:mass(),rho:REST,floor:0.01*lattice_squares(),viscosity:1.0,tension:0.01,pull:-G,lo:[0.0,-(LOW as f64)*step,0.0],inv:1.0/step,dims:[3,floor.rows.len(),3],nodes};
 println!("floor from {:.4} m under to {:.4} m over it",(LOW as f64)*step,(floor.rows.len() as f64-1.0-LOW as f64)*step);
 let mut all=All{tell:false,past:vec![],hand:vec![],trace:None,density:vec![0.0;250],rungs:vec![],law:Step::new(&sc),tops:vec![],lowest:0.0,missed:0,over:vec![],quiet:vec![],calm:vec![],middle:vec![],torn:vec![]};
 if what=="apart" { apart(&mut all,&out); println!("pairs missed {}",all.missed); return; }
 if what=="replay" { replay(&mut all,&out); println!("pairs missed {}",all.missed); return; }
 if what=="moved" { for seed in seeds { moved(&mut all,seed,whole); } println!("pairs missed {}",all.missed); return; }
 if what=="resting" { for seed in seeds { resting(&mut all,seed,whole); } println!("pairs missed {}",all.missed); return; }
 // the plant: the block thrown at 1.0 and 4.0 m/s, nothing beside gravity
 { let mut s=7u64; let mut r=||{ s=s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); ((s>>33) as f64/(1u64<<31) as f64-0.5)*4e-3 };
   let mut x=Vec::new(); for b in 0..10{for a in 0..5{for c in 0..5{ let at=|k:usize|(k as f64-2.0)*SPACING; x.push([at(a)+r(),0.06+b as f64*SPACING+r(),at(c)+r()]);}}}
   let v:Vec<V>=(0..250).map(|i|[1.0, -4.0 + 0.002 * i as f64, 0.5 - 0.003 * i as f64]).collect();
   let mut h=Hand{x,v,load:0.0,soft:false,whole,n:0,touches:0,floor:false,name:"plant".into(),row:0,free:0,after:0.0,slow:0,rest:None,away:0,q:Quiet::default(),w:Whence::default(),past:vec![],log:None};
   for _ in 0..5 { let (x,v)=(h.x.clone(),h.v.clone()); all.apply(&mut h,x,v,"plant"); } all.ran("plant",&mut h,true); }
 let w=std::f64::consts::FRAC_1_SQRT_2;
 let dirs:[(&str,V);7]=[("x",[1.0,0.0,0.0]),("-z",[0.0,0.0,-1.0]),("xz45",[w,0.0,w]),("-xz45",[-w,0.0,w]),("down",[0.0,-1.0,0.0]),("x-down45",[w,-w,0.0]),("xyz-down",[0.577_350_269,-0.577_350_269,0.577_350_269])];
 let own:[(&str,V);5]=[("down",[0.0,-1.0,0.0]),("x-down",[1.0,-1.0,0.0]),("x-down z",[1.0,-1.0,1.0]),("x",[1.0,0.0,0.0]),("half x-down",[0.5,-1.0,0.0])];
 for seed in seeds {
  let rest=gathered(&mut all,seed,whole);
  let start=|name:String|{Hand{x:rest.x.clone(),v:rest.v.clone(),load:rest.load,soft:false,whole,n:0,touches:0,floor:true,name,row:0,free:0,after:0.0,slow:0,rest:None,away:0,q:Quiet::default(),w:Whence::default(),past:vec![],log:None}};
  let lifted=|all:&mut All,name:String,scene:&str|{let mut h=start(name); let m=mean(&h.x); for _ in 0..120{all.step(&mut h,Some([m[0],0.60,m[2]]),scene);} h};
  if ladder { climb(&mut all,&start,seed); continue; }
  if what=="search" { rests.push(start(format!("{seed:02}"))); continue; }
  if what=="bare" { let rest=start(format!("{seed:02}")); bare(&mut all,&rest,&start,seed,&picks,one.as_deref()); continue; }
  if what=="release" { let rest=start(format!("{seed:02}")); release(&mut all,&rest,&start,seed,&picks); continue; }
  for (d,to) in dirs {
   // let go at 0.60 m with 3.0 m/s added
   { let s="throw"; let mut h=lifted(&mut all,format!("{seed:02} {d}"),s); for v in &mut h.v{for c in 0..3{v[c]+=3.0*to[c];}} let t=h.touches; for _ in 0..100{all.step(&mut h,None,s);} let ok=h.touches>t; all.ran(s,&mut h,ok); }
   // the same speed by the hand: the goal goes 3.0 m/s, let go when the body does, latest after 1.0 s
   { let s="fling"; let mut h=lifted(&mut all,format!("{seed:02} {d}"),s); let mut g=mean(&h.x); g[1]=0.60; let t=h.touches; for _ in 0..60{ for c in 0..3{g[c]+=3.0*DT*to[c];} all.step(&mut h,Some(g),s); let u=mean(&h.v); if (0..3).map(|c|u[c]*to[c]).sum::<f64>()>=3.0{break;} } for _ in 0..100{all.step(&mut h,None,s);} let ok=h.touches>t; all.ran(s,&mut h,ok); }
   // the goal at once 2.1 m off (1.5 m along each of two axes)
   { let s="jump"; let mut h=lifted(&mut all,format!("{seed:02} {d}"),s); let m=mean(&h.x); let g=[0,1,2].map(|c|m[c]+2.1*to[c]); let t=h.touches; for _ in 0..36{all.step(&mut h,Some(g),s);} for _ in 0..100{all.step(&mut h,None,s);} let ok=h.touches>t; all.ran(s,&mut h,ok); }
   // to and fro every 0.3 s for 1.5 s at 3.0 m/s, near the floor and at 0.60 m
   for (s,high) in [("shake low",false),("shake high",true)] { let mut h=if high{lifted(&mut all,format!("{seed:02} {d}"),s)}else{start(format!("{seed:02} {d}"))}; let mut g=mean(&h.x); g[1]=if high{0.60}else{0.085}; let t=h.touches; for n in 0..90{ let way=if n/18%2==0{1.0}else{-1.0}; for c in 0..3{g[c]+=3.0*DT*to[c]*way;} all.step(&mut h,Some(g),s);} for _ in 0..100{all.step(&mut h,None,s);} let ok=h.touches>t||!high; all.ran(s,&mut h,ok); }
  }
  // pressed: the goal down to -1.5 m at 3.0 m/s, held 1.0 s, then up to 0.60 m at 3.0 m/s, let go when the middle is highest
  { let s="press and lift"; let mut h=start(format!("{seed:02}")); let mut g=mean(&h.x); for _ in 0..60{ g[1]=(g[1]-3.0*DT).max(-1.5); all.step(&mut h,Some(g),s);} let mut off=false; for _ in 0..180{ g[1]=(g[1]+3.0*DT).min(0.60); all.step(&mut h,Some(g),s); let u=mean(&h.v)[1]; off|=!h.floor&&u>0.2; if off&&u<=0.0{break;} } let t=h.touches; for _ in 0..100{all.step(&mut h,None,s);} let ok=h.touches>t; all.ran(s,&mut h,ok); }
  // let go at the body's own speed, the middle 0.43 and 0.49 m high
  for (hs,high) in [("0.43",0.43),("0.49",0.49)] { for sp in [3.0,4.2] { for (d,to) in own { let s=format!("release {hs} m, {sp}"); let mut h=start(format!("{seed:02} {d}")); let m=mean(&h.x); for _ in 0..180{all.step(&mut h,Some([m[0],high+G/45.0,m[2]]),"held for the release");} assert!((mean(&h.x)[1]-high).abs()<0.01,"{}",mean(&h.x)[1]); let u=mean(&h.v); for v in &mut h.v{for c in 0..3{v[c]=(v[c]-u[c]+sp*to[c]).clamp(-CUT,CUT);}} let t=h.touches; for _ in 0..110{all.step(&mut h,None,&s);} let ok=h.touches>t; all.ran(&s,&mut h,ok); } } }
  // eight taps a second for 10 s, each through the middle as it is then or up to 0.10 m beside it
  for when in ["rest","top","landing","thrown down","thrown aside","thrown slanting"] { for how in ["down","side","to and fro","any side","slanting"] {
    let s=format!("taps {when}"); let mut h=start(format!("{seed:02} {how}")); let mut r=Rng((seed*977+how.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)|1); for _ in 0..5{r.next();}
    let before="on the way to the taps";
    if when=="top"||when=="landing" { for i in 0..250{let f=0.55+0.45*(h.x[i][1]/0.18).min(1.0); h.v[i][0]+=0.83*f; h.v[i][1]+=2.4*f;} let t=h.touches; for _ in 0..120{ all.step(&mut h,None,before); if when=="top"&&mean(&h.v)[1]<=0.0||h.touches>t{break;} } }
    if let Some(way)=match when{"thrown down"=>Some([0.0,-1.0,0.0]),"thrown aside"=>Some([1.0,0.0,0.0]),"thrown slanting"=>Some([1.0,-1.0,0.0]),_=>None} { let m=mean(&h.x); for _ in 0..180{all.step(&mut h,Some([m[0],0.49+G/45.0,m[2]]),"held for the release");} let u=mean(&h.v); for v in &mut h.v{for c in 0..3{v[c]=(v[c]-u[c]+CUT*way[c]).clamp(-CUT,CUT);}} }
    let mut done=0; for t in 0..660 { if done<80&&t==15*done/2 { let m=mean(&h.x); let mut o=m; let to=match how{"down"=>[0.0,-1.0,0.0],"side"=>[1.0,0.0,0.0],"to and fro"=>[if done%2==0{1.0}else{-1.0},0.0,0.0],"slanting"=>[0.0,-w,-w],_=>{ let a=r.next()*std::f64::consts::TAU; let (z,x)=a.sin_cos(); let (side,up)=(0.2*r.next(),0.2*r.next()); o=[m[0]-z*side,m[1]+up,m[2]+x*side]; [x,0.0,z]}};
       tap(&mut h,o,to); done+=1; }
      all.step(&mut h,None,&s); let m=mean(&h.x); for c in [0,2]{ if m[c].abs()>2.0{ let by=2.0*(m[c]/2.0).round(); for p in &mut h.x{p[c]-=by;} } } }
    all.ran(&s,&mut h,true); } }
  // a hop, and one that is harder
  { let s="hop 2.4, 0.83 across"; let mut h=start(format!("{seed:02}")); for i in 0..250{let f=0.55+0.45*(h.x[i][1]/0.18).min(1.0); h.v[i][0]+=0.83*f; h.v[i][1]+=2.4*f;} let t=h.touches; for _ in 0..120{all.step(&mut h,None,s);} let ok=h.touches>t; all.ran(s,&mut h,ok); }
  // hops of 2.4 and 3.3 m/s, and a tap of 2.6 m/s at rest, at the step of touching and at the flattest
  for (s,up) in [("hop 2.4",2.4),("hop 3.3",3.3)] { let mut h=start(format!("{seed:02}")); for i in 0..250{let f=0.55+0.45*(h.x[i][1]/0.18).min(1.0); h.v[i][0]+=0.70*f; h.v[i][1]+=up*f; h.v[i][2]+=0.45*f;} let t=h.touches; for _ in 0..120{all.step(&mut h,None,s);} let ok=h.touches>t; all.ran(s,&mut h,ok); }
  for (d,to) in dirs { for (s,when) in [("tap rest",0),("tap landing",1)] { let mut h=start(format!("{seed:02} {d}")); if when==1 { for i in 0..250{let f=0.55+0.45*(h.x[i][1]/0.18).min(1.0); h.v[i][0]+=0.70*f; h.v[i][1]+=2.4*f; h.v[i][2]+=0.45*f;} let t=h.touches; for _ in 0..120{ all.step(&mut h,None,s); if h.touches>t{break;} } }
    let m=mean(&h.x); h.input(); for i in 0..250{ let o=[0,1,2].map(|c|h.x[i][c]-m[c]); let al=(0..3).map(|c|o[c]*to[c]).sum::<f64>(); let e=(0..3).map(|c|(o[c]-al*to[c]).powi(2)).sum::<f64>().sqrt(); if e<0.13{let f=2.6*(1.0-e/0.13); for c in 0..3{h.v[i][c]+=to[c]*f;} h.v[i][1]+=0.15*f;} }
    for _ in 0..90{all.step(&mut h,None,s);} all.ran(s,&mut h,true); } }
 }
 if what=="bare" { BARE.get().expect("set").0.lock().expect("one thread").flush().expect("write"); println!("pairs missed {}",all.missed); return; }
 if what=="search" { search(&mut all,&rests); println!("pairs missed {}",all.missed); return; }
 for (scene,tops,..) in &all.tops { let mut sum=0xcbf2_9ce4_8422_2325u64; for t in tops { for c in t.x.iter().chain(&t.v).flatten(){ for b in c.to_le_bytes(){ sum=(sum^u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3); } } } println!("BITS {scene} {sum:016x}"); }
 println!("pairs missed {} deepest centre {:.4} m",all.missed,all.lowest);
 std::fs::create_dir_all(&out).expect("dir");
 for t in &all.rungs { println!("LINE {}: runs {} with a particle loose {} with more than 2 loose {} most loose {} loose at the end {}",t.scene,t.starts,t.any,t.over,t.most,t.end); }
 for t in &mut all.quiet { t.2.sort_unstable(); let n=t.2.len(); println!("AFTER {}: largest speed after the last input {:.2} m/s, at rest after {} (middle run) and {} (longest) steps in {n} runs, not at rest after 360 steps {}",t.0,t.1,if n>0{t.2[n/2]}else{0},if n>0{t.2[n-1]}else{0},t.3); }
 std::fs::create_dir_all(&out).expect("dir");
 for t in &mut all.calm { t.still.sort_unstable(); let n=t.still.len(); println!("CALM {}: largest speed {:.3} m/s in step {} of {}; height still after {} (middle run) and {} (longest) steps in {n} runs, never in {}; energy above the one at the last input in {} runs, by at most {:.4} J/kg ({:.4} to {:.4}, step {} of {}); soft landing at work in at most {} steps",t.scene,t.top.0,t.top.1,t.top.2,if n>0{t.still[n/2]}else{0},if n>0{t.still[n-1]}else{0},t.never,t.more,t.ratio.0,t.ratio.1,t.ratio.2,t.ratio.3,t.ratio.4,t.soft);
  let mut f=std::io::BufWriter::new(std::fs::File::create(format!("{out}/{}-energy.f64",t.scene.replace([' ',',','/'],"_"))).expect("file")); for p in t.at.iter().flatten().flatten(){f.write_all(&p.to_le_bytes()).expect("write");} }
 for t in &all.middle { println!("MIDDLE {}: level {:.2} down {:.2} up {:.2} m/s, down in {}",t.0,t.1[0],t.1[1],t.1[2],t.2); }
 for t in &all.torn { println!("TORN {}: steps {} pieces at most {} particles away at most {} runs that end torn {} with {} away, longest row of steps {}, runs {}",t.0,t.1,t.2,t.3,t.4,t.5,t.6,t.7.len()); }
 for (scene,tops,ran,ok,_) in &all.tops { println!("{scene}: runs {ran}, of them touching {ok}, steps {}",tops[0].steps);
  for (i,t) in tops.iter().enumerate(){ println!("  {:<12} {:.4} of {:.3} = {:.3} axis {} start {} step {} over {}",SIZES[i],t.value,LIMITS[i],t.value/LIMITS[i],["x","y","z"][t.axis],t.start,t.step,t.over);
   let mut f=std::io::BufWriter::new(std::fs::File::create(format!("{out}/{}-{}.f64",scene.replace([' ',',','/'],"_"),SIZES[i])).expect("file")); for p in t.x.iter().chain(&t.v).flatten(){f.write_all(&p.to_le_bytes()).expect("write");} } }
}
