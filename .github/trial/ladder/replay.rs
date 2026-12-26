// Five runs in which more than two particles came away, step for step again, with what each tap met.

/// which body, row, form, clock and start
struct Case{ name:&'static str, whole:bool, row:&'static str, form:&'static str, clock:usize, start:u64 }
const CASES:[Case;5]=[
 Case{name:"1",whole:true,row:"slanting, let go at 0.43 m",form:"each particle",clock:0,start:2},
 Case{name:"2",whole:true,row:"down, let go at the fastest",form:"each particle",clock:2,start:8},
 Case{name:"3",whole:true,row:"down, let go at the fastest",form:"each particle",clock:2,start:18},
 Case{name:"4",whole:false,row:"down, let go at 0.49 m",form:"each particle",clock:2,start:8},
 Case{name:"5",whole:false,row:"to and fro 3.08 m",form:"the middle",clock:7,start:15}];
/// the pulls the search chose for these rows, by body
fn picked(whole:bool,row:&str)->usize{ match (whole,row){ (true,"slanting, let go at 0.43 m")=>129, (true,"down, let go at the fastest")=>39, (false,"down, let go at 0.49 m")=>34, _=>panic!("no pull for {row}") } }

fn started(rest:&Hand)->Hand{ let mut h=rest.copy(rest.name.clone()); h.soft=false; h.n=0; h.touches=0; h.floor=true; h }
/// the run of this case from another start: how the cut was, the run's taps, the most away at once
fn again(all:&mut All,case:&Case,start:u64)->(&'static str,Trace,usize){
  let rest=started(&gathered(all,start,case.whole));
  let h=if case.row=="to and fro 3.08 m" {
    let mut held=rest.copy(rest.name.clone()); let m=mean(&held.x); for _ in 0..180{all.step(&mut held,Some([m[0],TOP,m[2]]),"held for the pull");}
    across(all,&held,m,case.row,3.08,0,5)
  } else { let go=ROWS.iter().find(|r|r.0==case.row).expect("a row").2; spin(all,&rest,pulls()[picked(case.whole,case.row)],&[go],"pulling").remove(0).expect("it comes there").1 };
  let (mut cut,changed,_)=cut_at(&h,case.form); let acted=if changed>0{"cut acted"}else{"cut idle"};
  let m=mean(&cut.x); cut.w.at=cut.x.iter().map(|x|[0,1,2].map(|c|x[c]-m[c])).collect();
  all.trace=Some(Trace{tell:all.tell,..Trace::default()});
  after(all,&mut cut,&format!("pull {}, form {}, {acted}, taps above, clock {}",case.row,case.form,case.clock),"above",start,case.clock);
  let mut r=all.trace.take().expect("kept"); r.rest=cut.rest; r.changed=[cut_at(&h,"each particle").1,cut_at(&h,"the middle").1]; (acted,r,cut.away)
}
/// the body at rest under taps from above
fn at_rest(all:&mut All,start:u64,whole:bool,clock:usize,scene:&str)->(Hand,Trace){
  let mut h=started(&gathered(all,start,whole)); let m=mean(&h.x); h.w.at=h.x.iter().map(|x|[0,1,2].map(|c|x[c]-m[c])).collect();
  all.trace=Some(Trace{tell:all.tell,..Trace::default()}); after(all,&mut h,scene,"above",start,clock); (h,all.trace.take().expect("kept"))
}
fn or_none(v:Option<f64>)->String{ v.map_or("none".into(),|v|format!("{v:.3}")) }
fn mean_of(v:&[f64])->Option<f64>{ (!v.is_empty()).then(||v.iter().sum::<f64>()/v.len() as f64) }
fn most_of(v:&[f64])->Option<f64>{ v.iter().copied().reduce(f64::max) }
/// what tap number `k` met; `of` are the particles that are away later in the run that fails
fn told(case:&str,role:&str,r:&Trace,k:usize,of:&[usize]){
  let t=&r.taps[k]; let m=mean(&t.x); let u=mean(&t.before);
  // along the tap is down: how far along it from the middle, and how far from its axis
  let along:Vec<f64>=t.x.iter().map(|x|m[1]-x[1]).collect(); let e:Vec<f64>=t.x.iter().map(|x|((x[0]-m[0])*(x[0]-m[0])+(x[2]-m[2])*(x[2]-m[2])).sqrt()).collect();
  let w=|i:usize|2.6*(1.0-e[i]/0.13); let (s,z)=(|i:usize|-t.before[i][1],|i:usize|-t.after[i][1]);
  let met:Vec<usize>=(0..250).filter(|&i|e[i]<0.13).collect();
  let near=|i:usize,j:usize|(0..3).map(|c|(t.x[i][c]-t.x[j][c]).powi(2)).sum::<f64>().sqrt()<KERNEL;
  let (own,beside):(Vec<usize>,Vec<usize>)=(met.iter().copied().filter(|i|of.contains(i)).collect(),met.iter().copied().filter(|i|!of.contains(i)&&of.iter().any(|&l|near(*i,l)&&along[*i]<along[l])).collect());
  let share=|g:&[usize],off:f64|(!g.is_empty()).then(||g.iter().map(|&i|w(i).min((s(i)-off).max(0.0))).sum::<f64>()/g.iter().map(|&i|w(i)).sum::<f64>());
  let (b,a,d):(Vec<f64>,Vec<f64>,Vec<f64>)=(met.iter().map(|&i|s(i)).collect(),met.iter().map(|&i|z(i)).collect(),met.iter().map(|&i|t.density[i]/REST).collect());
  println!("TAP case {case} {role} tap {} at step {}: middle at {:.4} m, going {:.3} m/s along the tap; lowest particle at {:.4} m; floor's load {:.3} of the weight; {} particles nearer than 0.13 m: speed along the tap before, mean {} largest {}, after, mean {} largest {}; density before, mean {} largest {}",k+1,t.step,m[1],-u[1],low(&t.x),t.load/(mass()*250.0*G*DT),met.len(),or_none(mean_of(&b)),or_none(most_of(&b)),or_none(mean_of(&a)),or_none(most_of(&a)),or_none(mean_of(&d)),or_none(most_of(&d)));
  println!("R case {case} {role} tap {}: named particles {} of them, R {} R' {}; neighbours nearer to the finger {} of them, R {} R' {}; all under the tap {} of them, R {} R' {}",k+1,own.len(),or_none(share(&own,0.0)),or_none(share(&own,-u[1])),beside.len(),or_none(share(&beside,0.0)),or_none(share(&beside,-u[1])),met.len(),or_none(share(&met,0.0)),or_none(share(&met,-u[1])));
  for &i in of { println!("PARTICLE case {case} {role} tap {} number {i}: {:.4} m from the axis, {:.4} m over the middle, {:.4} m over the floor, speed along the tap {:.3} before and {:.3} after, tap gives {:.3}, density {:.3}",k+1,e[i],-along[i],t.x[i][1],s(i),z(i),w(i).max(0.0),t.density[i]/REST); }
  let end=r.taps.get(k+1).map_or(r.away.len(),|n|n.step); println!("AWAY case {case} {role} tap {}: after each step up to the next tap {:?}",k+1,r.away[t.step..end].iter().map(Vec::len).collect::<Vec<_>>());
}
fn kept(out:&str,case:&str,role:&str,r:&Trace,k:usize){
  let t=&r.taps[k]; let mut f=std::io::BufWriter::new(std::fs::File::create(format!("{out}/case{case}-{role}-tap{}.f64",k+1)).expect("file"));
  for c in t.x.iter().chain(&t.before).chain(&t.after).flatten().chain(&t.density){f.write_all(&c.to_le_bytes()).expect("write");}
}
fn replay(all:&mut All,out:&str){
  std::fs::create_dir_all(out).expect("dir");
  for case in &CASES {
    let (acted,fails,most)=again(all,case,case.start);
    println!("CASE {}: {}, {}, form {}, {acted}, taps above, clock {}, start {:02}: at most {most} away",case.name,if case.whole{"whole"}else{"band"},case.row,case.form,case.clock,case.start);
    // the first step with the most away, as in the LOOSE line; the episode began where the row of steps with any away did
    let peak=(0..fails.away.len()).find(|&n|fails.away[n].len()==most).expect("in the time of the taps"); let of=fails.away[peak].clone();
    let begin=(0..=peak).rev().take_while(|&n|!fails.away[n].is_empty()).last().expect("one is away");
    let last=fails.taps.iter().rposition(|t|t.step<=peak).expect("a tap before it"); let set=fails.taps.iter().rposition(|t|t.step<=begin).expect("a tap before it");
    println!("EPISODE case {}: first away after step {begin}, {} steps after tap {}, numbers {:?}; most away after step {peak}, {} steps after tap {}, numbers {of:?}; any away in {} other steps before",case.name,begin+1-fails.taps[set].step,set+1,fails.away[begin],peak+1-fails.taps[last].step,last+1,fails.away[..begin].iter().filter(|a|!a.is_empty()).count());
    // of the same row the next start that has the same cut and nothing away at any time
    let mut stays=None; for n in 1..20 { let start=(case.start-1+n)%20+1; let (cut,run,away)=again(all,case,start); println!("TRIED case {} start {start:02}: {cut}, at most {away} away",case.name); if away==0&&cut==acted {stays=Some((start,run));break;} }
    let (start,stays)=stays.expect("one stays whole"); println!("STAYS case {}: start {start:02}",case.name);
    let (rest,quiet)=at_rest(all,case.start,case.whole,case.clock,&format!("rest under the taps of case {}",case.name)); println!("REST case {}: start {:02}, at most {} away",case.name,case.start,rest.away);
    // from two taps before the one that set the first off, to the last before the most are away
    for k in set.saturating_sub(2)..=last { for (role,run) in [("fails",&fails),("stays",&stays),("rest",&quiet)] { assert!(run.taps.len()==80&&run.taps[k].step==fails.taps[k].step); told(case.name,role,run,k,&of); kept(out,case.name,role,run,k); } }
  }
}
/// a start that was never lifted: 80 taps from above, the first at once
fn resting(all:&mut All,seed:u64,whole:bool){
  let g=started(&gathered(all,seed,whole)); let mut sum=0xcbf2_9ce4_8422_2325u64; for c in g.x.iter().chain(&g.v).flatten(){ for b in c.to_le_bytes(){ sum=(sum^u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3); } }
  let pieces=groups(&g.x).len(); let (h,r)=at_rest(all,seed,whole,0,"rest, taps above, clock 0"); let end=groups(&h.x);
  println!("RESTING start {seed:04}: state {sum:016x} in {pieces} piece, {} taps, at most {} away at once, {} at the end, steps with any away {}, highest middle {:.3} m at a tap",r.taps.len(),h.away,250-end[0],r.away.iter().filter(|a|!a.is_empty()).count(),r.taps.iter().map(|t|mean(&t.x)[1]).fold(0.0,f64::max));
}
/// how far one tap from above moves a falling body: let go straight down at 2.2 m/s, tapped at the first step at which the
/// lowest particle has come down half of its height (C) or at the last before one is under 1 cm (D), each against the same run without the tap
fn moved(all:&mut All,seed:u64,whole:bool){
  let rest=started(&gathered(all,seed,whole)); let body=if whole{"whole"}else{"band"};
  for (name,high) in [("0.43",0.43),("0.49",0.49)] {
    let mut held=rest.copy(rest.name.clone()); let m=mean(&held.x); for _ in 0..180{all.step(&mut held,Some([m[0],high+G/45.0,m[2]]),"held for the release");} assert!((mean(&held.x)[1]-high).abs()<0.01);
    let mut free=held.copy(rest.name.clone()); let u=mean(&free.v); for v in &mut free.v{for c in 0..3{v[c]=(v[c]-u[c]+PAGE*[0.0,-1.0,0.0][c]).clamp(-CUT,CUT);}}
    // the body before every step and after the last, without the tap; `touch` is the first state on the floor
    let mut states=vec![free.copy(free.name.clone())]; for _ in 0..110{ all.step(&mut free,None,"moved"); states.push(free.copy(free.name.clone())); }
    let touch=|s:&[Hand]|s.iter().position(|h|low(&h.x)<0.01); let falls=|h:&Hand|-mean(&h.v)[1];
    let start=low(&states[0].x); let half=states.iter().position(|h|low(&h.x)<=start/2.0).expect("it falls"); let last=touch(&states).expect("it comes down")-1; assert!(half>0&&last>=half);
    for (moment,at) in [("C",half),("D",last)] {
      let from=&states[at]; let m=mean(&from.x); let near:Vec<usize>=(0..250).filter(|&i|((from.x[i][0]-m[0]).powi(2)+(from.x[i][2]-m[2]).powi(2)).sqrt()<0.065).collect();
      // the copy without a tap must go on exactly as the run it was taken from
      let mut same=from.copy(from.name.clone()); for n in 1..=12{ all.step(&mut same,None,"moved"); assert!(same.x==states[at+n].x&&same.v==states[at+n].v); }
      let mut h=from.copy(from.name.clone()); tap(&mut h,m,[0.0,-1.0,0.0]); let mut tapped=vec![]; for _ in at..110{ all.step(&mut h,None,"moved"); tapped.push(h.copy(h.name.clone())); }
      let by:Vec<f64>=(1..=12).map(|n|near.iter().map(|&i|states[at+n].x[i][1]-tapped[n-1].x[i][1]).sum::<f64>()/near.len() as f64).collect();
      let first=|n:Option<usize>|n.map_or("never".into(),|n|format!("{n}")); let on_floor=low(&from.x)<0.01;
      println!("MOVED {body}, {name} m, {moment}, start {seed:02}: tap {at} steps after letting go, {} particles, middle {:.4} m/s down at {:.4} m, lowest particle at {:.4} m; on the floor first after step {} without the tap and {} with it, counted from letting go; along the tap after 1 to 12 steps {:.5?} m",near.len(),falls(from),m[1],low(&from.x),first(touch(&states)),if on_floor{format!("{at} or before")}else{first(touch(&tapped).map(|n|at+n+1))},by);
    }
  }
}
