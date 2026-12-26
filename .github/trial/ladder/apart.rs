// The five runs in which particles came away and beside each a start that stays whole, every step taken apart into what
// changed each speed, from letting go to the step with the most away.

/// the next start of the same row that stays whole, as the replay found it
const WHOLE:[u64;5]=[3,9,19,10,16];
/// how many steps of the pull are kept before letting go, for the two recordings
const BEFORE:usize=60;
const FILMED:&str="2";
fn numbers(f:&mut impl Write,of:&[V]){ for c in of.iter().flatten(){f.write_all(&c.to_le_bytes()).expect("write");} }
fn centimetres(f:&mut impl Write,of:&[V]){ for c in of.iter().flatten(){f.write_all(&((c*100.0) as f32).to_le_bytes()).expect("write");} }
fn apart(all:&mut All,out:&str){
  std::fs::create_dir_all(out).expect("dir");
  println!("TERMS drag pull soft cut weight pairs1 pairs2 pairs3 pairs4 floor1 floor2 floor3 floor4 stop viscosity cohesion");
  for (case,start) in CASES.iter().zip(WHOLE) {
    let mut steps=0;
    for (role,seed) in [("fails",case.start),("stays",start)] {
      // once as before and once taken apart: the same bits after every step
      all.tell=false; let (_,plain,_)=again(all,case,seed); all.tell=true; let (acted,run,most)=again(all,case,seed); all.tell=false;
      assert!(plain.steps.is_empty()&&!run.steps.is_empty()&&run.taps.len()==80&&run.away.len()==660);
      println!("SAME case {} {role}: {} {:016x} {:016x}",case.name,plain.sum==run.sum&&plain.away==run.away,plain.sum,run.sum);
      if role=="fails" { steps=(0..run.away.len()).find(|&n|run.away[n].len()==most).expect("in the time of the taps")+1; } else { assert!(most==0); }
      println!("RUN case {} {role}: start {seed:02}, {}, {}, form {}, {acted}, clock {}, at most {most} away; parts of steps 0 to {}; particles a cut of each particle would change {}, a cut of the middle {}; at rest {:?} steps after the last tap; {} steps in all; taps before steps {:?}",case.name,if case.whole{"whole"}else{"band"},case.row,case.form,case.clock,steps-1,run.changed[0],run.changed[1],run.rest,run.steps.len(),run.taps.iter().map(|t|t.step).collect::<Vec<_>>());
      for (n,of) in run.away.iter().enumerate().filter(|a|!a.1.is_empty()) { println!("AWAY case {} {role} after step {n}: {of:?}",case.name); }
      let file=|name:String|std::io::BufWriter::new(std::fs::File::create(format!("{out}/{name}")).expect("file"));
      let mut f=file(format!("case{}-{role}.f64",case.name));
      for (n,s) in run.steps[..steps].iter().enumerate() {
        // places and speeds before the tap, speeds after it, the sixteen terms, places and speeds after the step: each
        // 250 x 3; then the 250 densities and the largest place and speed met on the way
        let before=run.taps.iter().find(|t|t.step==n).map_or(&s.v,|t|&t.before);
        numbers(&mut f,&s.x); numbers(&mut f,before); numbers(&mut f,&s.v);
        for k in 0..16 { numbers(&mut f,&s.terms.iter().map(|t|t[k]).collect::<Vec<_>>()); }
        numbers(&mut f,&s.after[0]); numbers(&mut f,&s.after[1]);
        for c in s.density.iter().chain(&s.most){f.write_all(&c.to_le_bytes()).expect("write");}
      }
      f.flush().expect("write");
      // the places from letting go to the end; the page carries a body back by whole 2 m between two steps, undone here
      let mut way=vec![run.steps[0].x.clone()]; let mut back=[0.0;3];
      for (n,s) in run.steps.iter().enumerate() {
        if n>0 { for c in 0..3 { back[c]+=2.0*((run.steps[n-1].after[0][0][c]-s.x[0][c])/2.0).round(); } }
        way.push(s.after[0].iter().map(|p|[0,1,2].map(|c|p[c]+back[c])).collect());
      }
      println!("CARRIED BACK case {} {role}: {back:?} m",case.name);
      if role=="fails" { let mut f=file(format!("case{}-fails.f32",case.name)); for x in &way{centimetres(&mut f,x);} f.flush().expect("write"); }
      if case.name==FILMED { assert!(all.past.len()==BEFORE+1&&all.past[BEFORE]==run.steps[0].x);
        let mut f=file(format!("pull85-tapped-{seed:03}.f32")); for x in all.past.iter().chain(&way[1..]){centimetres(&mut f,x);} f.flush().expect("write"); }
    }
  }
}
