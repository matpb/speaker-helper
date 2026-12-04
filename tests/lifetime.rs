mod common;
use common::*;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn second_of_noise() -> Vec<u8> {
    let samples: Vec<f32> = (0..FRAME).map(|i| ((i * 7919) % 2000) as f32 / 40000.0 - 0.025).collect();
    encode_frames(&samples, FRAME)
}

#[test]
fn eof_gives_final_and_exit_within_two_seconds() {
    let Some(m) = need("SH_MODEL") else { return };
    let mut live = spawn_live(&base_args(m.to_str().unwrap()));
    let mut stdin = live.stdin.take().unwrap();
    stdin.write_all(&second_of_noise()).unwrap();
    stdin.flush().unwrap();
    let mut step_at = None;
    let mut got_final = None;
    let deadline = Instant::now() + Duration::from_secs(120);
    let mut n = 0;
    while Instant::now() < deadline {
        let Ok((at, line)) = live.rx.recv_timeout(Duration::from_secs(60)) else { break };
        n += 1;
        if line.contains("\"type\":\"step\"") {
            step_at = Some(at);
            break;
        }
    }
    let step_at = step_at.expect("a step line");
    drop(stdin);
    loop {
        match live.rx.recv_timeout(Duration::from_secs(30)) {
            Ok((at, line)) if line.contains("\"type\":\"final\"") => {
                got_final = Some(at);
                break;
            }
            Ok(_) => continue,
            Err(_) => break,
        }
    }
    let status = live.child.wait().unwrap();
    let exit_after = step_at.elapsed();
    assert!(n >= 2, "hello then step");
    assert!(got_final.is_some(), "final line");
    assert_eq!(status.code(), Some(0));
    println!("LIFETIME eof_to_exit_secs={:.2}", exit_after.as_secs_f64());
    assert!(got_final.unwrap().duration_since(step_at) < Duration::from_secs(2), "final took too long after the step");
}

#[test]
fn lease_expires_without_frames() {
    let Some(m) = need("SH_MODEL") else { return };
    let mut args = base_args(m.to_str().unwrap());
    let i = args.iter().position(|a| *a == "--lease-secs").unwrap();
    args[i + 1] = "2";
    let mut live = spawn_live(&args);
    let _keep_open = live.stdin.take();
    let (_, hello) = live.rx.recv_timeout(Duration::from_secs(60)).expect("hello");
    assert!(hello.contains("\"type\":\"hello\""));
    let t0 = Instant::now();
    let (at, fin) = live.rx.recv_timeout(Duration::from_secs(4)).expect("final within 4 s of hello");
    assert!(fin.contains("\"type\":\"final\"") && fin.contains("\"turns\":[]"), "{fin}");
    let status = live.child.wait().unwrap();
    let total = t0.elapsed();
    println!("LIFETIME lease_final_secs={:.2} exit_secs={:.2}", at.duration_since(t0).as_secs_f64(), total.as_secs_f64());
    assert_eq!(status.code(), Some(0));
    assert!(total < Duration::from_secs(4), "exit took {total:?}");
}

fn gone(pid: i32) -> bool {
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Err(_) => true,
        Ok(s) => s.rsplit(')').next().map_or(false, |rest| rest.trim_start().starts_with('Z')),
    }
}

#[test]
fn helper_dies_when_its_parent_is_killed() {
    let Some(m) = need("SH_MODEL") else { return };
    let helper = format!(
        "{BIN} --protocol 1 --diar-model {} --preset streaming --device auto --lease-secs 0 --embeddings false <&0 2>/dev/null & echo $!; wait",
        m.display()
    );
    let mut sh = Command::new("sh").args(["-c", &helper]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    let _keep_stdin_open = sh.stdin.take();
    let mut out = BufReader::new(sh.stdout.take().unwrap());
    let mut first = String::new();
    out.read_line(&mut first).unwrap();
    let pid: i32 = first.trim().parse().expect("helper pid");
    let mut hello = String::new();
    out.read_line(&mut hello).unwrap();
    assert!(hello.contains("\"type\":\"hello\""), "hello line, got {hello:?}");
    assert!(!gone(pid), "helper should be running");
    let t0 = Instant::now();
    sh.kill().unwrap();
    let _ = sh.wait();
    let deadline = t0 + Duration::from_secs(35);
    while !gone(pid) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
    }
    let secs = t0.elapsed().as_secs_f64();
    println!("PDEATHSIG kill_to_gone_secs={secs:.2}");
    assert!(gone(pid), "helper {pid} still alive 35 s after its parent was killed");
}
