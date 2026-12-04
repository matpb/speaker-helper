mod common;
use common::*;

fn hello(args: &[&str]) -> serde_json::Value {
    let r = run(args, vec![]);
    assert_eq!(r.code, Some(0), "args {args:?}: {:?} {}", r.lines, r.stderr);
    assert_eq!(r.lines.len(), 2, "hello then final: {:?}", r.lines);
    r.json().remove(0)
}

fn with_device<'a>(model: &'a str, device: &'a str) -> Vec<&'a str> {
    let mut a = base_args(model);
    let i = a.iter().position(|x| *x == "--device").unwrap();
    a[i + 1] = device;
    a
}

#[test]
fn every_device_form_selects_the_same_gpu() {
    let Some(m) = need("SH_MODEL") else { return };
    let model = m.to_str().unwrap();
    let auto = hello(&base_args(model));
    let label = auto["device"].as_str().unwrap().to_string();
    let name = label.strip_prefix("gpu:").expect("auto picked a GPU").to_string();
    let id = auto["device_id"].as_str().map(String::from);

    let by_name = hello(&with_device(model, &name));
    assert_eq!(by_name["device"], label.as_str());
    let kth = format!("{name}#1");
    let by_k = hello(&with_device(model, &kth));
    assert_eq!(by_k["device"], format!("{label}#1").as_str());
    if let Some(id) = id {
        let pci = format!("pci:{id}");
        let by_pci = hello(&with_device(model, &pci));
        assert_eq!(by_pci["device"], label.as_str());
        assert_eq!(by_pci["device_id"], id.as_str());
    }
    let missing = format!("{name}#99");
    let r = run(&with_device(model, &missing), vec![]);
    assert_eq!((r.code, r.last_error_code().as_deref()), (Some(2), Some("device_not_found")));
    let r = run(&with_device(model, "cpu"), vec![]);
    assert_eq!((r.code, r.last_error_code().as_deref()), (Some(2), Some("not_supported")));
    println!("DEVICE forms ok for {label}");
}
