//! Device selection over ggml's device list, matched by PCI id or description, never by index.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Gpu,
    IntegratedGpu,
    Cpu,
    Other,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Dev {
    /// Index the NeMo-Speech.cpp config expects: position among GPU and integrated GPU
    /// devices in ggml order (runtime/ggml/backend.cpp), -1 for other kinds.
    pub index_in_backend: i32,
    pub backend: String,
    pub description: String,
    pub device_id: Option<String>,
    pub kind: Kind,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Want {
    Auto,
    Cpu,
    Pci(String),
    /// k is 1-based among devices sharing the description; 0 means not given (the first).
    Name { description: String, k: usize },
}

pub fn parse_want(s: &str) -> Want {
    let t = s.trim();
    if t == "auto" {
        return Want::Auto;
    }
    if t == "cpu" {
        return Want::Cpu;
    }
    if let Some(rest) = t.strip_prefix("pci:") {
        return Want::Pci(rest.trim().to_ascii_lowercase());
    }
    if let Some(pos) = t.rfind('#') {
        let digits = &t[pos + 1..];
        if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
            if let Ok(k) = digits.parse::<usize>() {
                if k >= 1 {
                    return Want::Name { description: t[..pos].trim().to_string(), k };
                }
            }
        }
    }
    Want::Name { description: t.to_string(), k: 0 }
}

fn is_gpu(d: &Dev) -> bool {
    matches!(d.kind, Kind::Gpu | Kind::IntegratedGpu)
}

/// Linux: a discrete Vulkan GPU. macOS: Apple silicon's Metal GPU, which ggml may report as integrated.
fn auto_eligible(d: &Dev) -> bool {
    if cfg!(target_os = "macos") {
        is_gpu(d)
    } else {
        d.kind == Kind::Gpu && d.backend == "Vulkan"
    }
}

fn not_found(devs: &[Dev], what: &str) -> String {
    let list: Vec<String> = devs
        .iter()
        .filter(|d| is_gpu(d))
        .map(|d| match &d.device_id {
            Some(id) => format!("\"{}\" (pci:{})", d.description, id),
            None => format!("\"{}\"", d.description),
        })
        .collect();
    format!("no device matches {what}; available: {}", if list.is_empty() { "none".to_string() } else { list.join(", ") })
}

/// Ok(None) means CPU. Err carries the device_not_found message.
pub fn choose<'a>(devs: &'a [Dev], want: &Want) -> Result<Option<&'a Dev>, String> {
    match want {
        Want::Cpu => Ok(None),
        Want::Auto => Ok(devs.iter().find(|d| auto_eligible(d))),
        Want::Pci(id) => devs
            .iter()
            .filter(|d| is_gpu(d))
            .find(|d| d.device_id.as_deref().map(|x| x.to_ascii_lowercase()) == Some(id.clone()))
            .map(Some)
            .ok_or_else(|| not_found(devs, &format!("pci:{id}"))),
        Want::Name { description, k } => {
            let nth = if *k == 0 { 1 } else { *k };
            devs.iter()
                .filter(|d| is_gpu(d) && d.description.trim() == description.as_str())
                .nth(nth - 1)
                .map(Some)
                .ok_or_else(|| not_found(devs, &format!("\"{description}\"{}", if *k > 0 { format!(" #{k}") } else { String::new() })))
        }
    }
}

/// The `device` field of the hello line.
pub fn label(want: &Want, dev: Option<&Dev>) -> String {
    match dev {
        None => "cpu".to_string(),
        Some(d) => match want {
            Want::Name { k, .. } if *k > 0 => format!("gpu:{}#{}", d.description.trim(), k),
            _ => format!("gpu:{}", d.description.trim()),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(i: i32, backend: &str, desc: &str, id: Option<&str>, kind: Kind) -> Dev {
        Dev { index_in_backend: i, backend: backend.into(), description: desc.into(), device_id: id.map(String::from), kind }
    }

    fn fake() -> Vec<Dev> {
        vec![
            dev(0, "Vulkan", "Intel Graphics", Some("0000:00:02.0"), Kind::IntegratedGpu),
            dev(1, "Vulkan", "NVIDIA Card", Some("0000:01:00.0"), Kind::Gpu),
            dev(2, "Vulkan", "NVIDIA Card", Some("0000:02:00.0"), Kind::Gpu),
            dev(-1, "CPU", "Some CPU", None, Kind::Cpu),
        ]
    }

    #[test]
    fn parses_forms() {
        assert_eq!(parse_want("auto"), Want::Auto);
        assert_eq!(parse_want(" cpu "), Want::Cpu);
        assert_eq!(parse_want("pci:0000:01:00.0"), Want::Pci("0000:01:00.0".into()));
        assert_eq!(parse_want("NVIDIA Card"), Want::Name { description: "NVIDIA Card".into(), k: 0 });
        assert_eq!(parse_want("NVIDIA Card#2"), Want::Name { description: "NVIDIA Card".into(), k: 2 });
        assert_eq!(parse_want("Card#x"), Want::Name { description: "Card#x".into(), k: 0 });
        assert_eq!(parse_want("Card#0"), Want::Name { description: "Card#0".into(), k: 0 });
    }

    #[test]
    #[cfg(not(target_os = "macos"))]
    fn auto_skips_integrated() {
        let d = fake();
        assert_eq!(choose(&d, &Want::Auto).unwrap().unwrap().index_in_backend, 1);
        let only_igpu = vec![d[0].clone(), d[3].clone()];
        assert!(choose(&only_igpu, &Want::Auto).unwrap().is_none());
    }

    #[test]
    #[cfg(target_os = "macos")]
    fn auto_takes_the_metal_gpu_even_when_integrated() {
        let metal_igpu = vec![dev(0, "Metal", "Apple M", None, Kind::IntegratedGpu), dev(-1, "CPU", "Some CPU", None, Kind::Cpu)];
        assert_eq!(choose(&metal_igpu, &Want::Auto).unwrap().unwrap().index_in_backend, 0);
        let metal_gpu = vec![dev(0, "Metal", "Apple M", None, Kind::Gpu)];
        assert_eq!(choose(&metal_gpu, &Want::Auto).unwrap().unwrap().index_in_backend, 0);
        assert!(choose(&[dev(-1, "CPU", "Some CPU", None, Kind::Cpu)], &Want::Auto).unwrap().is_none());
    }

    #[test]
    fn pci_matches_id() {
        let d = fake();
        assert_eq!(choose(&d, &parse_want("pci:0000:02:00.0")).unwrap().unwrap().index_in_backend, 2);
        assert_eq!(choose(&d, &parse_want("pci:0000:00:02.0")).unwrap().unwrap().index_in_backend, 0);
        assert!(choose(&d, &parse_want("pci:0000:09:00.0")).is_err());
    }

    #[test]
    fn description_first_and_kth() {
        let d = fake();
        assert_eq!(choose(&d, &parse_want("NVIDIA Card")).unwrap().unwrap().index_in_backend, 1);
        assert_eq!(choose(&d, &parse_want("NVIDIA Card#1")).unwrap().unwrap().index_in_backend, 1);
        assert_eq!(choose(&d, &parse_want("NVIDIA Card#2")).unwrap().unwrap().index_in_backend, 2);
        assert!(choose(&d, &parse_want("NVIDIA Card#3")).is_err());
        assert_eq!(choose(&d, &parse_want("  Intel Graphics ")).unwrap().unwrap().index_in_backend, 0);
    }

    #[test]
    fn match_is_case_sensitive_and_exact() {
        let d = fake();
        assert!(choose(&d, &parse_want("nvidia card")).is_err());
        assert!(choose(&d, &parse_want("NVIDIA")).is_err());
        let msg = choose(&d, &parse_want("nothing")).unwrap_err();
        assert!(msg.contains("NVIDIA Card") && msg.contains("Intel Graphics"));
        assert!(!msg.contains("Some CPU"));
    }

    #[test]
    fn cpu_and_labels() {
        let d = fake();
        assert!(choose(&d, &Want::Cpu).unwrap().is_none());
        let w = parse_want("NVIDIA Card#2");
        assert_eq!(label(&w, choose(&d, &w).unwrap()), "gpu:NVIDIA Card#2");
        let w = parse_want("NVIDIA Card");
        assert_eq!(label(&w, choose(&d, &w).unwrap()), "gpu:NVIDIA Card");
        assert_eq!(label(&Want::Cpu, None), "cpu");
    }
}
