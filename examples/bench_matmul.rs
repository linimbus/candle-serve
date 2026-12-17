use candle_core::{Device, Tensor};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let dev = Device::Cpu;
    for (name, n, k) in [
        ("lm_head", 151936usize, 896usize),
        ("mlp", 4864, 896),
        ("attn", 896, 896),
    ] {
        for contiguous in [false, true] {
            let a = Tensor::randn(0f32, 1f32, (1, k), &dev)?;
            let w = Tensor::randn(0f32, 1f32, (n, k), &dev)?;
            let wt = w.t()?;
            let wt = if contiguous { wt.contiguous()? } else { wt };
            for _ in 0..2 {
                let _ = a.matmul(&wt)?;
            }
            let t = Instant::now();
            let iters = 20;
            for _ in 0..iters {
                let _ = a.matmul(&wt)?;
            }
            let ms = t.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            println!("{name}: {n}x{k} contiguous={contiguous} -> {ms:.3} ms/call");
        }
    }
    Ok(())
}
