//! Networks that learn while frames render: how fast their error falls and what a step costs.
//! `ORR_NN_STEPS` and `ORR_NN_COUNT` set the steps and the samples a step.

use orr_gpu::{GpuPtr, Hazards, Stages};
use orr_lighting::nn::{Learner, Network};
use tests::lighting::shaders::nn_learn_test::{self, Root};
use tests::lighting::{device, pipeline, readback, render, run};

#[test]
fn learns_while_frames_render() {
    let d = device();
    let var = |name, or| std::env::var(name).map_or(or, |s| s.parse().unwrap());
    let coop = !d.caps().cooperative_vector.is_empty();
    let fast = coop || cfg!(target_vendor = "apple");
    let steps: u32 = var("ORR_NN_STEPS", if fast { 1600 } else { 200 });
    let count: u32 = var("ORR_NN_COUNT", if fast { 16_384 } else { 1024 });
    for (name, hidden, layers) in [("32x2", 32, 2), ("64x2", 64, 2), ("64x3", 64, 3)] {
        if !fast && hidden > 32 {
            continue;
        }
        let mut sizes = vec![36];
        sizes.extend(vec![hidden; layers]);
        sizes.push(4);
        let mut list = render().command_list().unwrap();
        let mut learner = Learner::new(d, &mut list, &Network::new(&sizes, 5), count).unwrap();
        run(list);
        let learn = pipeline(&nn_learn_test::MODULE, &format!("learn_{name}"));
        let ask = pipeline(&nn_learn_test::MODULE, &format!("ask_{name}"));
        let losses = readback::<f32>(u64::from(count), "losses");
        let mean = || losses.as_slice().unwrap().iter().sum::<f32>() / count as f32;
        let (mut first, mut last) = (0.0, 0.0);
        let mut times = [Vec::new(), Vec::new()];
        for step in 0..steps {
            let mut list = render().command_list().unwrap();
            list.set_exact_timing(true);
            let root = Root {
                learner: learner.gpu(),
                net: GpuPtr::NULL,
                out: losses.gpu(),
                count,
                seed: step + 1,
            };
            list.begin_pass("learn", false);
            list.dispatch_inline(&learn, &root, [count.div_ceil(32), 1, 1]);
            list.end_pass();
            list.begin_pass("step", false);
            learner.step(&mut list, 2e-3, 0.98, true);
            list.end_pass();
            list.barrier(Stages::ALL, Stages::HOST, Hazards::empty());
            let point = run(list);
            for (p, t) in d.pass_results(point).unwrap().iter().zip(&mut times) {
                t.push(p.gpu_ms);
            }
            last = mean();
            if step == 0 {
                first = last;
            }
        }
        let mut list = render().command_list().unwrap();
        let root = Root {
            learner: GpuPtr::NULL,
            net: learner.network().gpu(),
            out: losses.gpu(),
            count,
            seed: 0x7e57,
        };
        list.dispatch_inline(&ask, &root, [count.div_ceil(32), 1, 1]);
        list.barrier(Stages::ALL, Stages::HOST, Hazards::empty());
        run(list);
        let asked = mean();
        let ms = times.map(|mut t| {
            t.sort_by(f64::total_cmp);
            t[t.len() / 2]
        });
        log::info!(
            "{name}: loss {first:.4} to {last:.5} in {steps} steps, {asked:.5} asked after; {:.4} ms samples, {:.4} ms step",
            ms[0],
            ms[1]
        );
        assert!(last < 0.2 * first && asked < 0.2 * first);
    }
}

/// `net_learn_inputs` gives the slopes that float math does, whether all lanes call or some.
#[test]
fn input_slopes_match_float_math() {
    let d = device();
    let count = 2048;
    for (name, hidden, layers) in [("32x2", 32, 2), ("64x3", 64, 3)] {
        let mut sizes = vec![36];
        sizes.extend(vec![hidden; layers]);
        sizes.push(4);
        let pipeline = pipeline(&nn_learn_test::MODULE, &format!("slopes_{name}"));
        for seed in [2, 3] {
            let mut list = render().command_list().unwrap();
            let learner = Learner::new(d, &mut list, &Network::new(&sizes, 5), count).unwrap();
            let out = readback::<f32>(2 * u64::from(count), "slope errors");
            let root = Root {
                learner: learner.gpu(),
                net: learner.network().gpu(),
                out: out.gpu(),
                count,
                seed,
            };
            list.dispatch_inline(&pipeline, &root, [count.div_ceil(32), 1, 1]);
            list.barrier(Stages::ALL, Stages::HOST, Hazards::empty());
            run(list);
            // Half floats turn a unit near its cutoff on or off, which moves that sample's slopes far.
            let mut errors: Vec<f32> = (out.as_slice().unwrap().chunks(2))
                .filter(|c| c[1] > 0.0)
                .map(|c| (c[0] / c[1]).sqrt())
                .collect();
            errors.sort_by(f32::total_cmp);
            let median = errors[errors.len() / 2];
            log::info!("{name}, seed {seed}: median error {median:.5}");
            assert!(errors.len() > count as usize / 2 && median < 2e-3, "{name}: {median}");
        }
    }
}
