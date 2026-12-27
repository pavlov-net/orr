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
    let steps: u32 = var("ORR_NN_STEPS", if coop { 1600 } else { 200 });
    let count: u32 = var("ORR_NN_COUNT", if coop { 16_384 } else { 1024 });
    for (name, hidden, layers) in [("32x2", 32, 2), ("64x2", 64, 2), ("64x3", 64, 3)] {
        if !coop && hidden > 32 {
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
