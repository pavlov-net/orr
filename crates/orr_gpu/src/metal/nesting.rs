//! How deep the launches of a ray tracing pipeline nest the calls of its stages, which the
//! backend keeps stack for.

use std::collections::HashMap;

use orr_shaders::StageCalls;

/// What the stages of a ray tracing pipeline run of one another.
pub(crate) struct Nesting<'a> {
    /// What each stage's code runs ([`orr_shaders::Code::stage_calls`]), by stage index. It holds
    /// every call the code does, so a stage counts as calling a record it never reaches at run
    /// time.
    pub(crate) calls: Vec<&'a StageCalls>,
    /// Each callable record's stage.
    pub(crate) callables: Vec<Option<u32>>,
    /// The closest-hit and miss stages of the pipeline's records, any of which an invoke may run.
    pub(crate) invoked: Vec<u32>,
    /// [`RayPipelineDesc::max_recursion`](crate::RayPipelineDesc::max_recursion): a stage that many traces and invokes below a raygen
    /// traces and invokes nothing.
    pub(crate) max_recursion: u32,
}

impl Nesting<'_> {
    /// The most calls the launches of raygen stage `raygen` nest: 1 for a stage a raygen's call or
    /// invoke runs, 2 for a stage that one runs. A launch runs stage `runs(s)` for a record of
    /// stage `s`, or nothing where that is `None`, and with `trace` its traces nest a call of an
    /// intersection or any-hit stage. The error is a callable stage that a chain of calls leads back
    /// to.
    pub(crate) fn levels(
        &self,
        raygen: u32,
        runs: &dyn Fn(u32) -> Option<u32>,
        trace: bool,
    ) -> Result<u32, u32> {
        self.below(raygen, 0, runs, trace, &mut HashMap::new())
    }

    /// As [`Self::levels`], below `stage` where `traced` traces and invokes led to it. `found`
    /// holds the answers so far, and `None` for the stages a chain is at.
    fn below(
        &self,
        stage: u32,
        traced: u32,
        runs: &dyn Fn(u32) -> Option<u32>,
        trace: bool,
        found: &mut HashMap<(u32, u32), Option<u32>>,
    ) -> Result<u32, u32> {
        if let Some(known) = found.get(&(stage, traced)) {
            return known.ok_or(stage);
        }
        found.insert((stage, traced), None);
        let calls = self.calls[stage as usize];
        let record = |index: u32| self.callables.get(index as usize).copied().flatten();
        let called: Vec<u32> = match &calls.callables {
            Some(indices) => indices.iter().filter_map(|&i| record(i)).collect(),
            None => self.callables.iter().copied().flatten().collect(),
        };
        let mut levels = 0;
        for run in called.into_iter().filter_map(runs) {
            levels = levels.max(1 + self.below(run, traced, runs, trace, found)?);
        }
        if traced < self.max_recursion {
            if calls.invokes {
                for run in self.invoked.iter().filter_map(|&s| runs(s)) {
                    levels = levels.max(1 + self.below(run, traced + 1, runs, trace, found)?);
                }
            }
            if calls.traces {
                levels = levels.max(trace.into());
            }
        }
        found.insert((stage, traced), Some(levels));
        Ok(levels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A raygen that calls callable 0, traces and invokes; a closest-hit that calls callables 1
    /// and 2; a miss that traces and invokes; and callables 0 and 1, which call callable 2.
    #[test]
    fn launches_nest_the_calls_their_stages_hold() {
        let stage = |callables: &[u32], traces: bool| StageCalls {
            callables: Some(callables.to_vec()),
            traces,
            invokes: traces,
        };
        let mut calls = vec![
            stage(&[0], true),
            stage(&[1, 2], false),
            stage(&[], true),
            stage(&[2], false),
            stage(&[2], false),
            stage(&[], false),
        ];
        let levels = |calls: &[StageCalls], max_recursion, without: Option<u32>, trace| {
            let nesting = Nesting {
                calls: calls.iter().collect(),
                callables: vec![Some(3), Some(4), Some(5)],
                invoked: vec![1, 2],
                max_recursion,
            };
            nesting.levels(0, &|s| (Some(s) != without).then_some(s), trace)
        };
        // The closest-hit the raygen invokes, callable 1 below it and callable 2 below that; the
        // miss at the recursion's end traces nothing.
        assert_eq!(levels(&calls, 1, None, false), Ok(3));
        assert_eq!(levels(&calls, 1, None, true), Ok(3));
        // The miss's invoke runs the closest-hit a level deeper.
        assert_eq!(levels(&calls, 2, None, true), Ok(4));
        // A launch without callable 1's stage runs only the closest-hit's call of callable 2.
        assert_eq!(levels(&calls, 1, Some(4), false), Ok(2));
        // An index that is no constant may be any callable's.
        calls[0].callables = None;
        assert_eq!(levels(&calls, 1, None, false), Ok(3));
        // Callable 2 calls callable 0, which calls it.
        calls[5].callables = Some(vec![0]);
        assert_eq!(levels(&calls, 1, None, false), Err(3));
        // A raygen that only traces calls nothing but what its trace does.
        calls[0] = StageCalls {
            callables: Some(Vec::new()),
            traces: true,
            invokes: false,
        };
        assert_eq!(levels(&calls, 1, None, false), Ok(0));
        assert_eq!(levels(&calls, 1, None, true), Ok(1));
    }
}
