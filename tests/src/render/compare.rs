//! An earlier run's records, for the report to set this run's single-frame figures against.
//! [`COMPARE_VAR`] names a copy of that run's `target/render`, which the next run rewrites; a
//! relative path is from the workspace's root, and an empty one is none.
//! Each scene's record says what rendered it, since a filtered run leaves the records of the
//! scenes it skipped from runs before.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::single_frame::SingleFrame;
use setup::workspace_root;

/// The variable naming the earlier run's directory.
pub const COMPARE_VAR: &str = "ORR_RENDER_COMPARE";

/// The directory [`COMPARE_VAR`] names, if it names one.
pub fn requested() -> Option<PathBuf> {
    let dir = std::env::var_os(COMPARE_VAR).filter(|d| !d.is_empty())?;
    Some(workspace_root().join(dir))
}

/// Where a run under `out` keeps the record and images of the scene at `path`: `<path>.run`, so
/// that no scene's sits inside another's.
pub fn records(out: &Path, path: &str) -> PathBuf {
    out.join(format!("{path}.run"))
}

/// What rendered a run, which its `run.json` and each of its scenes' records carry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RunInfo {
    pub rev: String,
    /// The complete playlist's budget, not the quick one's.
    pub complete: bool,
    pub frames: u32,
    pub warmup: u32,
    pub specialize: bool,
    /// The GPU and its driver, which frame times depend on.
    pub gpu: String,
}

#[derive(Deserialize)]
struct Record {
    /// None in a record from before runs were compared.
    run: Option<RunInfo>,
    /// None where the run couldn't hash the scene's files.
    content: Option<String>,
    #[serde(default)]
    extent: [u32; 2],
    real_time: Mode,
}

#[derive(Deserialize)]
struct Mode {
    single_frame: Option<SingleFrame>,
    /// Why there are none, where the run recorded it.
    #[serde(default)]
    single_frame_error: Option<String>,
}

/// A scene's figures in an earlier run.
#[derive(Clone, Debug, Serialize)]
pub struct Then {
    pub figures: SingleFrame,
    /// The revision that rendered them.
    pub rev: String,
    /// Whether they were rendered on the same GPU and driver, so that frame times compare.
    pub same_gpu: bool,
}

/// The earlier run's directory, against this run.
#[derive(Debug)]
pub struct Earlier {
    dir: PathBuf,
    now: RunInfo,
}

impl Earlier {
    /// The directory [`COMPARE_VAR`] names, if it does, for this run `now`, whose records are
    /// under `out`; or why it can't be compared with.
    pub fn from_env(out: &Path, now: RunInfo) -> Option<Result<Self, String>> {
        let dir = requested()?;
        Some(match (dir.canonicalize(), out.canonicalize()) {
            (Err(e), _) => Err(format!("{}: {e}", dir.display())),
            (Ok(d), Ok(o)) if d == o => Err(format!(
                "{} is this run's own directory, not a copy of an earlier run's",
                dir.display()
            )),
            _ => Ok(Self { dir, now }),
        })
    }

    /// The earlier figures of the scene at `path`, which this run cooked from files of
    /// `content` and rendered at `extent` to `now`, or why there are none that compare.
    pub fn scene(
        &self,
        path: &str,
        content: &str,
        extent: [u32; 2],
        now: &SingleFrame,
    ) -> Result<Then, String> {
        let file = records(&self.dir, path).join("record.json");
        if !file.exists() {
            return Err("the earlier run has no record of it".into());
        }
        let text =
            std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let record: Record =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))?;
        let Some(then) = &record.run else {
            return Err("the earlier run predates single-frame figures".into());
        };
        let now_run = &self.now;
        let budget = |r: &RunInfo| (r.complete, r.frames, r.warmup, r.specialize);
        if budget(then) != budget(now_run) {
            let describe = |r: &RunInfo| {
                format!(
                    "the {} playlist's budget of {} frames after {} warmup, specialize={}",
                    if r.complete { "complete" } else { "quick" },
                    r.frames,
                    r.warmup,
                    r.specialize
                )
            };
            return Err(format!(
                "{} rendered it with {}, this run with {}",
                then.rev,
                describe(then),
                describe(now_run)
            ));
        }
        match &record.content {
            None => return Err(format!("{} couldn't hash its files", then.rev)),
            Some(c) if c != content => {
                return Err(format!("{} cooked other files for it", then.rev));
            }
            Some(_) => {}
        }
        if record.extent != extent {
            return Err(format!(
                "{} rendered it at {:?}, this run at {extent:?}",
                then.rev, record.extent
            ));
        }
        let Mode {
            single_frame,
            single_frame_error,
        } = record.real_time;
        let figures = single_frame.ok_or_else(|| match single_frame_error {
            Some(why) => format!("{} has no single-frame figures for it: {why}", then.rev),
            None => format!("{} has no single-frame figures for it", then.rev),
        })?;
        if figures.frames != now.frames {
            return Err(format!(
                "{} read back {} single frames a run, this run {}",
                then.rev, figures.frames, now.frames
            ));
        }
        if figures.gap != now.gap {
            let describe = |gap: u32| match gap {
                0 => "inside its mean".to_string(),
                g => format!("{g} frames apart after its mean"),
            };
            return Err(format!(
                "{} read back single frames {}, this run {}",
                then.rev,
                describe(figures.gap),
                describe(now.gap)
            ));
        }
        let names = |s: &SingleFrame| s.tiles.iter().map(|t| t.name.clone()).collect::<Vec<_>>();
        if names(&figures) != names(now) {
            return Err(format!("{} measured other tiles", then.rev));
        }
        Ok(Then {
            figures,
            rev: then.rev.clone(),
            same_gpu: then.gpu == now_run.gpu,
        })
    }
}
