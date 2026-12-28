The three pull requests on main e7442ba8 (2026-12-28), for review and the last checks. Measurements go on with main-721b578a/.

- correct-gpu-times.patch: the first pull request.
- light-cache-forgets-when-lights-change.patch: the second. main-aaed2045's copy no longer applies: #448 changed a line beside one of its own.
- glass-and-light-picking.patch: the third.
- recorder-with-forest.patch: the recorder, for measuring.

They stack in any order, also with #452 (sunlit pixels) and #446.

2026-12-28 04:10Z: the timing fixes are also on branch pavlov/project-thread-mxyq1s, two commits on main 902eae6b. #452 has landed.

2026-12-28 05:20Z: glass-and-light-picking.patch changed after a code review. The counts of walks through glass now take effect from the next frame, so two views of
a frame repeat; both new draws follow the view's seed; and with sparse paths a full path that finds no settled cell feeds it again. The version that all
measurements up to now used is older/glass-and-light-picking-before-review.patch. The new one builds, lints and passes the CPU tests; not run on a GPU yet.

2026-12-28 05:45Z: simplified once more, same picture intended: one draw per search through glass instead of three copies, and the counts have named fields.
SHA-256 dfb8653672ab7277a3c91ec158c3b6f80c66b9f85114079d2f7d9acaf532f876. Lints and CPU tests pass. The version before is in older/.
