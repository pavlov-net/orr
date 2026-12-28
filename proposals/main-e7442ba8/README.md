The three pull requests on main e7442ba8 (2026-12-28), for review and the last checks. Measurements go on with main-721b578a/.

- correct-gpu-times.patch: the first pull request.
- light-cache-forgets-when-lights-change.patch: the second. main-aaed2045's copy no longer applies: #448 changed a line beside one of its own.
- glass-and-light-picking.patch: the third.
- recorder-with-forest.patch: the recorder, for measuring.

They stack in any order, also with #452 (sunlit pixels) and #446.
