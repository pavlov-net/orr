// Gets `root.scene`, which the test leaves at address 0: `Tlas.get()` aborts.
#include "orr_root.h"
import orr_shaders.abi;

struct Root
{
    uint* out;
    Tlas scene;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    root.scene.get();
    *root.out = 1;
}
