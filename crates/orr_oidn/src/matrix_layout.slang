// Which elements of a matrix of sums the threads of a subgroup hold, the driver's choice that
// `matrix_16x16x32_held.slang` relies on.
#include "orr_root.h"
import orr_shaders.abi;

using namespace linalg;

public struct LayoutRoot
{
    // A matrix by row, whose elements count from 1.
    int* matrix;
    // The elements each thread holds, 0 where it has none.
    int* held;
}

ORR_ROOT_INLINE(LayoutRoot);

[shader("compute")]
[numthreads(32, 1, 1)]
void read_layout()
{
    typealias Sums = CoopMat<int, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;
    Sums s = Sums.Load<CoopMatMatrixLayout.RowMajor>(root.matrix, 0, 16);
    bool known = WaveGetLaneCount() == 32 && s.GetLength() == 8;
    for (uint i = 0; i < 8; ++i)
        root.held[WaveGetLaneIndex() * 8 + i] = known ? s[i] : 0;
}
