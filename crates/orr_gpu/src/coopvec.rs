//! Cooperative-vector matrix formats, alike on every backend.

use crate::ComponentType;

/// Matrices start at multiples of this many bytes. The driver neither faults nor reports
/// a misaligned matrix, so conversions check it.
pub const MATRIX_ALIGN: u64 = 64;

/// How a cooperative-vector matrix lays out its elements.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MatrixLayout {
    /// Rows one after another, [`MatrixFormat::stride`] apart.
    RowMajor,
    /// Columns one after another, [`MatrixFormat::stride`] apart.
    ColumnMajor,
    /// The device's layout for inference; kernels multiply with matrices in it.
    InferencingOptimal,
    /// The device's layout for training.
    TrainingOptimal,
}

/// The element type and layout of a matrix.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MatrixFormat {
    /// The element type.
    pub component: ComponentType,
    /// How the elements are laid out.
    pub layout: MatrixLayout,
    /// The bytes from one row ([`MatrixLayout::RowMajor`]) or column
    /// ([`MatrixLayout::ColumnMajor`]) to the next, 0 for tightly packed; the optimal layouts
    /// ignore it.
    pub stride: u32,
}

impl MatrixFormat {
    /// Tightly packed in `layout`.
    pub fn new(component: ComponentType, layout: MatrixLayout) -> Self {
        Self {
            component,
            layout,
            stride: 0,
        }
    }
}

/// A [`Self::rows`] x [`Self::columns`] matrix converted from [`Self::src_format`] to
/// [`Self::dst_format`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MatrixConversion {
    /// Rows of the matrix.
    pub rows: u32,
    /// Columns of the matrix.
    pub columns: u32,
    /// The format it is read in.
    pub src_format: MatrixFormat,
    /// The format it is written in.
    pub dst_format: MatrixFormat,
}
