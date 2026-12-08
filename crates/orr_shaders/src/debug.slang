// Build-time debug switches. `orr_assert` is a macro in `orr_debug.h`.
module debug;

/// True in the kernel variant with asserts (`Variant::asserts`), which links a module exporting
/// it. Checks guarded by it compile out otherwise.
public extern static const bool ASSERTS = false;
