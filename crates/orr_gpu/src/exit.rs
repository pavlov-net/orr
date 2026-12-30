use std::io::Write;

/// Ends the process with `status` at once, without the exit handlers and static destructors of the
/// C and C++ libraries in it. Call it as the last step of a program whose loading threads may
/// still be making pipelines, which nothing can interrupt and can take minutes: a return from
/// `main` takes the driver and the Slang compiler apart under them, and the process crashes.
///
/// It writes out what is left of standard output. No destructor runs, so drop what must close its
/// files first. orr's pipeline and kernel stores need nothing: each entry is whole as it is
/// written.
pub fn exit(status: i32) -> ! {
    // A reader that closed the pipe has all it wanted.
    let _ = std::io::stdout().flush();
    #[cfg(unix)]
    // SAFETY: `_exit` takes any status and does not return.
    unsafe {
        libc::_exit(status)
    }
    // Windows ends the other threads before it unloads a library.
    #[cfg(not(unix))]
    std::process::exit(status)
}
