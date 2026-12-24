@rem Bazelisk runs this on Windows. The linker opens no path over 260 characters, which Bazel's
@rem default directory, in the user's folder, leads to.
@"%BAZEL_REAL%" --output_user_root=%SystemDrive%/bazel %*
