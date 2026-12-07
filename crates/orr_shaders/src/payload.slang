// The payload of `orr_shaders.pipeline`'s traces, invokes and calls, in both of its forms.
module payload;

// The most a ray's payload holds, bytes. A launch pays registers in every thread for its widest
// payload past this, so pipelines pass `Payload` and keep the rest in memory.
public static const uint PAYLOAD_BYTES = 16;

// What crosses a trace, invoke or call in registers.
public struct Payload
{
    public uint4 words;
}

// Fails the build where a trace or invoke passes a payload past PAYLOAD_BYTES. Slang checks a
// `static_assert` only in a function body it compiles, not beside a type.
[ForceInline]
public void payload_fits<P>()
{
    static_assert(sizeof(P) <= PAYLOAD_BYTES, "a ray's payload is past PAYLOAD_BYTES");
}
