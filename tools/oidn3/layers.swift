import Foundation
import Metal

// How long the convolutions of OIDN 3's temporal filter take on the matrix units of an M5's GPU (Metal 4's `matmul2d`),
// with random weights. Everything between them (input, embedding, pooling, sums of skips, the filters that make the
// picture) is left out, so the sum is a lower bound for the whole filter.
//
//   xcrun swiftc -O -swift-version 5 layers.swift -o layers && ./layers [runs]
//
// Three ways: "fused" keeps a block's 1x1 layers in registers, "apart" stores every layer (half floats both), and
// "bytes" stores every layer as 8-bit integers with 8-bit weights, which is what OIDN's own kernels multiply.
// Before timing, the half float ways are checked against the CPU. "bytes" isn't.

let shader = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Size { uint from, to, width, height; };
using Steps = array<int, 2>;
template <typename T> using Whole = tensor<device T, dextents<int, 2>, tensor_inline>;

constexpr constant int M = 32;

// Adds the 3x3 (or 1x1) convolution of 32 neighboring pixels to `sum`, one tap at a time. Pictures are rows of pixels, each a
// run of channels, with a border of one pixel.
template <int KERNEL, int C, int N, typename T, typename Op, typename Sum>
void taps(thread Op& op, thread Sum& sum, device T* x, device T* w, constant Size& s, int row, int column) {
    constexpr int border = KERNEL == 1 ? 1 : 0;
    for (int ky = 0; ky < KERNEL; ky++)
        for (int kx = 0; kx < KERNEL; kx++) {
            Whole<T> a(x + ((row + ky + border) * int(s.from) + column + kx + border) * C, dextents<int, 2>(C, M), Steps{1, C});
            Whole<T> b(w + (ky * KERNEL + kx) * C * N, dextents<int, 2>(N, C), Steps{1, N});
            auto left = a.template slice<C, M>(0, 0);
            auto right = b.template slice<N, C>(0, 0);
            op.run(left, right, sum);
        }
}

template <int N, typename T, typename Sum>
void save(thread Sum& sum, device T* y, constant Size& s, int row, int column) {
    device T* to = y + ((row + 1) * int(s.to) + column + 1) * N;
    for (ushort i = 0; i < sum.get_capacity(); i++) {
        if (!sum.is_valid_element(i)) continue;
        auto at = sum.get_multidimensional_index(i);
        if (column + int(at[1]) < int(s.width)) to[at[1] * N + at[0]] = T(sum[i]);
    }
}

template <typename Sum>
void relu(thread Sum& sum, device half* bias) {
    for (ushort i = 0; i < sum.get_capacity(); i++)
        if (sum.is_valid_element(i)) sum[i] = max(half(sum[i] + bias[sum.get_multidimensional_index(i)[0]]), half(0));
}

template <typename Sum>
void zero(thread Sum& sum) { for (ushort i = 0; i < sum.get_capacity(); i++) sum[i] = 0; }

// Weights of a layer: taps x inputs x outputs, then the biases (or scales).
template <int KERNEL, int C, int N>
[[kernel]] void apart(device half* x [[buffer(0)]], device half* y [[buffer(1)]], device half* w [[buffer(2)]], constant Size& s [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]]) {
    int row = group.y * 4 + simd, column = group.x * M;
    if (row >= int(s.height)) return;
    constexpr auto shape = matmul2d_descriptor(M, N, C, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    using Left = decltype(Whole<half>(x, dextents<int, 2>(C, M), Steps{1, C}).template slice<C, M>(0, 0));
    using Right = decltype(Whole<half>(w, dextents<int, 2>(N, C), Steps{1, N}).template slice<N, C>(0, 0));
    auto sum = op.template get_destination_cooperative_tensor<Left, Right, half>();
    zero(sum);
    taps<KERNEL, C, N, half>(op, sum, x, w, s, row, column);
    relu(sum, w + KERNEL * KERNEL * C * N);
    save<N, half>(sum, y, s, row, column);
}

template <int KERNEL, int C, int N>
[[kernel]] void bytes(device int8_t* x [[buffer(0)]], device int8_t* y [[buffer(1)]], device int8_t* w [[buffer(2)]], constant Size& s [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]]) {
    int row = group.y * 4 + simd, column = group.x * M;
    if (row >= int(s.height)) return;
    constexpr auto shape = matmul2d_descriptor(M, N, C, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    using Left = decltype(Whole<int8_t>(x, dextents<int, 2>(C, M), Steps{1, C}).template slice<C, M>(0, 0));
    using Right = decltype(Whole<int8_t>(w, dextents<int, 2>(N, C), Steps{1, N}).template slice<N, C>(0, 0));
    auto sum = op.template get_destination_cooperative_tensor<Left, Right, int>();
    zero(sum);
    taps<KERNEL, C, N, int8_t>(op, sum, x, w, s, row, column);
    // A scale and a rounding, as between the filter's real layers.
    device float* scale = (device float*)(w + KERNEL * KERNEL * C * N);
    for (ushort i = 0; i < sum.get_capacity(); i++)
        if (sum.is_valid_element(i)) sum[i] = int(clamp(rint(float(sum[i]) * scale[sum.get_multidimensional_index(i)[0]]), 0.0f, 127.0f));
    save<N, int8_t>(sum, y, s, row, column);
}

// A 3x3 layer from C to N channels, then 1x1 layers to E and to P, all kept in registers.
template <int C, int N, int E, int P>
[[kernel]] void fused(device half* x [[buffer(0)]], device half* y [[buffer(1)]], device half* w [[buffer(2)]], constant Size& s [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]]) {
    int row = group.y * 4 + simd, column = group.x * M;
    if (row >= int(s.height)) return;
    constexpr auto shape = matmul2d_descriptor(M, N, C, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    using Left = decltype(Whole<half>(x, dextents<int, 2>(C, M), Steps{1, C}).template slice<C, M>(0, 0));
    using Right = decltype(Whole<half>(w, dextents<int, 2>(N, C), Steps{1, N}).template slice<N, C>(0, 0));
    auto sum = op.template get_destination_cooperative_tensor<Left, Right, half>();
    zero(sum);
    taps<3, C, N, half>(op, sum, x, w, s, row, column);
    relu(sum, w + 9 * C * N);
    device half* we = w + 9 * C * N + N;
    constexpr auto wide = matmul2d_descriptor(M, E, N);
    matmul2d<wide, execution_simdgroup> expand;
    auto left = expand.template get_left_input_cooperative_tensor<half, half, half>(sum);
    tensor<device half, extents<int, E, N>, tensor_inline> be(we, extents<int, E, N>());
    auto middle = expand.template get_destination_cooperative_tensor<decltype(left), decltype(be), half>();
    expand.run(left, be, middle);
    relu(middle, we + N * E);
    device half* wp = we + N * E + E;
    constexpr auto narrow = matmul2d_descriptor(M, P, E);
    matmul2d<narrow, execution_simdgroup> project;
    auto next = project.template get_left_input_cooperative_tensor<half, half, half>(middle);
    tensor<device half, extents<int, P, E>, tensor_inline> bp(wp, extents<int, P, E>());
    auto last = project.template get_destination_cooperative_tensor<decltype(next), decltype(bp), half>();
    project.run(next, bp, last);
    relu(last, wp + E * P);
    save<P, half>(last, y, s, row, column);
}
"""

/// A block of the filter: a 3x3 layer from `c` to `n` channels, then 1x1 layers to `e` and `p` unless they are 0. `level` halves the
/// output's size that often. Channels are rounded up to 16 (the last layer of dec0 makes 120). The small heads of the
/// coarser levels, half a percent of the work, are left out.
struct Block { let name: String, level: Int, c: Int, n: Int, e: Int, p: Int }
let blocks = [
    Block(name: "enc0", level: 1, c: 128, n: 96, e: 192, p: 96), Block(name: "enc1", level: 2, c: 96, n: 96, e: 192, p: 96),
    Block(name: "enc2", level: 3, c: 96, n: 128, e: 256, p: 128), Block(name: "enc3", level: 4, c: 128, n: 128, e: 256, p: 128),
    Block(name: "enc4a", level: 5, c: 128, n: 192, e: 0, p: 0), Block(name: "enc4b", level: 5, c: 192, n: 128, e: 0, p: 0),
    Block(name: "dec3", level: 4, c: 128, n: 96, e: 192, p: 96), Block(name: "dec2", level: 3, c: 96, n: 96, e: 192, p: 96),
    Block(name: "dec1", level: 2, c: 96, n: 128, e: 256, p: 128), Block(name: "dec0", level: 1, c: 128, n: 128, e: 256, p: 128),
]
struct Layer { let kernel: Int, c: Int, n: Int }

let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let runs = CommandLine.arguments.count > 1 ? Int(CommandLine.arguments[1])! : 40
var random = SystemRandomNumberGenerator()

func buffer(_ bytes: Int) -> MTLBuffer { device.makeBuffer(length: bytes, options: .storageModeShared)! }
func layers(_ b: Block) -> [Layer] {
    [Layer(kernel: 3, c: b.c, n: b.n)] + (b.e > 0 ? [Layer(kernel: 1, c: b.n, n: b.e), Layer(kernel: 1, c: b.e, n: b.p)] : [])
}
func halves(_ list: [Layer]) -> MTLBuffer {
    let count = list.map { $0.kernel * $0.kernel * $0.c * $0.n + $0.n }.reduce(0, +), b = buffer(count * 2)
    let p = b.contents().assumingMemoryBound(to: Float16.self)
    var at = 0
    for l in list {
        let spread = 1.7 / Float(l.kernel * l.kernel * l.c).squareRoot()
        for i in 0..<(l.kernel * l.kernel * l.c * l.n + l.n) { p[at + i] = Float16(Float.random(in: -spread...spread, using: &random)) }
        at += l.kernel * l.kernel * l.c * l.n + l.n
    }
    return b
}
func eighths(_ l: Layer) -> MTLBuffer {
    let count = l.kernel * l.kernel * l.c * l.n, b = buffer(count + l.n * 4)
    let p = b.contents().assumingMemoryBound(to: Int8.self), f = (b.contents() + count).assumingMemoryBound(to: Float.self)
    for i in 0..<count { p[i] = Int8.random(in: -127...127, using: &random) }
    for i in 0..<l.n { f[i] = 1.7 / 127 / Float(l.kernel * l.kernel * l.c).squareRoot() }
    return b
}

/// Buffers that every block shares, by number and bytes per value: made anew when one has to grow. Number 0 holds random inputs.
var pooled: [Int: MTLBuffer] = [:]
func pool(_ which: Int, _ count: Int, _ bytes: Int) -> MTLBuffer {
    let key = which * 2 + bytes - 1
    if let b = pooled[key], b.length >= count * bytes { return b }
    let made = buffer(count * bytes)
    pooled[key] = made
    if which > 0 { return made }
    if bytes == 1 {
        let p = made.contents().assumingMemoryBound(to: UInt8.self)
        for i in 0..<count { p[i] = UInt8(truncatingIfNeeded: (i &* 2654435761) >> 13) & 127 }
    } else {
        let p = made.contents().assumingMemoryBound(to: Float16.self)
        for i in 0..<count { p[i] = Float16((i &* 2654435761) >> 13 & 1023) / 1024 }
    }
    return made
}

struct Pass { let state: MTLComputePipelineState, x: MTLBuffer, y: MTLBuffer, w: MTLBuffer, width: Int, height: Int }

func compile(_ way: String) throws -> [String: MTLComputePipelineState] {
    var names = Set<String>()
    for b in blocks {
        if way == "fused" && b.e > 0 { names.insert("fused<\(b.c), \(b.n), \(b.e), \(b.p)>") } else {
            for l in layers(b) { names.insert("\(way == "bytes" ? "bytes" : "apart")<\(l.kernel), \(l.c), \(l.n)>") }
        }
    }
    let list = names.sorted()
    var text = shader
    for (i, f) in list.enumerated() { text += "\ntemplate [[host_name(\"k\(i)\")]] [[kernel]] decltype(\(f)) \(f);" }
    let options = MTLCompileOptions()
    options.languageVersion = .version4_0
    let library = try device.makeLibrary(source: text, options: options)
    var states: [String: MTLComputePipelineState] = [:]
    for (i, f) in list.enumerated() {
        let state = try device.makeComputePipelineState(function: library.makeFunction(name: "k\(i)")!)
        guard state.threadExecutionWidth == 32, state.maxTotalThreadsPerThreadgroup >= 128 else { fatalError("\(f) can't run in groups of 4 x 32") }
        states[f] = state
    }
    return states
}

func passes(_ way: String, _ states: [String: MTLComputePipelineState], _ b: Block, _ width: Int, _ height: Int) -> [Pass] {
    let w = (width + 31) / 32 * 32 >> b.level, h = (height + 31) / 32 * 32 >> b.level, bytes = way == "bytes" ? 1 : 2
    // The input stays as it is; the layers' outputs take turns in two more buffers.
    func picture(_ which: Int, _ channels: Int) -> MTLBuffer { pool(which, ((h + 2) * (w + 2) + 128) * channels, bytes) }
    if way == "fused" && b.e > 0 {
        return [Pass(state: states["fused<\(b.c), \(b.n), \(b.e), \(b.p)>"]!, x: picture(0, b.c), y: picture(1, b.p), w: halves(layers(b)), width: w, height: h)]
    }
    var x = picture(0, b.c), made: [Pass] = []
    for (i, l) in layers(b).enumerated() {
        let y = picture(1 + i % 2, l.n), name = "\(way == "bytes" ? "bytes" : "apart")<\(l.kernel), \(l.c), \(l.n)>"
        made.append(Pass(state: states[name]!, x: x, y: y, w: way == "bytes" ? eighths(l) : halves([l]), width: w, height: h))
        x = y
    }
    return made
}

func time(_ passes: [Pass]) -> Double {
    let commands = queue.makeCommandBuffer()!, encoder = commands.makeComputeCommandEncoder()!
    for p in passes {
        encoder.setComputePipelineState(p.state)
        encoder.setBuffer(p.x, offset: 0, index: 0); encoder.setBuffer(p.y, offset: 0, index: 1); encoder.setBuffer(p.w, offset: 0, index: 2)
        var s = [p.width + 2, p.width + 2, p.width, p.height].map { UInt32($0) }
        encoder.setBytes(&s, length: 16, index: 3)
        encoder.dispatchThreadgroups(MTLSize(width: (p.width + 31) / 32, height: (p.height + 3) / 4, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
    encoder.endEncoding()
    commands.commit()
    commands.waitUntilCompleted()
    if let e = commands.error { print("GPU error: \(e)"); exit(1) }
    return (commands.gpuEndTime - commands.gpuStartTime) * 1000
}
func median(_ v: [Double]) -> Double { v.sorted()[v.count / 2] }

/// The worst error of a half float block at some pixels, over the answers' own size, against the CPU.
func check(_ made: [Pass], _ b: Block) -> Float {
    _ = time(made)
    let x = made[0].x.contents().assumingMemoryBound(to: Float16.self), y = made.last!.y.contents().assumingMemoryBound(to: Float16.self)
    let list = layers(b), pitch = made[0].width + 2, out = list.last!.n
    var worst: Float = 0, size: Float = 1e-6
    for (ax, ay) in [(0, 0), (31, 3), (32, 4), (made[0].width - 1, made[0].height - 1), (17, 9)] {
        let px = ax % made[0].width, py = ay % made[0].height
        var v: [Float] = [], w = made[0].w.contents().assumingMemoryBound(to: Float16.self)
        for (i, l) in list.enumerated() {
            if made.count > 1 { w = made[i].w.contents().assumingMemoryBound(to: Float16.self) }
            var r = [Float](repeating: 0, count: l.n)
            for t in 0..<(l.kernel * l.kernel) {
                for c in 0..<l.c {
                    let from = i == 0 ? Float(x[((py + t / 3) * pitch + px + t % 3) * l.c + c]) : v[c]
                    for n in 0..<l.n { r[n] += from * Float(w[(t * l.c + c) * l.n + n]) }
                }
            }
            let bias = l.kernel * l.kernel * l.c * l.n
            for n in 0..<l.n { r[n] = max(r[n] + Float(w[bias + n]), 0) }
            w += bias + l.n
            v = r
        }
        for n in 0..<out {
            worst = max(worst, abs(Float(y[((py + 1) * pitch + px + 1) * out + n]) - v[n]))
            size = max(size, v[n])
        }
    }
    return worst / size
}

print("\(device.name), \(ProcessInfo.processInfo.operatingSystemVersionString), median and least of \(runs) runs, ms on the GPU, convolutions only")
for way in ["fused", "apart", "bytes"] {
    let states: [String: MTLComputePipelineState]
    do { states = try compile(way) } catch { print("\(way): didn't build: \(error)"); continue }
    if way != "bytes" {
        let errors = blocks.map { "\($0.name) \(check(passes(way, states, $0, 320, 192), $0))" }
        print("\(way), worst error against the CPU: \(errors.joined(separator: ", "))")
    }
    for (width, height) in [(640, 360), (960, 540), (1280, 720), (1920, 1080), (3840, 2160)] {
        let made = blocks.map { passes(way, states, $0, width, height) }
        for _ in 0..<5 { _ = time(made.flatMap { $0 }) }
        let all = (0..<runs).map { _ in time(made.flatMap { $0 }) }
        var line = "\(way) \(width)x\(height): \(String(format: "%.2f", median(all))) (least \(String(format: "%.2f", all.min()!)))"
        if width == 1920 {
            for (b, p) in zip(blocks, made) { line += ", \(b.name) \(String(format: "%.2f", median((0..<runs).map { _ in time(p) })))" }
        }
        print(line)
        fflush(stdout)
    }
}
