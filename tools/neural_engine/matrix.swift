import Foundation
import Metal

/// The same convolution networks in our own kernels, on the matrix units in the GPU's cores (Metal 4's `matmul2d` and
/// `convolution2d`): the best the GPU is known to do, to compare the Neural Engine with.
///
/// A picture is rows of pixels, each a run of channels, with a border of one pixel of zeros.
let matrixSource = """
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct Layer { uint from, to, width, height, relu; };

using Whole = tensor<device half, dextents<int, 2>, tensor_inline>;
using Steps = array<int, 2>;

template <typename C>
void finish(thread C& c, constant Layer& l) {
    if (l.relu) for (ushort i = 0; i < c.get_capacity(); i++) c[i] = max(c[i], half(0));
}

// A SIMD-group computes 32 neighboring pixels at once: inputs (32 x K) times weights (K x N). A 3x3 kernel is 9 such
// products of one tap each, or 3 of a row of three taps, where the inputs of neighboring pixels overlap in memory.
template <int KERNEL, int TAPS, int STRIDE, int C, int N>
[[kernel]] void layer(device half* x [[buffer(0)]], device half* y [[buffer(1)]], device half* w [[buffer(2)]],
                      constant Layer& l [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
                      uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr int M = 32, K = TAPS * C;
    int row = group.y * 4 + simd, column = group.x * M;
    if (row >= int(l.height)) return;
    constexpr auto shape = matmul2d_descriptor(M, N, K, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    Whole any(x, dextents<int, 2>(K, M), Steps{1, STRIDE * C});
    Whole weights(w, dextents<int, 2>(N, K), Steps{1, N});
    using Left = decltype(any.template slice<K, M>(0, 0));
    using Right = decltype(weights.template slice<N, K>(0, 0));
    auto sum = op.template get_destination_cooperative_tensor<Left, Right, half>();
    device half* bias = w + KERNEL * KERNEL * C * N;
    for (ushort i = 0; i < sum.get_capacity(); i++)
        sum[i] = sum.is_valid_element(i) ? bias[sum.get_multidimensional_index(i)[0]] : half(0);
    constexpr int border = KERNEL == 1 ? 1 : 0;
    for (int ky = 0; ky < KERNEL; ky++) {
        for (int kx = 0; kx < KERNEL; kx += TAPS) {
            device half* from = x + ((row * STRIDE + ky + border) * int(l.from) + column * STRIDE + kx + border) * C;
            Whole a(from, dextents<int, 2>(K, M), Steps{1, STRIDE * C});
            Whole b(w + (ky * KERNEL + kx) * C * N, dextents<int, 2>(N, K), Steps{1, N});
            auto left = a.template slice<K, M>(0, 0);
            auto right = b.template slice<N, K>(0, 0);
            op.run(left, right, sum);
        }
    }
    finish(sum, l);
    device half* to = y + ((row + 1) * int(l.to) + column + 1) * N;
    if (column + M <= int(l.width)) {
        Whole all(to, dextents<int, 2>(N, M), Steps{1, N});
        auto out = all.template slice<N, M>(0, 0);
        sum.store(out);
    } else {
        for (ushort i = 0; i < sum.get_capacity(); i++) {
            if (!sum.is_valid_element(i)) continue;
            auto at = sum.get_multidimensional_index(i);
            if (column + int(at[1]) < int(l.width)) to[at[1] * N + at[0]] = sum[i];
        }
    }
}

#ifdef CONVOLUTION
// The same layer by `convolution2d`, for a threadgroup's tile of 32 x 8 pixels.
template <int KERNEL, int TAPS, int STRIDE, int C, int N>
[[kernel]] void convolve(device half* x [[buffer(0)]], device half* y [[buffer(1)]], device half* w [[buffer(2)]],
                         constant Layer& l [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]]) {
    constexpr int W = 32, H = 8, IW = (W - 1) * STRIDE + KERNEL, IH = (H - 1) * STRIDE + KERNEL;
    constexpr auto shape = convolution2d_descriptor(int4(N, W, H, 1), int4(C, IW, IH, 1), int2(KERNEL, KERNEL),
        convolution2d_activation_layout::nhwc, convolution2d_weights_layout::hwio, int2(STRIDE, STRIDE), int2(1, 1), 1, true,
        convolution2d_descriptor::mode::multiply_accumulate);
    convolution2d<shape, execution_simdgroups<4>> op;
    int row = group.y * H, column = group.x * W;
    device half* from = x + (row * STRIDE * int(l.from) + column * STRIDE) * C;
    using Four = tensor<device half, dextents<int, 4>, tensor_inline>;
    Four a(from, dextents<int, 4>(C, IW, IH, 1), array<int, 4>{1, C, C * int(l.from), C * int(l.from) * IH});
    Four b(w, dextents<int, 4>(N, C, KERNEL, KERNEL), array<int, 4>{1, N, N * C, N * C * KERNEL});
    auto left = a.template slice<C, IW, IH, 1>(0, 0, 0, 0);
    auto right = b.template slice<N, C, KERNEL, KERNEL>(0, 0, 0, 0);
    auto sum = op.template get_destination_cooperative_tensor<decltype(a.template slice<C, IW, IH, 1>(0, 0, 0, 0)),
        decltype(b.template slice<N, C, KERNEL, KERNEL>(0, 0, 0, 0)), half>();
    device half* bias = w + KERNEL * KERNEL * C * N;
    for (ushort i = 0; i < sum.get_capacity(); i++)
        sum[i] = sum.is_valid_element(i) ? bias[sum.get_multidimensional_index(i)[0]] : half(0);
    op.run(left, right, sum);
    finish(sum, l);
    device half* to = y + ((row + 1) * int(l.to) + column + 1) * N;
    for (ushort i = 0; i < sum.get_capacity(); i++) {
        if (!sum.is_valid_element(i)) continue;
        auto at = sum.get_multidimensional_index(i);
        if (column + int(at[1]) < int(l.width) && row + int(at[2]) < int(l.height))
            to[(at[2] * int(l.to) + at[1]) * N + at[0]] = sum[i];
    }
}
#endif

struct Join { uint low, skip, to, lowChannels, skipChannels; };

// Twice the size of `low`, with the channels of `skip` after its own.
[[kernel]] void join(device const half4* low [[buffer(0)]], device const half4* skip [[buffer(1)]], device half4* y [[buffer(2)]],
                     constant Join& j [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
    uint a = j.lowChannels / 4, b = j.skipChannels / 4;
    device half4* to = y + ((at.y + 1) * j.to + at.x + 1) * (a + b);
    device const half4* p = low + ((at.y / 2 + 1) * j.low + at.x / 2 + 1) * a;
    device const half4* q = skip + ((at.y + 1) * j.skip + at.x + 1) * b;
    for (uint i = 0; i < a; i++) to[i] = p[i];
    for (uint i = 0; i < b; i++) to[a + i] = q[i];
}

static uint scramble(uint x) { x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; return x ^ (x >> 16); }

struct Picture { uint channels, height, width, pitch, seed; };

// The numbers of the kernel `fill` in common.swift, in this file's order.
[[kernel]] void fill(device half* x [[buffer(0)]], constant Picture& s [[buffer(1)]], uint2 at [[thread_position_in_grid]]) {
    for (uint c = 0; c < s.channels; c++) {
        uint r = scramble(at.x + at.y * 8191 + c * 131071 + s.seed * 524287);
        x[((at.y + 1) * s.pitch + at.x + 1) * s.channels + c] = half(float(scramble(r + 0x9e3779b9) >> 8) * 0x1p-24);
    }
}

// The same places as the kernel `pick` in common.swift.
[[kernel]] void pick(device const half* y [[buffer(0)]], constant Picture& s [[buffer(1)]], device float* out [[buffer(2)]],
                     uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    ulong at = ulong(i) * ulong(s.channels * s.height * s.width) / n;
    uint plane = s.height * s.width, c = uint(at / plane), rest = uint(at % plane);
    out[i] = y[((rest / s.width + 1) * s.pitch + rest % s.width + 1) * s.channels + c];
}
"""

final class MatrixNet {
    /// How a 3x3 kernel is computed.
    enum Way: String, CaseIterable { case taps, rows, convolution }

    struct Picture {
        let buffer: MTLBuffer, channels: Int, height: Int, width: Int
        var pitch: Int { width + 2 }

        init(_ device: MTLDevice, _ channels: Int, _ height: Int, _ width: Int) {
            (self.channels, self.height, self.width) = (channels, height, width)
            // The last tile of a row reads past its end, by up to 65 pixels, and drops what comes of it.
            let bytes = ((height + 2) * (width + 2) + 128) * channels * 2
            buffer = device.makeBuffer(length: bytes, options: .storageModeShared)!
            memset(buffer.contents(), 0, bytes)
        }
    }

    private enum Pass {
        case layer(MTLComputePipelineState, from: Picture, to: Picture, weights: Int, relu: Bool, rows: Int)
        case join(low: Picture, skip: Picture, to: Picture)
    }

    let way: Way, input: Picture, output: Picture
    private let weights: MTLBuffer
    private var passes: [Pass] = []
    private let joinState, fillState, pickState: MTLComputePipelineState

    init(_ device: MTLDevice, _ net: Net, _ folder: URL, _ way: Way) throws {
        self.way = way
        let text = try String(contentsOf: folder.appendingPathComponent(net.name + ".layers"), encoding: .utf8)
        let lines = text.split(separator: "\n").map { $0.split(separator: " ").map(String.init) }
        let data = try Data(contentsOf: folder.appendingPathComponent(net.name + ".weights"))
        weights = data.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }

        struct Kind: Hashable { let kernel: Int, stride: Int, from: Int, to: Int }
        func function(_ k: Kind) -> String { k.kernel == 3 && way == .convolution ? "convolve" : "layer" }
        func name(_ k: Kind) -> String { "\(function(k))_\(k.kernel)_\(k.stride)_\(k.from)_\(k.to)" }
        var kinds: Set<Kind> = [], channels = net.channels, saved: [String: Int] = [:]
        for l in lines {
            switch l[0] {
            case "c":
                let to = Int(l[1])!
                kinds.insert(Kind(kernel: Int(l[2])!, stride: Int(l[3])!, from: channels, to: to))
                channels = to
            case "save": saved[l[1]] = channels
            case "cat": channels += saved[l[1]]!
            default: break
            }
        }
        var source = way == .convolution ? "#define CONVOLUTION\n" + matrixSource : matrixSource
        for k in kinds {
            let taps = k.kernel == 3 && way == .rows ? 3 : 1
            let f = "\(function(k))<\(k.kernel), \(taps), \(k.stride), \(k.from), \(k.to)>"
            source += "\ntemplate [[host_name(\"\(name(k))\")]] [[kernel]] decltype(\(f)) \(f);"
        }
        let options = MTLCompileOptions()
        options.languageVersion = .version4_0
        let library = try device.makeLibrary(source: source, options: options)
        func state(_ name: String) throws -> MTLComputePipelineState {
            guard let f = library.makeFunction(name: name) else { fatalError("no kernel \(name)") }
            return try device.makeComputePipelineState(function: f)
        }
        (joinState, fillState, pickState) = (try state("join"), try state("fill"), try state("pick"))
        var states: [Kind: MTLComputePipelineState] = [:]
        for k in kinds {
            let s = try state(name(k))
            precondition(s.threadExecutionWidth == 32 && s.maxTotalThreadsPerThreadgroup >= 128, "\(name(k)) can't run in groups of 4 x 32")
            states[k] = s
        }

        input = Picture(device, net.channels, net.height, net.width)
        var now = input, low: Picture?, kept: [String: Picture] = [:], at = 0
        for l in lines {
            switch l[0] {
            case "c":
                let k = Kind(kernel: Int(l[2])!, stride: Int(l[3])!, from: now.channels, to: Int(l[1])!)
                let to = Picture(device, k.to, (now.height + k.stride - 1) / k.stride, (now.width + k.stride - 1) / k.stride)
                passes.append(.layer(states[k]!, from: now, to: to, weights: at, relu: l[4] == "1", rows: function(k) == "layer" ? 4 : 8))
                at += (k.kernel * k.kernel * k.from * k.to + k.to) * 2
                now = to
            case "save": kept[l[1]] = now
            case "up": low = now
            case "cat":
                let skip = kept[l[1]]!
                let to = Picture(device, low!.channels + skip.channels, skip.height, skip.width)
                passes.append(.join(low: low!, skip: skip, to: to))
                now = to
            default: fatalError("layer \(l)")
            }
        }
        precondition(at == data.count, "the weights don't fit the layers")
        output = now
    }

    func encode(_ commands: MTLCommandBuffer) {
        let encoder = commands.makeComputeCommandEncoder()!
        for pass in passes {
            switch pass {
            case let .layer(state, from, to, offset, relu, rows):
                encoder.setComputePipelineState(state)
                encoder.setBuffer(from.buffer, offset: 0, index: 0)
                encoder.setBuffer(to.buffer, offset: 0, index: 1)
                encoder.setBuffer(weights, offset: offset, index: 2)
                var l = [from.pitch, to.pitch, to.width, to.height, relu ? 1 : 0].map { UInt32($0) }
                encoder.setBytes(&l, length: l.count * 4, index: 3)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (to.width + 31) / 32, height: (to.height + rows - 1) / rows, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            case let .join(low, skip, to):
                encoder.setComputePipelineState(joinState)
                encoder.setBuffer(low.buffer, offset: 0, index: 0)
                encoder.setBuffer(skip.buffer, offset: 0, index: 1)
                encoder.setBuffer(to.buffer, offset: 0, index: 2)
                var j = [low.pitch, skip.pitch, to.pitch, low.channels, skip.channels].map { UInt32($0) }
                encoder.setBytes(&j, length: j.count * 4, index: 3)
                encoder.dispatchThreads(
                    MTLSize(width: to.width, height: to.height, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 8, depth: 1))
            }
        }
        encoder.endEncoding()
    }

    private func small(_ commands: MTLCommandBuffer, _ state: MTLComputePipelineState, _ p: Picture, _ seed: UInt32, _ out: MTLBuffer?, _ grid: MTLSize) {
        let encoder = commands.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(state)
        encoder.setBuffer(p.buffer, offset: 0, index: 0)
        var s = [p.channels, p.height, p.width, p.pitch].map { UInt32($0) } + [seed]
        encoder.setBytes(&s, length: s.count * 4, index: 1)
        if let out { encoder.setBuffer(out, offset: 0, index: 2) }
        encoder.dispatchThreads(grid, threadsPerThreadgroup: MTLSize(width: 32, height: grid.height > 1 ? 8 : 1, depth: 1))
        encoder.endEncoding()
    }

    func fill(_ commands: MTLCommandBuffer, seed: UInt32) {
        small(commands, fillState, input, seed, nil, MTLSize(width: input.width, height: input.height, depth: 1))
    }

    func pick(_ commands: MTLCommandBuffer, into out: MTLBuffer) {
        small(commands, pickState, output, 0, out, MTLSize(width: Gpu.picks, height: 1, depth: 1))
    }

    /// Every way that builds and answers rightly, timed alone on the GPU, and the fastest of them. `expected` is the
    /// CPU's answer to seed 0.
    static func best(_ gpu: Gpu, _ net: Net, _ folder: URL, _ expected: [Float], runs: Int = 100) -> MatrixNet? {
        var found: (net: MatrixNet, ms: Double)?
        let picks = gpu.device.makeBuffer(length: Gpu.picks * 4, options: .storageModeShared)!
        for way in Way.allCases {
            let made: MatrixNet
            do { made = try MatrixNet(gpu.device, net, folder, way) } catch {
                print("  \(way.rawValue): didn't build: \(error)")
                continue
            }
            func run(_ encode: (MTLCommandBuffer) -> Void) -> Double {
                let commands = gpu.queue.makeCommandBuffer()!
                encode(commands)
                commands.commit()
                commands.waitUntilCompleted()
                gpu.check(commands)
                return (commands.gpuEndTime - commands.gpuStartTime) * 1000
            }
            _ = run { made.fill($0, seed: 0) }
            for _ in 0..<10 { _ = run(made.encode) }
            _ = run { made.pick($0, into: picks) }
            let error = worst(Array(UnsafeBufferPointer(start: picks.contents().assumingMemoryBound(to: Float.self), count: Gpu.picks)), expected)
            let times = (0..<runs).map { _ in run(made.encode) }
            print("  \(pad(way.rawValue, 11)) alone \(spread(times)), error \(error)")
            if error < 0.1, median(times) < found?.ms ?? .infinity { found = (made, median(times)) }
        }
        return found?.net
    }
}
