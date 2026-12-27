import CoreVideo
import Foundation
import IOSurface
import Metal

/// Numbers of a picture, channel by channel, in memory that the CPU, the GPU and the Neural Engine all read in place.
final class Planes {
    let channels: Int, height: Int, width: Int
    let pixels: CVPixelBuffer
    let buffer: MTLBuffer
    /// Half floats from one row to the next.
    let stride: Int

    init(_ device: MTLDevice, channels: Int, height: Int, width: Int) {
        (self.channels, self.height, self.width) = (channels, height, width)
        var made: CVPixelBuffer?
        let attributes: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [String: Any](),
            kCVPixelBufferMetalCompatibilityKey: true,
        ]
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault, width, height * channels, kCVPixelFormatType_OneComponent16Half,
            attributes as CFDictionary, &made)
        guard status == kCVReturnSuccess, let made else { fatalError("CVPixelBufferCreate: \(status)") }
        pixels = made
        guard let surface = CVPixelBufferGetIOSurface(made)?.takeUnretainedValue() else { fatalError("no IOSurface") }
        stride = IOSurfaceGetBytesPerRow(surface) / 2
        let page = Int(getpagesize())
        let base = IOSurfaceGetBaseAddress(surface)
        let bytes = (IOSurfaceGetAllocSize(surface) + page - 1) / page * page
        precondition(Int(bitPattern: base) % page == 0, "the surface doesn't start at a page")
        guard let buffer = device.makeBuffer(bytesNoCopy: base, length: bytes, options: .storageModeShared, deallocator: nil)
        else { fatalError("Metal refused the surface's memory") }
        self.buffer = buffer
    }

    var halves: UnsafeMutablePointer<Float16> { buffer.contents().assumingMemoryBound(to: Float16.self) }
    var count: Int { channels * height * width }

    /// The numbers of a sample of places, the same places as the kernel `pick`.
    func picked() -> [Float] {
        (0..<Gpu.picks).map { i in
            let at = Int(UInt64(i) * UInt64(count) / UInt64(Gpu.picks))
            let (c, rest) = at.quotientAndRemainder(dividingBy: height * width)
            let (y, x) = rest.quotientAndRemainder(dividingBy: width)
            return Float(halves[(c * height + y) * stride + x])
        }
    }
}

struct Shape { var channels: UInt32, height: UInt32, width: UInt32, stride: UInt32, seed: UInt32 }

let source = """
#include <metal_stdlib>
#include <metal_raytracing>
using namespace metal;
using namespace raytracing;

struct Shape { uint channels, height, width, stride, seed; };

static uint scramble(uint x) { x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; return x ^ (x >> 16); }
static float unit(thread uint& s) { s = scramble(s + 0x9e3779b9); return float(s >> 8) * 0x1p-24; }

// A new picture for each seed, so an answer left from the frame before is noticed.
kernel void fill(device half* x [[buffer(0)]], constant Shape& s [[buffer(1)]], uint3 at [[thread_position_in_grid]]) {
    uint r = scramble(at.x + at.y * 8191 + at.z * 131071 + s.seed * 524287);
    x[(at.z * s.height + at.y) * s.stride + at.x] = half(unit(r));
}

kernel void pick(device const half* y [[buffer(0)]], constant Shape& s [[buffer(1)]], device float* out [[buffer(2)]],
                 uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    ulong at = ulong(i) * ulong(s.channels * s.height * s.width) / n;
    uint plane = s.height * s.width, c = uint(at / plane), rest = uint(at % plane);
    out[i] = y[(c * s.height + rest / s.width) * s.stride + rest % s.width];
}

// Paths that bounce between triangles in random directions, the way a path tracer's bounces go.
kernel void rays(primitive_acceleration_structure scene [[buffer(0)]], device const half* x [[buffer(1)]],
                 device float* out [[buffer(2)]], constant uint& bounces [[buffer(3)]],
                 uint2 at [[thread_position_in_grid]], uint2 size [[threads_per_grid]]) {
    uint r = scramble(at.x + at.y * size.x) + uint(x[0]);
    float3 from = float3(unit(r), unit(r), unit(r)), sum = 0;
    for (uint b = 0; b < bounces; b++) {
        float z = 2 * unit(r) - 1, a = 6.2831853 * unit(r), l = sqrt(max(0.0f, 1 - z * z));
        ray q(from, float3(l * cos(a), l * sin(a), z), 1e-4, 4);
        intersector<triangle_data> i;
        auto hit = i.intersect(q, scene);
        if (hit.type == intersection_type::none) from = float3(unit(r), unit(r), unit(r));
        else { from = q.origin + q.direction * hit.distance; sum += float3(hit.triangle_barycentric_coord, hit.distance); }
    }
    out[at.x + at.y * size.x] = dot(sum, 1);
}

// Reads a large buffer from end to end, to take as much of the memory's speed as the GPU can.
kernel void stream(device const uint4* data [[buffer(0)]], device const half* x [[buffer(1)]], device float* out [[buffer(2)]],
                   constant uint& passes [[buffer(3)]], constant uint& words [[buffer(4)]],
                   uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    uint4 sum = uint(x[0]);
    uint each = words / n;
    for (uint p = 0; p < passes; p++) for (uint k = 0; k < each; k++) sum ^= data[((i + p * 977) % n) * each + k] + p;
    out[i] = float(sum.x ^ sum.y ^ sum.z ^ sum.w);
}
"""

/// Work that keeps the GPU busy, of a length that can be set.
enum Load: String, CaseIterable { case rays, stream }

final class Gpu {
    static let picks = 4096
    let device: MTLDevice, queue: MTLCommandQueue
    let fillState, pickState, raysState, streamState: MTLComputePipelineState
    let scene: MTLAccelerationStructure, big: MTLBuffer, scratch: MTLBuffer
    var amount: [Load: UInt32] = [.rays: 1, .stream: 1]
    let rayGrid = MTLSize(width: 1280, height: 720, depth: 1)

    init() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { fatalError("no Metal device") }
        (self.device, self.queue) = (device, queue)
        let library = try device.makeLibrary(source: source, options: nil)
        func state(_ name: String) throws -> MTLComputePipelineState {
            try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
        }
        (fillState, pickState) = (try state("fill"), try state("pick"))
        (raysState, streamState) = (try state("rays"), try state("stream"))
        scratch = device.makeBuffer(length: rayGrid.width * rayGrid.height * 4, options: .storageModePrivate)!
        big = device.makeBuffer(length: 256 << 20, options: .storageModeShared)!
        memset(big.contents(), 0x5a, big.length)

        // 100,000 small triangles in a box.
        let triangles = 100_000
        let vertices = device.makeBuffer(length: triangles * 36, options: .storageModeShared)!
        let v = vertices.contents().assumingMemoryBound(to: Float.self)
        for t in 0..<triangles {
            let center = (0..<3).map { _ in Float.random(in: 0...1) }
            for i in 0..<9 { v[t * 9 + i] = center[i % 3] + Float.random(in: -0.02...0.02) }
        }
        let geometry = MTLAccelerationStructureTriangleGeometryDescriptor()
        geometry.vertexBuffer = vertices
        geometry.vertexStride = 12
        geometry.triangleCount = triangles
        let descriptor = MTLPrimitiveAccelerationStructureDescriptor()
        descriptor.geometryDescriptors = [geometry]
        let sizes = device.accelerationStructureSizes(descriptor: descriptor)
        scene = device.makeAccelerationStructure(size: sizes.accelerationStructureSize)!
        let work = device.makeBuffer(length: sizes.buildScratchBufferSize, options: .storageModePrivate)!
        let commands = queue.makeCommandBuffer()!
        let encoder = commands.makeAccelerationStructureCommandEncoder()!
        encoder.build(accelerationStructure: scene, descriptor: descriptor, scratchBuffer: work, scratchBufferOffset: 0)
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        check(commands)
    }

    func check(_ commands: MTLCommandBuffer) {
        if let error = commands.error { fatalError("GPU error, stop here and send this line: \(error)") }
    }

    func fill(_ commands: MTLCommandBuffer, _ x: Planes, seed: UInt32) {
        let encoder = commands.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(fillState)
        encoder.setBuffer(x.buffer, offset: 0, index: 0)
        setShape(encoder, x, seed)
        encoder.dispatchThreads(
            MTLSize(width: x.width, height: x.height, depth: x.channels), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
        encoder.endEncoding()
    }

    func pick(_ commands: MTLCommandBuffer, _ y: Planes, into out: MTLBuffer) {
        let encoder = commands.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(pickState)
        encoder.setBuffer(y.buffer, offset: 0, index: 0)
        setShape(encoder, y, 0)
        encoder.setBuffer(out, offset: 0, index: 2)
        encoder.dispatchThreads(MTLSize(width: Gpu.picks, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
    }

    private func setShape(_ encoder: MTLComputeCommandEncoder, _ p: Planes, _ seed: UInt32) {
        var shape = Shape(
            channels: UInt32(p.channels), height: UInt32(p.height), width: UInt32(p.width), stride: UInt32(p.stride), seed: seed)
        encoder.setBytes(&shape, length: MemoryLayout<Shape>.stride, index: 1)
    }

    /// The load reads `x`, so it starts after whatever writes `x` in the same queue.
    func load(_ commands: MTLCommandBuffer, _ load: Load, after x: MTLBuffer) {
        let encoder = commands.makeComputeCommandEncoder()!
        encoder.setBuffer(x, offset: 0, index: 1)
        encoder.setBuffer(scratch, offset: 0, index: 2)
        var times = amount[load]!
        encoder.setBytes(&times, length: 4, index: 3)
        switch load {
        case .rays:
            encoder.setComputePipelineState(raysState)
            encoder.setAccelerationStructure(scene, bufferIndex: 0)
            encoder.dispatchThreads(rayGrid, threadsPerThreadgroup: MTLSize(width: 8, height: 8, depth: 1))
        case .stream:
            encoder.setComputePipelineState(streamState)
            encoder.setBuffer(big, offset: 0, index: 0)
            var words = UInt32(big.length / 16)
            encoder.setBytes(&words, length: 4, index: 4)
            encoder.dispatchThreads(MTLSize(width: 65536, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }
        encoder.endEncoding()
    }

    func timeLoad(_ load: Load, _ x: MTLBuffer, runs: Int = 12) -> Double {
        median((0..<runs).map { _ in
            let commands = queue.makeCommandBuffer()!
            self.load(commands, load, after: x)
            commands.commit()
            commands.waitUntilCompleted()
            check(commands)
            return (commands.gpuEndTime - commands.gpuStartTime) * 1000
        })
    }

    /// Sets each load's amount so that it takes about `target` ms by itself.
    func calibrate(target: Double, _ x: MTLBuffer) {
        for load in Load.allCases {
            amount[load] = 2
            for _ in 0..<3 {
                let ms = timeLoad(load, x)
                amount[load] = UInt32(max(1, (Double(amount[load]!) * target / ms).rounded()))
            }
            print("load \(load.rawValue): amount \(amount[load]!), \(f(timeLoad(load, x))) ms by itself")
        }
    }
}

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) * 1e-9 }
func f(_ x: Double) -> String { String(format: "%.3f", x) }
func sorted(_ v: [Double], _ q: Double) -> Double { v.isEmpty ? .nan : v.sorted()[min(v.count - 1, Int(Double(v.count) * q))] }
func median(_ v: [Double]) -> Double { sorted(v, 0.5) }
/// Median, 95th and 99th percentile and the largest.
func spread(_ v: [Double]) -> String { [f(median(v)), f(sorted(v, 0.95)), f(sorted(v, 0.99)), f(v.max() ?? .nan)].joined(separator: " / ") }
func worst(_ a: [Float], _ b: [Float]) -> Float { zip(a, b).map { abs($0 - $1) }.max() ?? .nan }
func pad(_ s: String, _ n: Int) -> String { s.count >= n ? s : s + String(repeating: " ", count: n - s.count) }

struct Net { let name: String, channels: Int, height: Int, width: Int, out: Int, macs: Double }

func nets(_ folder: URL, only: [String]) throws -> [Net] {
    try String(contentsOf: folder.appendingPathComponent("nets.csv"), encoding: .utf8).split(separator: "\n").map { line in
        let c = line.split(separator: ",").map(String.init)
        return Net(name: c[0], channels: Int(c[1])!, height: Int(c[2])!, width: Int(c[3])!, out: Int(c[4])!, macs: Double(c[5])!)
    }.filter { only.isEmpty || only.contains($0.name) }
}

/// `--name value` or a default.
func option(_ name: String, _ fallback: String) -> String {
    let a = CommandLine.arguments
    guard let i = a.firstIndex(of: "--" + name), i + 1 < a.count else { return fallback }
    return a[i + 1]
}

/// Energy by part of the chip, from the counters `powermetrics` reads, without needing root. It tells where a network
/// really ran, which no public interface does. Private and only for measuring; without it everything else still works.
final class Energy {
    private typealias Copy = @convention(c) (CFString, CFString?, UInt64, UInt64, UInt64) -> Unmanaged<CFMutableDictionary>?
    private typealias Subscribe = @convention(c) (
        UnsafeRawPointer?, CFMutableDictionary, UnsafeMutablePointer<Unmanaged<CFMutableDictionary>?>, UInt64, CFTypeRef?
    ) -> Unmanaged<CFTypeRef>?
    private typealias Sample = @convention(c) (CFTypeRef, CFMutableDictionary, CFTypeRef?) -> Unmanaged<CFDictionary>?
    private typealias Delta = @convention(c) (CFDictionary, CFDictionary, CFTypeRef?) -> Unmanaged<CFDictionary>?
    private typealias Text = @convention(c) (CFDictionary) -> Unmanaged<CFString>?
    private typealias Value = @convention(c) (CFDictionary, Int32) -> Int64

    private let sampleCall: Sample, delta: Delta, name: Text, unit: Text, value: Value
    private let subscription: CFTypeRef, channels: CFMutableDictionary

    init?() {
        guard let library = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW) else { return nil }
        func call<T>(_ symbol: String, _: T.Type) -> T? { dlsym(library, symbol).map { unsafeBitCast($0, to: T.self) } }
        guard let copy = call("IOReportCopyChannelsInGroup", Copy.self), let subscribe = call("IOReportCreateSubscription", Subscribe.self),
            let sampleCall = call("IOReportCreateSamples", Sample.self), let delta = call("IOReportCreateSamplesDelta", Delta.self),
            let name = call("IOReportChannelGetChannelName", Text.self), let unit = call("IOReportChannelGetUnitLabel", Text.self),
            let value = call("IOReportSimpleGetIntegerValue", Value.self),
            let wanted = copy("Energy Model" as CFString, nil, 0, 0, 0)?.takeRetainedValue()
        else { return nil }
        var got: Unmanaged<CFMutableDictionary>?
        guard let subscription = subscribe(nil, wanted, &got, 0, nil)?.takeRetainedValue(), let channels = got?.takeUnretainedValue()
        else { return nil }
        (self.sampleCall, self.delta, self.name, self.unit, self.value) = (sampleCall, delta, name, unit, value)
        (self.subscription, self.channels) = (subscription, channels)
    }

    func sample() -> CFDictionary? { sampleCall(subscription, channels, nil)?.takeRetainedValue() }

    /// Millijoules since `start`, for the Neural Engine and the GPU.
    func since(_ start: CFDictionary?) -> (engine: Double, gpu: Double)? {
        guard let start, let end = sample(), let change = delta(start, end, nil)?.takeRetainedValue(),
            let items = (change as NSDictionary)["IOReportChannels"] as? [NSDictionary]
        else { return nil }
        var (engine, gpu) = (0.0, 0.0)
        for item in items {
            guard let label = name(item as CFDictionary)?.takeUnretainedValue() as String? else { continue }
            let scale: Double
            switch (unit(item as CFDictionary)?.takeUnretainedValue() as String?)?.trimmingCharacters(in: .whitespaces) {
            case "nJ": scale = 1e-6
            case "uJ", "µJ": scale = 1e-3
            case "J": scale = 1e3
            default: scale = 1
            }
            if label.hasPrefix("ANE") { engine += Double(value(item as CFDictionary, 0)) * scale }
            if label == "GPU Energy" { gpu += Double(value(item as CFDictionary, 0)) * scale }
        }
        return (engine, gpu)
    }
}

/// "engine 3.1 mJ, GPU 0.2 mJ" for each of `calls`, or a note that it isn't known.
func energyText(_ e: (engine: Double, gpu: Double)?, calls: Int) -> String {
    guard let e else { return "energy not known" }
    return "engine \(f(e.engine / Double(calls))) mJ, GPU \(f(e.gpu / Double(calls))) mJ"
}
