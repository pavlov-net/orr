import CoreAI
import Foundation
import IOSurface
import Metal

/// Core AI, the framework that macOS 27 adds beside Core ML. It alone documents both a preference for the Neural Engine and
/// a network that takes its turn in a program's own Metal queue.
@main struct Main {
    static func main() async throws {
        setvbuf(stdout, nil, _IOLBF, 0)
        let folder = URL(fileURLWithPath: option("nets", "nets"))
        let only = option("only", "").split(separator: ",").map(String.init)
        let calls = Int(option("calls", "100"))!
        let gpu = try Gpu()
        let energy = Energy()
        let small = Planes(gpu.device, channels: 16, height: 16, width: 16)
        gpu.calibrate(target: Double(option("load", "12"))!, small.buffer)
        let other = gpu.device.makeCommandQueue()!
        print("available: \(ComputeUnitKind.availableKinds). ms: median / 95% / 99% / most")
        for net in try nets(folder, only: only) {
            let url = folder.appendingPathComponent(net.name + ".aimodel")
            let x = Planes(gpu.device, channels: net.channels, height: net.height, width: net.width)
            let y = Planes(gpu.device, channels: net.out, height: net.height, width: net.width)
            print("\(net.name): \(f(net.macs / 1e9)) billion multiply-adds")
            var expected: [[Float]] = []
            let cpu = try await AIModel(contentsOf: url, options: .cpuOnly).loadFunction(named: "main")!
            for seed in 0..<UInt32(2) {
                await fill(gpu, x, seed)
                try await run(cpu, x, y)
                expected.append(y.picked())
            }
            for kind in [ComputeUnitKind.neuralEngine, .gpu] {
                let start = now()
                let options = SpecializationOptions(preferredComputeUnitKind: kind)
                let function = try await AIModel(contentsOf: url, options: options).loadFunction(named: "main")!
                let loaded = now() - start
                if case .ndArray(let d)? = function.descriptor.inputDescriptor(of: "x") {
                    print("  \(kind): loaded in \(f(loaded)) s, strides wanted \(d.preferredStrides), \(String(describing: d.interleaveLayout)), given \(strides(x))")
                }
                for _ in 0..<10 { try await run(function, x, y) }
                let error = worst(y.picked(), expected[1])
                var times: [Double] = []
                let before = energy?.sample()
                for _ in 0..<calls {
                    let t = now()
                    try await run(function, x, y)
                    times.append((now() - t) * 1000)
                }
                print("    run:              \(spread(times)), \(energyText(energy?.since(before), calls: calls)), error \(error)")
                for load in [nil, Load.rays] {
                    try await queued(gpu, other, function, x, y, expected, load, calls, energy)
                }
            }
        }
    }

    static func strides(_ p: Planes) -> [Int] { [p.channels * p.height * p.stride, p.height * p.stride, p.stride, 1] }
    static func shape(_ p: Planes) -> [Int] { [1, p.channels, p.height, p.width] }

    static func fill(_ gpu: Gpu, _ x: Planes, _ seed: UInt32) async {
        let commands = gpu.queue.makeCommandBuffer()!
        gpu.fill(commands, x, seed: seed)
        commands.commit()
        await commands.completed()
        gpu.check(commands)
    }

    static func run(_ function: InferenceFunction, _ x: Planes, _ y: Planes) async throws {
        let (from, to) = (x.buffer, y.buffer)
        defer { withExtendedLifetime((from, to)) {} }
        var inputs = InferenceFunction.Inputs()
        inputs.insert(NDArray.RawView(metalBuffer: from, scalarType: .float16, shape: shape(x), strides: strides(x)), for: "x")
        var outputs = InferenceFunction.MutableViews()
        outputs.insert(NDArray.MutableRawView(metalBuffer: to, scalarType: .float16, shape: shape(y), strides: strides(y)), for: "y")
        _ = try await function.run(inputs: inputs, outputViews: outputs)
    }

    /// The network between two passes of one Metal queue, with no CPU code of ours in between. `load` runs in another queue.
    static func queued(
        _ gpu: Gpu, _ other: MTLCommandQueue, _ function: InferenceFunction, _ x: Planes, _ y: Planes, _ expected: [[Float]],
        _ load: Load?, _ frames: Int, _ energy: Energy?
    ) async throws {
        let stream = ComputeStream(commandQueue: gpu.queue)
        let picks = gpu.device.makeBuffer(length: Gpu.picks * 4, options: .storageModeShared)!
        var encode: [Double] = [], between: [Double] = [], loads: [Double] = [], error: Float = 0, stale: Float = 0
        let before = energy?.sample()
        for n in 0..<frames {
            let busy = load.map { load in
                let commands = other.makeCommandBuffer()!
                gpu.load(commands, load, after: gpu.big)
                commands.commit()
                return commands
            }
            let first = gpu.queue.makeCommandBuffer()!
            gpu.fill(first, x, seed: UInt32(n % 2))
            first.commit()
            let t = now()
            let input = InferenceFunction.AsyncValue(unsafeBuffer: x.buffer, scalarType: .float16, shape: shape(x), strides: strides(x))
            var answer = InferenceFunction.AsyncMutableValue(unsafeBuffer: y.buffer, scalarType: .float16, shape: shape(y), strides: strides(y))
            var outputs = InferenceFunction.AsyncMutableViews()
            outputs.insert(&answer, for: "y")
            _ = try function.encode(inputs: ["x": input], outputViews: outputs, to: stream)
            encode.append((now() - t) * 1000)
            let last = gpu.queue.makeCommandBuffer()!
            gpu.pick(last, y, into: picks)
            last.commit()
            await last.completed()
            await busy?.completed()
            for commands in [first, last, busy].compactMap({ $0 }) { gpu.check(commands) }
            let got = UnsafeBufferPointer(start: picks.contents().assumingMemoryBound(to: Float.self), count: Gpu.picks)
            error = max(error, worst(Array(got), expected[n % 2]))
            if n > 0 { stale = max(stale, worst(Array(got), expected[(n + 1) % 2])) }
            between.append((last.gpuEndTime - first.gpuEndTime) * 1000)
            if let busy { loads.append((busy.gpuEndTime - busy.gpuStartTime) * 1000) }
        }
        print("    \(pad("in a queue\(load.map { ", " + $0.rawValue } ?? ""):", 17)) \(spread(between)) from pass to pass, encoding \(spread(encode)), "
            + "load \(spread(loads)), \(energyText(energy?.since(before), calls: frames)), error \(error), "
            + "against the frame before \(stale)")
    }
}
