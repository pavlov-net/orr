import CoreML
import Foundation
import Metal

/// A Core ML network bound to memory that the GPU shares.
final class Bound {
    let model: MLModel, input: MLDictionaryFeatureProvider, options = MLPredictionOptions(), output: MLMultiArray

    init(_ compiled: URL, _ units: MLComputeUnits, x: Planes, y: Planes) throws {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units
        model = try MLModel(contentsOf: compiled, configuration: configuration)
        func array(_ p: Planes) -> MLMultiArray {
            MLMultiArray(pixelBuffer: p.pixels, shape: [1, p.channels, p.height, p.width].map { NSNumber(value: $0) })
        }
        input = try MLDictionaryFeatureProvider(dictionary: ["x": array(x)])
        output = array(y)
        options.outputBackings = ["y": output]
    }

    /// Returns false if Core ML put the answer elsewhere than asked.
    @discardableResult func run() throws -> Bool {
        let answer = try model.prediction(from: input, options: options)
        let array = answer.featureValue(for: "y")?.multiArrayValue
        return array === output || array?.pixelBuffer === output.pixelBuffer
    }
}

func compiled(_ folder: URL, _ net: Net) throws -> URL {
    let kept = FileManager.default.temporaryDirectory.appendingPathComponent("neural-engine-test-\(net.name).mlmodelc")
    if !FileManager.default.fileExists(atPath: kept.path) {
        try FileManager.default.moveItem(at: MLModel.compileModel(at: folder.appendingPathComponent(net.name + ".mlpackage")), to: kept)
    }
    return kept
}

/// The share of the network's estimated cost that Core ML means to run on the Neural Engine.
func planned(_ url: URL) async throws -> String {
    let configuration = MLModelConfiguration()
    configuration.computeUnits = .cpuAndNeuralEngine
    let plan = try await MLComputePlan.load(contentsOf: url, configuration: configuration)
    guard case let .program(program) = plan.modelStructure, let main = program.functions["main"] else { return "?" }
    var (engine, all) = (0.0, 0.0)
    for operation in main.block.operations {
        guard let cost = plan.estimatedCost(of: operation)?.weight, let usage = plan.deviceUsage(for: operation) else { continue }
        all += cost
        if case .neuralEngine = usage.preferred { engine += cost }
    }
    return all > 0 ? "\(Int((engine / all * 100).rounded()))%" : "?"
}

@main struct Main {
    static func main() async throws {
        setvbuf(stdout, nil, _IOLBF, 0)
        let folder = URL(fileURLWithPath: option("nets", "nets"))
        let only = option("only", "").split(separator: ",").map(String.init)
        let gpu = try Gpu()
        print("\(gpu.device.name), macOS \(ProcessInfo.processInfo.operatingSystemVersionString)")
        switch CommandLine.arguments.dropFirst().first {
        case "speed": try await speed(gpu, try nets(folder, only: only), folder)
        case "frame": try frame(gpu, try nets(folder, only: only), folder)
        default: print("coreml speed|frame [--nets FOLDER] [--only a,b]")
        }
    }

    static func speed(_ gpu: Gpu, _ nets: [Net], _ folder: URL) async throws {
        let energy = Energy()
        let calls = Int(option("calls", "100"))!
        print("ms a call over \(calls) calls: median / 95% / 99% / most. Error is against the CPU's answer, at \(Gpu.picks) places.")
        for net in nets {
            let url = try compiled(folder, net)
            let x = Planes(gpu.device, channels: net.channels, height: net.height, width: net.width)
            let y = Planes(gpu.device, channels: net.out, height: net.height, width: net.width)
            let commands = gpu.queue.makeCommandBuffer()!
            gpu.fill(commands, x, seed: 0)
            commands.commit()
            commands.waitUntilCompleted()
            gpu.check(commands)
            let reference = try Bound(url, .cpuOnly, x: x, y: y)
            try reference.run()
            let expected = y.picked()
            let share = try await planned(url)
            print("\(net.name): \(f(net.macs / 1e9)) billion multiply-adds, planned for the Neural Engine: \(share)")
            for (label, units) in [("engine", MLComputeUnits.cpuAndNeuralEngine), ("gpu", .cpuAndGPU)] {
                let start = now()
                let bound = try Bound(url, units, x: x, y: y)
                let loaded = now() - start
                memset(y.buffer.contents(), 0, y.buffer.length)
                var inPlace = true
                for _ in 0..<10 { inPlace = try bound.run() && inPlace }
                let error = worst(y.picked(), expected)
                let before = energy?.sample()
                let times = try (0..<calls).map { _ in
                    let t = now()
                    try bound.run()
                    return (now() - t) * 1000
                }
                print("  \(pad(label, 7)) \(spread(times)), \(energyText(energy?.since(before), calls: calls)), error \(error), "
                    + "\(inPlace ? "in place" : "COPIED"), loaded in \(f(loaded)) s")
            }
        }
    }

    /// Frames in one GPU queue: a pass writes the network's input, a load stands for the path tracing, and a last pass reads
    /// the network's answer. The network runs on the Neural Engine beside the load.
    static func frame(_ gpu: Gpu, _ nets: [Net], _ folder: URL) throws {
        let frames = Int(option("frames", "300"))!
        let target = Double(option("load", "12"))!
        let pace = Double(option("pace", "16.667"))! / 1000
        let small = Planes(gpu.device, channels: 16, height: 16, width: 16)
        gpu.calibrate(target: target, small.buffer)
        print("""
            \(frames) frames, one each \(f(pace * 1000)) ms (0: one after another). All ms: median / 95% / 99% / most.
              woke:  the input pass ended on the GPU -> the CPU thread is running
              net:   the prediction call
              ready: the input pass ended on the GPU -> the answer is there and the GPU is told
              load:  GPU time of the load; frame: first pass starts -> last pass ends
            """)
        for net in nets {
            let url = try compiled(folder, net)
            let x = Planes(gpu.device, channels: net.channels, height: net.height, width: net.width)
            let y = Planes(gpu.device, channels: net.out, height: net.height, width: net.width)
            let reference = try Bound(url, .cpuOnly, x: x, y: y)
            var expected: [[Float]] = []
            for seed in 0..<UInt32(2) {
                let commands = gpu.queue.makeCommandBuffer()!
                gpu.fill(commands, x, seed: seed)
                commands.commit()
                commands.waitUntilCompleted()
                gpu.check(commands)
                try reference.run()
                expected.append(y.picked())
            }
            let bound = try Bound(url, .cpuAndNeuralEngine, x: x, y: y)
            for _ in 0..<10 { try bound.run() }
            print(net.name)
            for load in Load.allCases {
                try frames_(gpu, nil, x, y, expected, load, frames, pace, spin: false)
                try frames_(gpu, bound, x, y, expected, load, frames, pace, spin: false)
                if load == .rays { try frames_(gpu, bound, x, y, expected, load, frames, pace, spin: true) }
            }
        }
    }

    static func frames_(
        _ gpu: Gpu, _ bound: Bound?, _ x: Planes, _ y: Planes, _ expected: [[Float]], _ load: Load, _ frames: Int, _ pace: Double, spin: Bool
    ) throws {
        let event = gpu.device.makeSharedEvent()!
        let picks = gpu.device.makeBuffer(length: Gpu.picks * 4, options: .storageModeShared)!
        func times() -> UnsafeMutableBufferPointer<Double> { .allocate(capacity: frames) }
        let (woke, called, told) = (times(), times(), times())
        defer { for t in [woke, called, told] { t.deallocate() } }
        let done = DispatchSemaphore(value: 0)
        let warm = 20
        if let bound {
            let thread = Thread {
                for n in 0..<frames {
                    let value = UInt64(2 * n + 1)
                    if spin { while event.signaledValue < value {} } else { _ = event.wait(untilSignaledValue: value, timeoutMS: 10_000) }
                    woke[n] = now()
                    do { try bound.run() } catch { fatalError("prediction: \(error)") }
                    called[n] = now()
                    event.signaledValue = value + 1
                    told[n] = now()
                }
                done.signal()
            }
            thread.qualityOfService = .userInteractive
            thread.start()
        }
        var loads: [Double] = [], whole: [Double] = [], ends: [Double] = [], error: Float = 0
        var next = now()
        for n in 0..<frames {
            if pace > 0 {
                next += pace
                let left = next - now()
                if left > 0 { Thread.sleep(forTimeInterval: left) } else { next = now() }
            }
            let first = gpu.queue.makeCommandBuffer()!
            gpu.fill(first, x, seed: UInt32(n % 2))
            if bound != nil { first.encodeSignalEvent(event, value: UInt64(2 * n + 1)) }
            let middle = gpu.queue.makeCommandBuffer()!
            gpu.load(middle, load, after: x.buffer)
            let last = gpu.queue.makeCommandBuffer()!
            if bound != nil { last.encodeWaitForEvent(event, value: UInt64(2 * n + 2)) }
            gpu.pick(last, y, into: picks)
            for commands in [first, middle, last] { commands.commit() }
            last.waitUntilCompleted()
            for commands in [first, middle, last] { gpu.check(commands) }
            if bound != nil {
                let got = UnsafeBufferPointer(start: picks.contents().assumingMemoryBound(to: Float.self), count: Gpu.picks)
                error = max(error, worst(Array(got), expected[n % 2]))
            }
            ends.append(first.gpuEndTime)
            loads.append((middle.gpuEndTime - middle.gpuStartTime) * 1000)
            whole.append((max(last.gpuEndTime, middle.gpuEndTime) - first.gpuStartTime) * 1000)
        }
        func kept(_ v: [Double]) -> [Double] { Array(v.dropFirst(warm)) }
        let label = pad("  \(load.rawValue) \(bound == nil ? "alone" : spin ? "net, spinning" : "net, waiting")", 24)
        if bound == nil {
            print("\(label) load \(spread(kept(loads))), frame \(spread(kept(whole)))")
            return
        }
        done.wait()
        func from(_ a: some Sequence<Double>, _ b: some Sequence<Double>) -> String { spread(kept(zip(a, b).map { ($1 - $0) * 1000 })) }
        print("\(label) woke \(from(ends, woke)), net \(from(woke, called)), ready \(from(ends, told)), "
            + "load \(spread(kept(loads))), frame \(spread(kept(whole))), error \(error)")
    }
}
