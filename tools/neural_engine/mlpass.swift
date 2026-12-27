import Foundation
import Metal

/// Metal 4's machine learning pass. Apple writes that the system chooses the GPU or the Neural Engine for each network. This
/// shows which it takes and whether other GPU work goes on beside it.
@main struct Main {
    static func main() throws {
        setvbuf(stdout, nil, _IOLBF, 0)
        let folder = URL(fileURLWithPath: option("nets", "nets"))
        let only = option("only", "").split(separator: ",").map(String.init)
        let calls = Int(option("calls", "100"))!
        let gpu = try Gpu()
        let device = gpu.device
        let energy = Energy()
        let small = Planes(device, channels: 16, height: 16, width: 16)
        gpu.calibrate(target: Double(option("load", "12"))!, small.buffer)
        let queue = device.makeMTL4CommandQueue()!
        let compiler = try device.makeCompiler(descriptor: MTL4CompilerDescriptor())
        print("ms: median / 95% / 99% / most")
        for net in try nets(folder, only: only) {
            let function = MTL4LibraryFunctionDescriptor()
            function.name = "main"
            function.library = try device.makeLibrary(URL: folder.appendingPathComponent(net.name + ".mtlpackage"))
            let descriptor = MTL4MachineLearningPipelineDescriptor()
            descriptor.machineLearningFunctionDescriptor = function
            let options = MTL4PipelineOptions()
            options.shaderReflection = .bindingInfo
            descriptor.options = options
            let start = now()
            let pipeline = try compiler.makeMachineLearningPipelineState(descriptor: descriptor)
            let compiled = now() - start

            let residency = try device.makeResidencySet(descriptor: MTLResidencySetDescriptor())
            let tableDescriptor = MTL4ArgumentTableDescriptor()
            tableDescriptor.maxBufferBindCount = 8
            let table = try device.makeArgumentTable(descriptor: tableDescriptor)
            var tensors: [(name: String, tensor: MTLTensor)] = []
            for case let binding as MTLTensorBinding in pipeline.reflection!.bindings {
                let shape = MTLTensorDescriptor()
                shape.dimensions = binding.dimensions!
                shape.dataType = binding.tensorDataType
                shape.usage = [.machineLearning, .compute]
                shape.storageMode = .shared
                let tensor = try device.makeTensor(descriptor: shape)
                if binding.name == "x" { fill(tensor) }
                table.setResource(tensor.gpuResourceID, bufferIndex: binding.index)
                residency.addAllocation(tensor)
                tensors.append((binding.name, tensor))
            }
            let heapDescriptor = MTLHeapDescriptor()
            heapDescriptor.type = .placement
            heapDescriptor.storageMode = .private
            heapDescriptor.size = max(pipeline.intermediatesHeapSize, 1 << 14)
            let heap = device.makeHeap(descriptor: heapDescriptor)!
            residency.addAllocation(heap)
            residency.commit()
            queue.addResidencySet(residency)
            defer { queue.removeResidencySet(residency) }
            print("\(net.name): \(f(net.macs / 1e9)) billion multiply-adds, compiled in \(f(compiled)) s, heap \(heapDescriptor.size >> 10) KB, "
                + tensors.map { "\($0.name) \($0.tensor.dimensions.extents)" }.joined(separator: ", "))

            let allocator = device.makeCommandAllocator()!, commands = device.makeCommandBuffer()!
            let event = device.makeSharedEvent()!
            for load in [nil, Load.rays, .stream] {
                var passes: [Double] = [], calls_: [Double] = [], loads: [Double] = []
                // The first ten are left out, and the energy counted starts after them.
                var before: CFDictionary?
                for n in 0..<calls + 10 {
                    if n == 10 { before = energy?.sample() }
                    let busy = load.map { load in
                        let work = gpu.queue.makeCommandBuffer()!
                        gpu.load(work, load, after: small.buffer)
                        work.commit()
                        return work
                    }
                    let t = now()
                    allocator.reset()
                    commands.beginCommandBuffer(allocator: allocator)
                    let encoder = commands.makeMachineLearningCommandEncoder()!
                    encoder.setPipelineState(pipeline)
                    encoder.setArgumentTable(table)
                    encoder.dispatchNetwork(intermediatesHeap: heap)
                    encoder.endEncoding()
                    commands.endCommandBuffer()
                    let reported = DispatchSemaphore(value: 0)
                    let span = UnsafeMutablePointer<Double>.allocate(capacity: 1)
                    defer { span.deallocate() }
                    let commit = MTL4CommitOptions()
                    commit.addFeedbackHandler { feedback in
                        if let error = feedback.error { fatalError("GPU error, stop here and send this line: \(error)") }
                        span.pointee = feedback.gpuEndTime - feedback.gpuStartTime
                        reported.signal()
                    }
                    let value = event.signaledValue + 1
                    queue.commit([commands], options: commit)
                    queue.signalEvent(event, value: value)
                    guard event.wait(untilSignaledValue: value, timeoutMS: 10_000) else { fatalError("no answer in 10 s") }
                    let whole = (now() - t) * 1000
                    reported.wait()
                    busy?.waitUntilCompleted()
                    if let busy { gpu.check(busy) }
                    if n < 10 { continue }
                    passes.append(span.pointee * 1000)
                    calls_.append(whole)
                    if let busy { loads.append((busy.gpuEndTime - busy.gpuStartTime) * 1000) }
                }
                print("  \(pad(load?.rawValue ?? "alone", 7)) pass \(spread(passes)), commit to answer \(spread(calls_)), load \(spread(loads)), "
                    + energyText(energy?.since(before), calls: calls))
            }
        }
    }
    /// Random numbers from 0 to 1, so that no part of the chip can skip zeros.
    static func fill(_ tensor: MTLTensor) {
        let sizes = tensor.dimensions.extents
        var steps = [1]
        for size in sizes.dropLast() { steps.append(steps.last! * size) }
        let values = (0..<sizes.reduce(1, *)).map { _ in Float16.random(in: 0...1) }
        tensor.replace(
            sliceOrigin: MTLTensorExtents(sizes.map { _ in 0 })!, sliceDimensions: tensor.dimensions, withBytes: values,
            strides: MTLTensorExtents(steps)!)
    }
}
