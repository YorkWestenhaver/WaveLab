import AVFoundation
import CoreImage
import Metal
import Observation
import UniformTypeIdentifiers

/// Writes frames to an HEVC movie. Appends are serialised on its own queue.
private final class VideoSink: @unchecked Sendable {
    let url: URL
    let width: Int
    let height: Int
    private let writer: AVAssetWriter
    private let input: AVAssetWriterInput
    private let adaptor: AVAssetWriterInputPixelBufferAdaptor
    private let queue = DispatchQueue(label: "wavelab.video")
    private var dropped = 0

    init(url: URL, width: Int, height: Int) throws {
        self.url = url
        self.width = width
        self.height = height
        writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: max(8_000_000, width * height * 6)]
        ])
        input.expectsMediaDataInRealTime = true
        adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: FrameRecorder.bufferAttributes(width: width, height: height))
        writer.add(input)
        guard writer.startWriting() else { throw writer.error ?? CocoaError(.fileWriteUnknown) }
        writer.startSession(atSourceTime: .zero)
    }

    var pool: CVPixelBufferPool? { adaptor.pixelBufferPool }

    /// Frame `index` is shown at index / 60 s.
    func append(_ buffer: CVPixelBuffer, index: Int64) {
        nonisolated(unsafe) let buffer = buffer
        queue.async { [self] in
            if input.isReadyForMoreMediaData {
                adaptor.append(buffer, withPresentationTime: CMTime(value: index, timescale: 60))
            } else {
                dropped += 1
            }
        }
    }

    func finish(_ completion: @escaping @Sendable (URL, Int) -> Void) {
        queue.async { [self] in
            input.markAsFinished()
            let dropped = dropped
            writer.finishWriting { [url] in completion(url, dropped) }
        }
    }
}

/// Captures what the stage draws: stills as PNG, video as HEVC.
///
/// With `lockToSimulation` on, a video frame is written only when a simulation
/// advanced, so a lattice too heavy to run in real time still plays back
/// smoothly: one simulation frame per video frame.
@MainActor
@Observable
final class FrameRecorder {
    private(set) var isRecording = false
    private(set) var frameCount = 0
    private(set) var lastOutput: URL?
    private(set) var status: String?
    var lockToSimulation = true

    @ObservationIgnored private var sink: VideoSink?
    @ObservationIgnored private var textureCache: CVMetalTextureCache?
    @ObservationIgnored private var wantsStart = false
    @ObservationIgnored private var wantsStill = false

    nonisolated static func bufferAttributes(width: Int, height: Int) -> [String: Any] {
        [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
            kCVPixelBufferMetalCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()
        ]
    }

    func toggleRecording() {
        if isRecording || wantsStart {
            stop()
        } else {
            wantsStart = true
            status = "Starting…"
        }
    }

    func requestStill() { wantsStill = true }

    /// Called by the renderer with the finished frame, before it commits.
    func capture(_ texture: MTLTexture, commands: MTLCommandBuffer, advanced: Bool) {
        let width = texture.width & ~1
        let height = texture.height & ~1
        guard width > 0, height > 0 else { return }
        if textureCache == nil {
            CVMetalTextureCacheCreate(nil, nil, texture.device, nil, &textureCache)
        }

        if wantsStart {
            wantsStart = false
            start(width: width, height: height)
        }
        if let sink, isRecording {
            if sink.width != width || sink.height != height {
                stop(note: "Stopped: the window was resized.")
            } else if advanced || !lockToSimulation, let pool = sink.pool {
                var buffer: CVPixelBuffer?
                CVPixelBufferPoolCreatePixelBuffer(nil, pool, &buffer)
                if let buffer, blit(texture, into: buffer, commands: commands) {
                    let index = Int64(frameCount)
                    frameCount += 1
                    nonisolated(unsafe) let frame = buffer
                    commands.addCompletedHandler { _ in sink.append(frame, index: index) }
                }
            }
        }

        if wantsStill {
            wantsStill = false
            var buffer: CVPixelBuffer?
            CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, Self.bufferAttributes(width: width, height: height) as CFDictionary, &buffer)
            if let buffer, blit(texture, into: buffer, commands: commands) {
                nonisolated(unsafe) let frame = buffer
                commands.addCompletedHandler { [weak self] _ in
                    let url = Self.writePNG(frame)
                    Task { @MainActor in
                        self?.lastOutput = url
                        self?.status = url.map { "Saved \($0.lastPathComponent)" } ?? "Could not save the image."
                    }
                }
            }
        }
    }

    private func start(width: Int, height: Int) {
        do {
            let url = try Self.outputURL(in: .moviesDirectory, extension: "mov")
            sink = try VideoSink(url: url, width: width, height: height)
            frameCount = 0
            isRecording = true
            status = "Recording \(width)×\(height)"
        } catch {
            status = "Could not start recording: \(error.localizedDescription)"
        }
    }

    private func stop(note: String? = nil) {
        wantsStart = false
        guard let sink else {
            status = note
            return
        }
        self.sink = nil
        isRecording = false
        let frames = frameCount
        status = "Finishing…"
        sink.finish { [weak self] url, dropped in
            Task { @MainActor in
                self?.lastOutput = url
                let seconds = String(format: "%.1f", Double(frames - dropped) / 60)
                self?.status = (note.map { $0 + " " } ?? "") + "Saved \(url.lastPathComponent) (\(seconds) s)"
            }
        }
    }

    /// Copies `texture` into a pixel buffer as part of `commands`.
    private func blit(_ texture: MTLTexture, into buffer: CVPixelBuffer, commands: MTLCommandBuffer) -> Bool {
        guard let textureCache else { return false }
        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)
        var wrapped: CVMetalTexture?
        CVMetalTextureCacheCreateTextureFromImage(nil, textureCache, buffer, nil, texture.pixelFormat, width, height, 0, &wrapped)
        guard let wrapped, let target = CVMetalTextureGetTexture(wrapped), let encoder = commands.makeBlitCommandEncoder() else { return false }
        encoder.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0),
                     sourceSize: MTLSize(width: width, height: height, depth: 1),
                     to: target, destinationSlice: 0, destinationLevel: 0, destinationOrigin: MTLOrigin(x: 0, y: 0, z: 0))
        encoder.endEncoding()
        // Keep the wrapper alive until the copy has run.
        nonisolated(unsafe) let keep = wrapped
        commands.addCompletedHandler { _ in _ = keep }
        return true
    }

    private nonisolated static func outputURL(in directory: FileManager.SearchPathDirectory, extension ext: String) throws -> URL {
        let folder = try FileManager.default.url(for: directory, in: .userDomainMask, appropriateFor: nil, create: true)
            .appendingPathComponent("WaveLab", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd 'at' HH.mm.ss"
        return folder.appendingPathComponent("WaveLab \(formatter.string(from: Date())).\(ext)")
    }

    private nonisolated static func writePNG(_ buffer: CVPixelBuffer) -> URL? {
        let image = CIImage(cvPixelBuffer: buffer)
        guard let cgImage = CIContext().createCGImage(image, from: image.extent),
              let url = try? outputURL(in: .picturesDirectory, extension: "png"),
              let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(destination, cgImage, nil)
        return CGImageDestinationFinalize(destination) ? url : nil
    }
}
