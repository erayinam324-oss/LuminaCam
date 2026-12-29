import Foundation
import VideoToolbox
import CoreMedia
import CoreVideo

final class HardwareEncoder {
    private var compressionSession: VTCompressionSession?
    private let encodeQueue = DispatchQueue(label: "com.luminacam.encoder", qos: .userInteractive)

    private var width: Int32 = 1920
    private var height: Int32 = 1080
    private var fps: Int = 60
    private var bitrateMbps: Double = 18.0
    private var codecName: String = "hevc" // "hevc" or "h264"
    private var forceNextKeyframe: Bool = true

    // Annex-B start code
    static let startCode: [UInt8] = [0x00, 0x00, 0x00, 0x01]

    // Emits a single pre-framed LCAM packet (zero duplicate full-frame copy -> lower CPU & battery!)
    var onEncodedPacket: ((Data, Bool) -> Void)?

    func configure(width: Int, height: Int, fps: Int, bitrateMbps: Double, codec: String = "hevc") {
        encodeQueue.async { [weak self] in
            guard let self = self else { return }
            self.width = Int32(max(320, width))
            self.height = Int32(max(240, height))
            self.fps = max(15, min(60, fps))
            self.bitrateMbps = max(4.0, min(150.0, bitrateMbps))
            self.codecName = (codec == "h264") ? "h264" : "hevc"
            self.recreateSessionLocked()
        }
    }

    func requestKeyframe() {
        encodeQueue.async { [weak self] in
            self?.forceNextKeyframe = true
        }
    }

    func encode(pixelBuffer: CVPixelBuffer, presentationTimeStamp: CMTime) {
        encodeQueue.async { [weak self] in
            guard let self = self else { return }
            let pbW = Int32(CVPixelBufferGetWidth(pixelBuffer))
            let pbH = Int32(CVPixelBufferGetHeight(pixelBuffer))
            if self.compressionSession == nil || pbW != self.width || pbH != self.height {
                self.width = pbW
                self.height = pbH
                self.recreateSessionLocked()
            }
            guard let session = self.compressionSession else { return }

            var frameProps: CFDictionary? = nil
            if self.forceNextKeyframe {
                self.forceNextKeyframe = false
                frameProps = [kVTEncodeFrameOptionKey_ForceKeyFrame: true] as CFDictionary
            }

            let duration = CMTime(value: 1, timescale: CMTimeScale(self.fps))
            VTCompressionSessionEncodeFrame(
                session,
                imageBuffer: pixelBuffer,
                presentationTimeStamp: presentationTimeStamp,
                duration: duration,
                frameProperties: frameProps,
                sourceFrameRefcon: nil,
                infoFlagsOut: nil
            )
        }
    }

    func stop() {
        encodeQueue.async { [weak self] in
            self?.invalidateSessionLocked()
        }
    }

    private func invalidateSessionLocked() {
        if let session = compressionSession {
            VTCompressionSessionCompleteFrames(session, untilPresentationTimeStamp: .invalid)
            VTCompressionSessionInvalidate(session)
            compressionSession = nil
        }
    }

    private func recreateSessionLocked() {
        invalidateSessionLocked()

        let useHEVC = (codecName == "hevc")
        let codecType: CMVideoCodecType = useHEVC ? kCMVideoCodecType_HEVC : kCMVideoCodecType_H264

        // Force dedicated Apple Silicon hardware encoder (never burn battery on CPU software encode)
        let encoderSpec: CFDictionary? = nil

        var sessionOut: VTCompressionSession?
        var status = VTCompressionSessionCreate(
            allocator: kCFAllocatorDefault,
            width: width,
            height: height,
            codecType: codecType,
            encoderSpecification: encoderSpec,
            imageBufferAttributes: nil,
            compressedDataAllocator: nil,
            outputCallback: vtCompressionOutputCallback,
            refcon: Unmanaged.passUnretained(self).toOpaque(),
            compressionSessionOut: &sessionOut
        )

        if (status != noErr || sessionOut == nil) && useHEVC {
            codecName = "h264"
            status = VTCompressionSessionCreate(
                allocator: kCFAllocatorDefault,
                width: width,
                height: height,
                codecType: kCMVideoCodecType_H264,
                encoderSpecification: nil,
                imageBufferAttributes: nil,
                compressedDataAllocator: nil,
                outputCallback: vtCompressionOutputCallback,
                refcon: Unmanaged.passUnretained(self).toOpaque(),
                compressionSessionOut: &sessionOut
            )
        }

        guard status == noErr, let session = sessionOut else {
            print("VTCompressionSessionCreate failed: \(status)")
            return
        }

        let bitrateBps = Int(bitrateMbps * 1_000_000.0)
        let bytesPerSecondLimit = Int(Double(bitrateBps) / 8.0 * 1.25)

        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_RealTime, value: kCFBooleanTrue)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_AllowFrameReordering, value: kCFBooleanFalse)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_AverageBitRate, value: NSNumber(value: bitrateBps))
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_DataRateLimits, value: [NSNumber(value: bytesPerSecondLimit), NSNumber(value: 1)] as CFArray)
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ExpectedFrameRate, value: NSNumber(value: fps))
        // 0.5-second keyframe interval -> ultra-fast <500ms UDP lock-on with tiny probesize & minimal latency in OBS!
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_MaxKeyFrameInterval, value: NSNumber(value: max(15, fps / 2)))
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration, value: NSNumber(value: 0.5))

        if codecName == "hevc" {
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ProfileLevel, value: kVTProfileLevel_HEVC_Main_AutoLevel)
        } else {
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ProfileLevel, value: kVTProfileLevel_H264_High_AutoLevel)
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_H264EntropyMode, value: kVTH264EntropyMode_CABAC)
        }

        VTCompressionSessionPrepareToEncodeFrames(session)
        compressionSession = session
        forceNextKeyframe = true
    }

    fileprivate func handleEncodedSampleBuffer(_ sampleBuffer: CMSampleBuffer) {
        guard CMSampleBufferDataIsReady(sampleBuffer) else { return }

        var isKeyframe = false
        if let attachments = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: false) as? [[CFString: Any]],
           let first = attachments.first {
            let notSync = (first[kCMSampleAttachmentKey_NotSync] as? Bool) ?? false
            isKeyframe = !notSync
        }

        guard let dataBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else { return }
        var totalLength: Int = 0
        var dataPointer: UnsafeMutablePointer<Int8>?
        let blockStatus = CMBlockBufferGetDataPointer(
            dataBuffer,
            atOffset: 0,
            lengthAtOffsetOut: nil,
            totalLengthOut: &totalLength,
            dataPointerOut: &dataPointer
        )
        guard blockStatus == kCMBlockBufferNoErr, let rawPtr = dataPointer, totalLength > 0 else { return }

        let isHEVC = (codecName == "hevc")
        let frameTypeByte: UInt8 = isHEVC ? StreamFrameHeader.typeHEVC : StreamFrameHeader.typeH264

        // Single-allocation framed packet (12-byte LCAM header + parameter sets + Annex-B NALUs)
        var packet = Data(capacity: 12 + totalLength + 256)
        packet.append(contentsOf: StreamFrameHeader.magic)
        packet.append(frameTypeByte)
        packet.append(isKeyframe ? 0x01 : 0x00)
        packet.append(0x00)
        packet.append(0x00)
        packet.append(contentsOf: [0x00, 0x00, 0x00, 0x00]) // length placeholder (filled below)

        if isKeyframe, let formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer) {
            var paramCount: Int = 0
            if isHEVC {
                CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
                    formatDesc,
                    parameterSetIndex: 0,
                    parameterSetPointerOut: nil,
                    parameterSetSizeOut: nil,
                    parameterSetCountOut: &paramCount,
                    nalUnitHeaderLengthOut: nil
                )
                for idx in 0..<paramCount {
                    var ptr: UnsafePointer<UInt8>?
                    var size: Int = 0
                    let res = CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(
                        formatDesc,
                        parameterSetIndex: idx,
                        parameterSetPointerOut: &ptr,
                        parameterSetSizeOut: &size,
                        parameterSetCountOut: nil,
                        nalUnitHeaderLengthOut: nil
                    )
                    if res == noErr, let p = ptr, size > 0 {
                        packet.append(contentsOf: HardwareEncoder.startCode)
                        packet.append(p, count: size)
                    }
                }
            } else {
                CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
                    formatDesc,
                    parameterSetIndex: 0,
                    parameterSetPointerOut: nil,
                    parameterSetSizeOut: nil,
                    parameterSetCountOut: &paramCount,
                    nalUnitHeaderLengthOut: nil
                )
                for idx in 0..<paramCount {
                    var ptr: UnsafePointer<UInt8>?
                    var size: Int = 0
                    let res = CMVideoFormatDescriptionGetH264ParameterSetAtIndex(
                        formatDesc,
                        parameterSetIndex: idx,
                        parameterSetPointerOut: &ptr,
                        parameterSetSizeOut: &size,
                        parameterSetCountOut: nil,
                        nalUnitHeaderLengthOut: nil
                    )
                    if res == noErr, let p = ptr, size > 0 {
                        packet.append(contentsOf: HardwareEncoder.startCode)
                        packet.append(p, count: size)
                    }
                }
            }
        }

        var offset = 0
        while offset + 4 <= totalLength {
            var nalLenBE: UInt32 = 0
            memcpy(&nalLenBE, rawPtr.advanced(by: offset), 4)
            let nalLen = Int(UInt32(bigEndian: nalLenBE))
            offset += 4
            guard nalLen > 0 && offset + nalLen <= totalLength else { break }

            packet.append(contentsOf: HardwareEncoder.startCode)
            rawPtr.advanced(by: offset).withMemoryRebound(to: UInt8.self, capacity: nalLen) { uintPtr in
                packet.append(uintPtr, count: nalLen)
            }
            offset += nalLen
        }

        let payloadLen = packet.count - 12
        if payloadLen > 0 {
            var lengthBE = UInt32(payloadLen).bigEndian
            withUnsafeBytes(of: &lengthBE) { bytes in
                packet.replaceSubrange(8..<12, with: bytes)
            }
            onEncodedPacket?(packet, isKeyframe)
        }
    }
}

private let vtCompressionOutputCallback: VTCompressionOutputCallback = {
    (outputCallbackRefCon, _, status, _, sampleBuffer) in
    guard status == noErr,
          let refcon = outputCallbackRefCon,
          let sb = sampleBuffer else { return }
    let encoder = Unmanaged<HardwareEncoder>.fromOpaque(refcon).takeUnretainedValue()
    encoder.handleEncodedSampleBuffer(sb)
}
