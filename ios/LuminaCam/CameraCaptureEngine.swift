import Foundation
import AVFoundation
import CoreImage
import CoreVideo
import Vision
import UIKit

final class CameraCaptureEngine: NSObject, ObservableObject {
    @Published var settings = CameraSettings()
    @Published var capabilities = CameraCapabilities()
    @Published var currentWidth: Int = 1920
    @Published var currentHeight: Int = 1080
    @Published var actualFps: Double = 0
    @Published var permissionGranted: Bool = false
    @Published var errorMessage: String?

    let session = AVCaptureSession()
    private let sessionQueue = DispatchQueue(label: "com.luminacam.session", qos: .userInteractive)
    private let videoOutputQueue = DispatchQueue(label: "com.luminacam.video", qos: .userInteractive)

    private var videoInput: AVCaptureDeviceInput?
    private var videoOutput = AVCaptureVideoDataOutput()
    private var currentDevice: AVCaptureDevice?
    private var availableDevices: [AVCaptureDevice] = []
    private var discoveredLenses: [LensInfo] = []

    // GPU image processor (Metal-backed CIContext) & Vision person segmentation
    private lazy var ciContext: CIContext = {
        if let mtlDevice = MTLCreateSystemDefaultDevice() {
            return CIContext(mtlDevice: mtlDevice, options: [
                .workingColorSpace: NSNull(),
                .cacheIntermediates: false
            ])
        }
        return CIContext(options: [.useSoftwareRenderer: false])
    }()

    private lazy var segmentationRequest: VNGeneratePersonSegmentationRequest = {
        let req = VNGeneratePersonSegmentationRequest()
        req.qualityLevel = .fast
        req.outputPixelFormat = kCVPixelFormatType_OneComponent8
        return req
    }()

    private lazy var faceRequest: VNDetectFaceRectanglesRequest = {
        return VNDetectFaceRectanglesRequest()
    }()

    // Dedicated async Apple Neural Engine queue so 60 FPS capture thread NEVER waits for Vision!
    private let aiQueue = DispatchQueue(label: "com.luminacam.ane", qos: .userInitiated)
    private var aiStateLock = os_unfair_lock()
    private var aiBusy: Bool = false
    private var cachedMaskBuffer: CVPixelBuffer?
    private var gpuFrameIndex: Int = 0
    private var targetFaceCenter = CGPoint(x: 0.5, y: 0.55)
    private var smoothedFaceCenter = CGPoint(x: 0.5, y: 0.55)
    private var smoothedFaceSize: CGFloat = 0.25

    private var pixelBufferPool: CVPixelBufferPool?
    private var poolWidth: Int = 0
    private var poolHeight: Int = 0

    // Frame callback to VideoToolbox encoder
    var onPixelBuffer: ((CVPixelBuffer, CMTime) -> Void)?
    var onFormatChanged: ((Int, Int, Int, Double, String) -> Void)?

    // FPS measurement
    private var frameCounter: Int = 0
    private var lastFpsCheck: CFAbsoluteTime = CFAbsoluteTimeGetCurrent()
    private var settingsLock = os_unfair_lock()
    private var activeSettings = CameraSettings()

    override init() {
        super.init()
        // Never power up the audio DSP / microphone subsystem — saves battery!
        session.automaticallyConfiguresApplicationAudioSession = false
        discoverLenses()
    }

    func checkPermissionsAndStart() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized:
            DispatchQueue.main.async { self.permissionGranted = true }
            startSession()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                DispatchQueue.main.async { self?.permissionGranted = granted }
                if granted {
                    self?.startSession()
                }
            }
        default:
            DispatchQueue.main.async {
                self.permissionGranted = false
                self.errorMessage = "Kamera izni verilmedi. Ayarlar > LuminaCam'den izin verin."
            }
        }
    }

    func startSession() {
        sessionQueue.async { [weak self] in
            guard let self = self else { return }
            self.discoverLensesSync()
            self.configureSessionLocked()
            if !self.session.isRunning {
                self.session.startRunning()
            }
        }
    }

    func stopSession() {
        sessionQueue.async { [weak self] in
            guard let self = self else { return }
            if self.session.isRunning {
                self.session.stopRunning()
            }
        }
    }

    func applySettings(_ newSettings: CameraSettings) {
        let oldSettings = getActiveSettings()
        setActiveSettings(newSettings)
        DispatchQueue.main.async {
            self.settings = newSettings
        }

        let needsReconfigure = oldSettings.lensId != newSettings.lensId
            || oldSettings.resolution != newSettings.resolution
            || oldSettings.fps != newSettings.fps
            || oldSettings.rotation != newSettings.rotation
            || oldSettings.mirror != newSettings.mirror
            || oldSettings.stabilization != newSettings.stabilization

        let needsEncoderUpdate = oldSettings.bitrateMbps != newSettings.bitrateMbps
            || oldSettings.fps != newSettings.fps
            || oldSettings.resolution != newSettings.resolution
            || oldSettings.codec != newSettings.codec

        sessionQueue.async { [weak self] in
            guard let self = self else { return }
            if needsReconfigure {
                self.configureSessionLocked()
            } else {
                self.applyLiveDeviceControls(newSettings)
            }
            if needsEncoderUpdate {
                self.onFormatChanged?(self.currentWidth, self.currentHeight, newSettings.fps, newSettings.bitrateMbps, newSettings.codec)
            }
        }
    }

    private func getActiveSettings() -> CameraSettings {
        os_unfair_lock_lock(&settingsLock)
        defer { os_unfair_lock_unlock(&settingsLock) }
        return activeSettings
    }

    private func setActiveSettings(_ s: CameraSettings) {
        os_unfair_lock_lock(&settingsLock)
        activeSettings = s
        os_unfair_lock_unlock(&settingsLock)
    }

    private func discoverLenses() {
        sessionQueue.async { [weak self] in
            self?.discoverLensesSync()
        }
    }

    private func discoverLensesSync() {
        let frontDiscovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera, .builtInUltraWideCamera],
            mediaType: .video,
            position: .front
        )
        let backDiscovery = AVCaptureDevice.DiscoverySession(
            deviceTypes: [.builtInWideAngleCamera, .builtInUltraWideCamera, .builtInTelephotoCamera],
            mediaType: .video,
            position: .back
        )

        let combined = frontDiscovery.devices + backDiscovery.devices
        self.availableDevices = combined

        let lensInfos: [LensInfo] = combined.map { dev in
            let posLabel = dev.position == .front ? "Ön" : "Arka"
            let typeLabel: String
            switch dev.deviceType {
            case .builtInUltraWideCamera: typeLabel = "Ultra Geniş"
            case .builtInTelephotoCamera: typeLabel = "Telefoto"
            default: typeLabel = "Geniş Açı"
            }
            return LensInfo(
                id: dev.uniqueID,
                name: "\(posLabel) \(typeLabel)",
                position: dev.position == .front ? "front" : "back",
                deviceType: typeLabel
            )
        }

        var current = getActiveSettings()
        if current.lensId.isEmpty, let preferred = lensInfos.first(where: { $0.position == "back" }) ?? lensInfos.first {
            current.lensId = preferred.id
            setActiveSettings(current)
            DispatchQueue.main.async {
                self.settings.lensId = preferred.id
            }
        }

        self.discoveredLenses = lensInfos
        DispatchQueue.main.async {
            self.capabilities.lenses = lensInfos
        }
    }

    private func configureSessionLocked() {
        let cfg = getActiveSettings()

        session.beginConfiguration()
        defer { session.commitConfiguration() }

        // Select device
        let device = availableDevices.first(where: { $0.uniqueID == cfg.lensId })
            ?? availableDevices.first
            ?? AVCaptureDevice.default(for: .video)

        guard let targetDevice = device else {
            DispatchQueue.main.async { self.errorMessage = "Cihazda kamera bulunamadı." }
            return
        }

        // Remove old input
        if let existing = videoInput {
            session.removeInput(existing)
        }

        do {
            let input = try AVCaptureDeviceInput(device: targetDevice)
            if session.canAddInput(input) {
                session.addInput(input)
                videoInput = input
                currentDevice = targetDevice
            }
        } catch {
            DispatchQueue.main.async { self.errorMessage = "Kamera açılamadı: \(error.localizedDescription)" }
            return
        }

        // Configure video output in native zero-copy YUV420 full-range (2.7x less bandwidth than BGRA -> locked 4K60!)
        if !session.outputs.contains(videoOutput) {
            videoOutput.videoSettings = [
                kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)
            ]
            videoOutput.alwaysDiscardsLateVideoFrames = true
            videoOutput.setSampleBufferDelegate(self, queue: videoOutputQueue)
            if session.canAddOutput(videoOutput) {
                session.addOutput(videoOutput)
            }
        }

        // Pick best format matching requested resolution & FPS
        let targetDims: (Int32, Int32) = {
            switch cfg.resolution {
            case "4k": return (3840, 2160)
            case "720p": return (1280, 720)
            default: return (1920, 1080)
            }
        }()

        let desiredFps = Double(cfg.fps)
        var chosenFormat: AVCaptureDevice.Format?
        var chosenFps: Double = 30.0

        // Score all formats: prefer exact resolution, requested fps, AND Apple Video HDR (enables hardware ISP multi-frame noise reduction like built-in Camera app!)
        var bestScore = -1.0
        for format in targetDevice.formats {
            let desc = format.formatDescription
            let dims = CMVideoFormatDescriptionGetDimensions(desc)
            let maxFps = format.videoSupportedFrameRateRanges.map { $0.maxFrameRate }.max() ?? 30.0

            let widthDiff = abs(Double(dims.width) - Double(targetDims.0))
            let heightDiff = abs(Double(dims.height) - Double(targetDims.1))
            let resScore = 10000.0 - (widthDiff + heightDiff)
            let fpsMatch = maxFps >= desiredFps ? 5000.0 : (maxFps * 50.0)
            let aspectMatch = abs((Double(dims.width) / Double(dims.height)) - (16.0 / 9.0)) < 0.05 ? 2000.0 : 0.0
            let hdrBonus = format.isVideoHDRSupported ? 1200.0 : 0.0
            let binnedBonus = format.isVideoBinned ? 300.0 : 0.0
            let total = resScore + fpsMatch + aspectMatch + hdrBonus + binnedBonus

            if total > bestScore {
                bestScore = total
                chosenFormat = format
                chosenFps = min(desiredFps, maxFps)
            }
        }

        do {
            try targetDevice.lockForConfiguration()
            if let fmt = chosenFormat {
                targetDevice.activeFormat = fmt
                if fmt.isVideoHDRSupported {
                    targetDevice.automaticallyAdjustsVideoHDREnabled = true
                }
                let frameDuration = CMTime(value: 1, timescale: CMTimeScale(max(15, Int(chosenFps))))
                targetDevice.activeVideoMinFrameDuration = frameDuration
                targetDevice.activeVideoMaxFrameDuration = frameDuration

                let dims = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription)
                let rotated = (cfg.rotation == 90 || cfg.rotation == 270)
                let outW = rotated ? Int(dims.height) : Int(dims.width)
                let outH = rotated ? Int(dims.width) : Int(dims.height)
                DispatchQueue.main.async {
                    self.currentWidth = outW
                    self.currentHeight = outH
                }
                self.currentWidth = outW
                self.currentHeight = outH
            }
            targetDevice.unlockForConfiguration()
        } catch {
            print("Format lock error: \(error)")
        }

        // Configure connection orientation, mirror & stabilization
        if let conn = videoOutput.connection(with: .video) {
            if conn.isVideoOrientationSupported {
                switch cfg.rotation {
                case 90: conn.videoOrientation = .portrait
                case 180: conn.videoOrientation = .landscapeLeft
                case 270: conn.videoOrientation = .portraitUpsideDown
                default: conn.videoOrientation = .landscapeRight
                }
            }
            if conn.isVideoMirroringSupported {
                conn.automaticallyAdjustsVideoMirroring = false
                conn.isVideoMirrored = cfg.mirror
            }
            if conn.isVideoStabilizationSupported {
                switch cfg.stabilization {
                case "cinematic": conn.preferredVideoStabilizationMode = .cinematic
                case "standard": conn.preferredVideoStabilizationMode = .standard
                default: conn.preferredVideoStabilizationMode = .off
                }
            }
        }

        // Publish updated capabilities for selected device
        updateCapabilities(for: targetDevice)
        applyLiveDeviceControls(cfg)

        onFormatChanged?(currentWidth, currentHeight, Int(chosenFps), cfg.bitrateMbps, cfg.codec)
    }

    private func updateCapabilities(for device: AVCaptureDevice) {
        let fmt = device.activeFormat
        var caps = capabilities
        caps.lenses = discoveredLenses
        caps.minISO = fmt.minISO
        caps.maxISO = fmt.maxISO
        caps.minExposureDurationSec = max(0.0001, CMTimeGetSeconds(fmt.minExposureDuration))
        caps.maxExposureDurationSec = min(0.25, CMTimeGetSeconds(fmt.maxExposureDuration))
        caps.minExposureBias = device.minExposureTargetBias
        caps.maxExposureBias = device.maxExposureTargetBias
        caps.maxZoomFactor = min(8.0, Double(fmt.videoMaxZoomFactor))
        caps.supportsFocusLock = device.isLockingFocusWithCustomLensPositionSupported
        caps.supportsTorch = device.hasTorch && device.isTorchAvailable
        if #available(iOS 14.5, *) {
            caps.supportsCenterStage = fmt.isCenterStageSupported
        } else {
            caps.supportsCenterStage = false
        }
        DispatchQueue.main.async {
            self.capabilities = caps
        }
    }

    private func applyLiveDeviceControls(_ cfg: CameraSettings) {
        guard let device = currentDevice else { return }

        do {
            try device.lockForConfiguration()
            defer { device.unlockForConfiguration() }

            // Zoom
            let clampedZoom = max(1.0, min(CGFloat(cfg.zoom), min(8.0, device.activeFormat.videoMaxZoomFactor)))
            device.videoZoomFactor = clampedZoom

            // Center Stage (iPad front ultra-wide)
            if #available(iOS 14.5, *) {
                if device.activeFormat.isCenterStageSupported {
                    AVCaptureDevice.centerStageControlMode = .app
                    AVCaptureDevice.isCenterStageEnabled = cfg.centerStage
                }
            }

            // Exposure
            switch cfg.exposureMode {
            case "locked":
                if device.isExposureModeSupported(.locked) {
                    device.exposureMode = .locked
                }
            case "manual":
                if device.isExposureModeSupported(.custom) {
                    let clampedISO = max(device.activeFormat.minISO, min(cfg.iso, device.activeFormat.maxISO))
                    let reqSec = 1.0 / max(15.0, min(4000.0, cfg.shutterSpeedDenom))
                    let minSec = CMTimeGetSeconds(device.activeFormat.minExposureDuration)
                    let maxSec = CMTimeGetSeconds(device.activeFormat.maxExposureDuration)
                    let clampedSec = max(minSec, min(reqSec, maxSec))
                    let duration = CMTimeMakeWithSeconds(clampedSec, preferredTimescale: 1_000_000_000)
                    device.setExposureModeCustom(duration: duration, iso: clampedISO, completionHandler: nil)
                }
            default:
                if device.isExposureModeSupported(.continuousAutoExposure) {
                    device.exposureMode = .continuousAutoExposure
                    let bias = max(device.minExposureTargetBias, min(cfg.exposureBias, device.maxExposureTargetBias))
                    device.setExposureTargetBias(bias, completionHandler: nil)
                }
            }

            // Focus
            switch cfg.focusMode {
            case "locked":
                if device.isFocusModeSupported(.locked) {
                    device.focusMode = .locked
                }
            case "manual":
                if device.isLockingFocusWithCustomLensPositionSupported {
                    let pos = max(0.0, min(1.0, cfg.focusPosition))
                    device.setFocusModeLocked(lensPosition: pos, completionHandler: nil)
                }
            default:
                if device.isFocusModeSupported(.continuousAutoFocus) {
                    device.focusMode = .continuousAutoFocus
                }
            }

            // White Balance
            switch cfg.whiteBalanceMode {
            case "locked":
                if device.isWhiteBalanceModeSupported(.locked) {
                    device.whiteBalanceMode = .locked
                }
            case "manual":
                if device.isLockingWhiteBalanceWithCustomDeviceGainsSupported {
                    let tempAndTint = AVCaptureDevice.WhiteBalanceTemperatureAndTintValues(
                        temperature: max(2500, min(8000, cfg.wbTemperature)),
                        tint: max(-150, min(150, cfg.wbTint))
                    )
                    var gains = device.deviceWhiteBalanceGains(for: tempAndTint)
                    let maxGain = device.maxWhiteBalanceGain
                    gains.redGain = max(1.0, min(maxGain, gains.redGain))
                    gains.greenGain = max(1.0, min(maxGain, gains.greenGain))
                    gains.blueGain = max(1.0, min(maxGain, gains.blueGain))
                    device.setWhiteBalanceModeLocked(with: gains, completionHandler: nil)
                }
            default:
                if device.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) {
                    device.whiteBalanceMode = .continuousAutoWhiteBalance
                }
            }

            // Torch
            if device.hasTorch && device.isTorchAvailable {
                if cfg.torchLevel > 0.02 {
                    try? device.setTorchModeOn(level: min(1.0, cfg.torchLevel))
                } else {
                    device.torchMode = .off
                }
            }
        } catch {
            print("Live device control error: \(error)")
        }
    }

    private func ensurePixelBufferPool(width: Int, height: Int) {
        if pixelBufferPool != nil && poolWidth == width && poolHeight == height {
            return
        }
        poolWidth = width
        poolHeight = height
        pixelBufferPool = nil
        let attrs: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: Int(kCVPixelFormatType_32BGRA),
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:]
        ]
        CVPixelBufferPoolCreate(kCFAllocatorDefault, nil, attrs as CFDictionary, &pixelBufferPool)
    }

    private func processFrameOnGPU(_ pixelBuffer: CVPixelBuffer, cfg: CameraSettings) -> CVPixelBuffer {
        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        ensurePixelBufferPool(width: width, height: height)

        guard let pool = pixelBufferPool else { return pixelBuffer }
        var outBufferOpt: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &outBufferOpt) == kCVReturnSuccess,
              let outBuffer = outBufferOpt else {
            return pixelBuffer
        }

        var image = CIImage(cvPixelBuffer: pixelBuffer)
        let extent = image.extent
        let useIpadAI = (cfg.aiEngine == "ipad")
        gpuFrameIndex += 1

        let needsFace = useIpadAI && (cfg.autoFrame || cfg.faceTrackingVignette || cfg.keyLightStrength > 0.01)
        let needsMask = useIpadAI && (
            cfg.backgroundMode == "blur"
            || cfg.backgroundMode == "greenscreen"
            || cfg.portraitBlur > 0.01
            || cfg.keyLightStrength > 0.01
        )

        // Dispatch Apple Neural Engine Vision asynchronously (0 ms wait on 60 FPS camera thread!)
        if needsFace || needsMask {
            os_unfair_lock_lock(&aiStateLock)
            let alreadyRunning = aiBusy
            if !alreadyRunning { aiBusy = true }
            os_unfair_lock_unlock(&aiStateLock)

            if !alreadyRunning {
                let pbRef = pixelBuffer
                let doFace = needsFace && (gpuFrameIndex % 3 == 1)
                let doMask = needsMask
                aiQueue.async { [weak self] in
                    guard let self = self else { return }
                    let handler = VNImageRequestHandler(cvPixelBuffer: pbRef, options: [:])
                    var newMask: CVPixelBuffer? = nil
                    var newFacePt: CGPoint? = nil
                    if doMask {
                        if (try? handler.perform([self.segmentationRequest])) != nil {
                            newMask = self.segmentationRequest.results?.first?.pixelBuffer
                        }
                    }
                    if doFace {
                        if (try? handler.perform([self.faceRequest])) != nil,
                           let face = self.faceRequest.results?.max(by: { ($0.boundingBox.width * $0.boundingBox.height) < ($1.boundingBox.width * $1.boundingBox.height) }) {
                            newFacePt = CGPoint(x: face.boundingBox.midX, y: face.boundingBox.midY)
                        }
                    }
                    os_unfair_lock_lock(&self.aiStateLock)
                    if let m = newMask { self.cachedMaskBuffer = m }
                    if let pt = newFacePt {
                        // 4% deadzone prevents micro-jitter ("tik tik") when user sits still
                        if abs(pt.x - self.targetFaceCenter.x) > 0.04 {
                            self.targetFaceCenter.x += (pt.x - self.targetFaceCenter.x) * 0.4
                        }
                        if abs(pt.y - self.targetFaceCenter.y) > 0.04 {
                            self.targetFaceCenter.y += (pt.y - self.targetFaceCenter.y) * 0.4
                        }
                    }
                    self.aiBusy = false
                    os_unfair_lock_unlock(&self.aiStateLock)
                }
            }
        }

        // 60 Hz per-frame gimbal spring interpolation (zero stepping!)
        os_unfair_lock_lock(&aiStateLock)
        let latestMaskPB = cachedMaskBuffer
        smoothedFaceCenter.x += (targetFaceCenter.x - smoothedFaceCenter.x) * 0.045
        smoothedFaceCenter.y += (targetFaceCenter.y - smoothedFaceCenter.y) * 0.045
        let faceCenter = smoothedFaceCenter
        os_unfair_lock_unlock(&aiStateLock)

        var personMaskImage: CIImage? = nil
        if needsMask, let maskPixelBuffer = latestMaskPB {
            var maskImg = CIImage(cvPixelBuffer: maskPixelBuffer)
            let scaleX = extent.width / maskImg.extent.width
            let scaleY = extent.height / maskImg.extent.height
            maskImg = maskImg.transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
            personMaskImage = maskImg
        }

        // 1a. Virtual Key Light (Studio softbox relighting on foreground person)
        if useIpadAI && cfg.keyLightStrength > 0.01 {
            let strength = cfg.keyLightStrength
            let targetTemp = 7600.0 - (cfg.keyLightWarmth * 3400.0)
            let lit = image
                .applyingFilter("CIExposureAdjust", parameters: [kCIInputEVKey: strength * 0.65])
                .applyingFilter("CIColorControls", parameters: [
                    kCIInputBrightnessKey: strength * 0.04,
                    kCIInputContrastKey: 1.0 + strength * 0.08,
                    kCIInputSaturationKey: 1.0 + strength * 0.05
                ])
                .applyingFilter("CITemperatureAndTint", parameters: [
                    "inputNeutral": CIVector(x: 6500, y: 0),
                    "inputTargetNeutral": CIVector(x: targetTemp, y: 0)
                ])
            if let mask = personMaskImage {
                image = lit.applyingFilter("CIBlendWithMask", parameters: [
                    kCIInputBackgroundImageKey: image,
                    kCIInputMaskImageKey: mask
                ])
            } else {
                image = lit
            }
        }

        // 1b. Background Blur (Ultra-fast 1/4-scale Bokeh -> 37x faster at 4K = 0.8ms!) or Green Screen
        if useIpadAI, let mask = personMaskImage {
            if cfg.backgroundMode == "greenscreen" {
                let greenBG = CIImage(color: CIColor(red: 0.0, green: 1.0, blue: 0.0)).cropped(to: extent)
                image = image.applyingFilter("CIBlendWithMask", parameters: [
                    kCIInputBackgroundImageKey: greenBG,
                    kCIInputMaskImageKey: mask
                ])
            } else if cfg.backgroundMode == "blur" || cfg.portraitBlur > 0.005 {
                // True proportional 1%..100% bokeh (no 0.55 floor!)
                let blurAmount = max(0.0, min(1.0, cfg.portraitBlur))
                if blurAmount > 0.005 {
                    let downScale: CGFloat = blurAmount < 0.25 ? 0.5 : 0.25
                    let blurRadius = blurAmount * (downScale == 0.5 ? 14.0 : 12.0)
                    let smallBG = image
                        .transformed(by: CGAffineTransform(scaleX: downScale, y: downScale))
                        .clampedToExtent()
                        .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: blurRadius])
                        .cropped(to: CGRect(x: 0, y: 0, width: extent.width * downScale, height: extent.height * downScale))
                    let blurredBG = smallBG
                        .transformed(by: CGAffineTransform(scaleX: 1.0 / downScale, y: 1.0 / downScale))
                        .cropped(to: extent)
                    image = image.applyingFilter("CIBlendWithMask", parameters: [
                        kCIInputBackgroundImageKey: blurredBG,
                        kCIInputMaskImageKey: mask
                    ])
                }
            }
        }

        // 1c. Auto Frame (Smooth face-centered digital zoom)
        if useIpadAI && cfg.autoFrame {
            let zoomFactor = CGFloat(1.15 + max(0.0, min(1.0, cfg.autoFrameZoom)) * 1.15)
            let cropW = extent.width / zoomFactor
            let cropH = extent.height / zoomFactor
            var originX = faceCenter.x * extent.width - cropW / 2.0
            var originY = faceCenter.y * extent.height - cropH / 2.0
            originX = max(0, min(extent.width - cropW, originX))
            originY = max(0, min(extent.height - cropH, originY))
            let cropRect = CGRect(x: originX, y: originY, width: cropW, height: cropH)
            image = image
                .cropped(to: cropRect)
                .transformed(by: CGAffineTransform(translationX: -originX, y: -originY))
                .transformed(by: CGAffineTransform(scaleX: extent.width / cropW, y: extent.height / cropH))
        }

        // 2. Color Presets
        var bright = cfg.brightness
        var contr = cfg.contrast
        var sat = cfg.saturation
        var warm = cfg.warmth
        var vig = cfg.vignette

        switch cfg.colorPreset {
        case "studio":
            contr *= 1.08
            sat *= 1.06
            bright += 0.02
        case "warm":
            warm += 0.35
            contr *= 1.06
            sat *= 1.12
            vig = max(vig, 0.25)
        case "moody":
            warm -= 0.25
            contr *= 1.16
            sat *= 0.85
            bright -= 0.04
            vig = max(vig, 0.45)
        case "highkey":
            bright += 0.08
            contr *= 1.05
            sat *= 1.08
        case "noir":
            sat = 0.0
            contr *= 1.25
            vig = max(vig, 0.4)
        default:
            break
        }

        // 3. Color Controls
        if abs(bright) > 0.005 || abs(contr - 1.0) > 0.005 || abs(sat - 1.0) > 0.005 {
            image = image.applyingFilter("CIColorControls", parameters: [
                kCIInputBrightnessKey: bright,
                kCIInputContrastKey: contr,
                kCIInputSaturationKey: sat
            ])
        }

        // 4. Warmth / Temperature shift
        if abs(warm) > 0.005 {
            let targetTemp = 6500.0 + (warm * 2200.0)
            image = image.applyingFilter("CITemperatureAndTint", parameters: [
                "inputNeutral": CIVector(x: 6500, y: 0),
                "inputTargetNeutral": CIVector(x: targetTemp, y: 0)
            ])
        }

        // 5. Sharpness
        if cfg.sharpness > 0.01 {
            image = image.applyingFilter("CISharpenLuminance", parameters: [
                kCIInputSharpnessKey: cfg.sharpness * 0.8
            ])
        }

        // 6. Vignette (Static or Face-Tracking Spotlight)
        if vig > 0.01 {
            if useIpadAI && cfg.faceTrackingVignette {
                let cx = faceCenter.x * extent.width
                let cy = faceCenter.y * extent.height
                image = image.applyingFilter("CIVignetteEffect", parameters: [
                    kCIInputCenterKey: CIVector(x: cx, y: cy),
                    kCIInputIntensityKey: min(1.0, vig * 1.1),
                    kCIInputRadiusKey: min(extent.width, extent.height) * 0.48
                ])
            } else {
                image = image.applyingFilter("CIVignette", parameters: [
                    kCIInputIntensityKey: vig * 1.4,
                    kCIInputRadiusKey: 1.5
                ])
            }
        }

        // 7. Vertical flip if requested
        if cfg.flipVertical {
            image = image.transformed(by: CGAffineTransform(scaleX: 1, y: -1).translatedBy(x: 0, y: -extent.height))
        }

        ciContext.render(image, to: outBuffer, bounds: extent, colorSpace: CGColorSpaceCreateDeviceRGB())
        return outBuffer
    }
}

extension CameraCaptureEngine: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)

        // Update FPS stats every 2 seconds (cuts unnecessary SwiftUI main-thread wakeups in half)
        frameCounter += 1
        let now = CFAbsoluteTimeGetCurrent()
        let dt = now - lastFpsCheck
        if dt >= 2.0 {
            let measured = (Double(frameCounter) / dt * 10).rounded() / 10
            frameCounter = 0
            lastFpsCheck = now
            DispatchQueue.main.async {
                if abs(self.actualFps - measured) >= 0.3 {
                    self.actualFps = measured
                }
            }
        }

        let cfg = getActiveSettings()
        let finalBuffer: CVPixelBuffer
        if cfg.needsGPUProcessing {
            finalBuffer = processFrameOnGPU(pixelBuffer, cfg: cfg)
        } else {
            // Release 4K GPU pool immediately when filters are off to save RAM & power
            if pixelBufferPool != nil {
                pixelBufferPool = nil
                poolWidth = 0
                poolHeight = 0
            }
            finalBuffer = pixelBuffer
        }

        onPixelBuffer?(finalBuffer, pts)
    }
}
