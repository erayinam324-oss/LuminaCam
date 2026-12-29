import Foundation

struct LensInfo: Codable, Identifiable, Equatable {
    let id: String
    let name: String
    let position: String // "front" or "back"
    let deviceType: String
}

struct CameraCapabilities: Codable, Equatable {
    var lenses: [LensInfo] = []
    var minISO: Float = 50
    var maxISO: Float = 1600
    var minExposureDurationSec: Double = 1.0 / 1000.0
    var maxExposureDurationSec: Double = 1.0 / 15.0
    var minExposureBias: Float = -2.0
    var maxExposureBias: Float = 2.0
    var maxZoomFactor: Double = 5.0
    var supportsFocusLock: Bool = true
    var supportsCenterStage: Bool = false
    var supportsTorch: Bool = false
}

struct CameraSettings: Codable, Equatable {
    // Format & Transport (Default: 4K 60 FPS @ 50 Mbps = 50000 kbps!)
    var lensId: String = ""
    var codec: String = "hevc"       // "hevc" (H.265) or "h264"
    var resolution: String = "4k"    // "720p", "1080p", "4k"
    var fps: Int = 60                // 30, 60
    var bitrateMbps: Double = 50.0   // 4.0 - 150.0 (50 Mbps = 50000 kbps standard!)

    // Framing
    var zoom: Double = 1.0
    var mirror: Bool = false
    var flipVertical: Bool = false
    var rotation: Int = 0            // 0, 90, 180, 270
    var stabilization: String = "off" // "off", "standard", "cinematic"
    var centerStage: Bool = false

    // Exposure
    var exposureMode: String = "auto" // "auto", "locked", "manual"
    var iso: Float = 200
    var shutterSpeedDenom: Double = 60.0 // e.g. 60 means 1/60s
    var exposureBias: Float = 0.0

    // Focus
    var focusMode: String = "auto" // "auto", "locked", "manual"
    var focusPosition: Float = 0.5 // 0.0 .. 1.0

    // White Balance
    var whiteBalanceMode: String = "auto" // "auto", "locked", "manual"
    var wbTemperature: Float = 5200       // 2500 .. 8000 K
    var wbTint: Float = 0                 // -150 .. 150

    // Portrait & Broadcast AI + Color Grading (Metal GPU / Apple Neural Engine)
    var aiEngine: String = "ipad"          // "ipad" (Apple Neural Engine) or "pc" (AMD RX 9060 XT DirectML)
    var backgroundMode: String = "off"     // "off", "blur", "greenscreen", "image"
    var portraitBlur: Double = 0.0         // 0.0 (off) .. 1.0 (strong bokeh)
    var keyLightStrength: Double = 0.0     // 0.0 .. 1.0 (Virtual Key Light)
    var keyLightWarmth: Double = 0.45      // 0.0 (cool) .. 1.0 (warm)
    var autoFrame: Bool = false            // Face-tracking Auto Frame (works on Back 4K!)
    var autoFrameZoom: Double = 0.35       // 0.0 .. 1.0
    var faceTrackingVignette: Bool = false // Spotlight follows face

    var brightness: Double = 0.0           // -0.5 .. 0.5
    var contrast: Double = 1.0             // 0.5 .. 1.8
    var saturation: Double = 1.0           // 0.0 .. 2.0
    var sharpness: Double = 0.0            // 0.0 .. 2.0
    var warmth: Double = 0.0               // -1.0 .. 1.0
    var vignette: Double = 0.0             // 0.0 .. 1.0
    var colorPreset: String = "natural"    // natural, studio, warm, moody, highkey, noir

    // Hardware extras & Power
    var torchLevel: Float = 0.0            // 0.0 .. 1.0
    var stealthMode: Bool = false          // Turns off preview + dims screen to 0%
    var showGrid: Bool = false

    var needsGPUProcessing: Bool {
        let ipadAI = (aiEngine == "ipad") && (
            portraitBlur > 0.01
            || backgroundMode == "blur"
            || backgroundMode == "greenscreen"
            || keyLightStrength > 0.01
            || autoFrame
            || faceTrackingVignette
        )
        return ipadAI
            || abs(brightness) > 0.005
            || abs(contrast - 1.0) > 0.005
            || abs(saturation - 1.0) > 0.005
            || sharpness > 0.01
            || abs(warmth) > 0.005
            || vignette > 0.01
            || colorPreset != "natural"
            || flipVertical
    }
}

struct TelemetryPayload: Codable {
    var type: String = "telemetry"
    var deviceName: String
    var model: String
    var batteryLevel: Int          // 0..100
    var batteryState: String       // charging, full, unplugged, unknown
    var thermalState: String       // nominal, fair, serious, critical
    var actualFps: Double
    var bitrateMbps: Double
    var width: Int
    var height: Int
    var videoClients: Int
    var stealthMode: Bool
    var settings: CameraSettings
    var capabilities: CameraCapabilities
}

struct ControlCommand: Codable {
    var action: String // "set_settings", "request_keyframe", "reset", "get_state"
    var settings: CameraSettings?
}

enum StreamFrameHeader {
    static let magic: [UInt8] = [0x4C, 0x43, 0x41, 0x4D] // "LCAM"
    static let typeH264: UInt8 = 0x01
    static let typeHeartbeat: UInt8 = 0x02
    static let typeHEVC: UInt8 = 0x03

    static func pack(type: UInt8, isKeyframe: Bool, payload: Data) -> Data {
        var header = Data(capacity: 12 + payload.count)
        header.append(contentsOf: magic)
        header.append(type)
        header.append(isKeyframe ? 0x01 : 0x00)
        header.append(0x00)
        header.append(0x00)
        var lengthBE = UInt32(payload.count).bigEndian
        withUnsafeBytes(of: &lengthBE) { header.append(contentsOf: $0) }
        header.append(payload)
        return header
    }
}
