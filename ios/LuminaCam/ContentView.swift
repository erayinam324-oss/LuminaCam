import SwiftUI
import AVFoundation
import Combine
import UIKit

final class StudioController: ObservableObject {
    let camera = CameraCaptureEngine()
    let encoder = HardwareEncoder()
    let server = StreamServer()
    let webRTC = WebRTCServer()

    @Published var batteryLevel: Int = 100
    @Published var batteryStateText: String = "Bilinmiyor"
    @Published var thermalStateText: String = "Normal"
    @Published var stealthMode: Bool = false

    private var telemetryTimer: Timer?
    private var savedBrightness: CGFloat = 0.5
    private var cancellables = Set<AnyCancellable>()

    init() {
        UIDevice.current.isBatteryMonitoringEnabled = true
        UIApplication.shared.isIdleTimerDisabled = true

        camera.objectWillChange
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in self?.objectWillChange.send() }
            .store(in: &cancellables)

        server.objectWillChange
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in self?.objectWillChange.send() }
            .store(in: &cancellables)

        webRTC.objectWillChange
            .receive(on: DispatchQueue.main)
            .sink { [weak self] _ in self?.objectWillChange.send() }
            .store(in: &cancellables)

        camera.onFormatChanged = { [weak self] w, h, fps, bitrate, codec in
            self?.encoder.configure(width: w, height: h, fps: fps, bitrateMbps: bitrate, codec: codec)
            self?.webRTC.configure(fps: fps, bitrateMbps: bitrate)
        }

        camera.onPixelBuffer = { [weak self] pb, pts in
            guard let self = self else { return }
            // Encode when TCP Studio/OBS client OR Direct UDP 4K60 HEVC push is active!
            if self.server.videoClientCount > 0 || self.server.udpStreamingActive {
                self.encoder.encode(pixelBuffer: pb, presentationTimeStamp: pts)
            }
            if self.webRTC.hasActivePeers {
                self.webRTC.pushFrame(pixelBuffer: pb, presentationTimeStamp: pts)
            }
        }

        encoder.onEncodedPacket = { [weak self] packet, isKeyframe in
            self?.server.broadcastPreframedPacket(packet, isKeyframe: isKeyframe)
        }

        server.onRequestKeyframe = { [weak self] in
            self?.encoder.requestKeyframe()
        }

        server.onClientConnected = { [weak self] in
            self?.encoder.requestKeyframe()
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.15) {
                self?.pushTelemetry()
            }
        }

        server.onControlCommand = { [weak self] cmd in
            DispatchQueue.main.async {
                self?.handleControlCommand(cmd)
            }
        }

        webRTC.onGetStateJSON = { [weak self] in
            guard let self = self else { return nil }
            let payload = self.buildTelemetryPayload()
            return try? JSONEncoder().encode(payload)
        }

        webRTC.onApplySettingsJSON = { [weak self] data in
            guard let self = self,
                  let decoded = try? JSONDecoder().decode(CameraSettings.self, from: data) else { return }
            DispatchQueue.main.async {
                if decoded.stealthMode != self.stealthMode {
                    self.setStealthMode(decoded.stealthMode)
                }
                self.applyAndSaveSettings(decoded)
            }
        }

        webRTC.onResetSettings = { [weak self] in
            DispatchQueue.main.async {
                self?.resetToDefaults()
            }
        }

        // Restore saved v1.8 user settings if available (otherwise standard 4K 60 FPS @ 50 Mbps!)
        if let saved = UserDefaults.standard.data(forKey: "com.luminacam.settings.v18"),
           let decoded = try? JSONDecoder().decode(CameraSettings.self, from: saved) {
            camera.applySettings(decoded)
        }
    }

    func applyAndSaveSettings(_ s: CameraSettings) {
        camera.applySettings(s)
        if let data = try? JSONEncoder().encode(s) {
            UserDefaults.standard.set(data, forKey: "com.luminacam.settings.v18")
        }
        pushTelemetry()
    }

    func resetToDefaults() {
        var fresh = CameraSettings()
        fresh.lensId = camera.capabilities.lenses.first(where: { $0.position == "back" })?.id
            ?? camera.capabilities.lenses.first?.id ?? ""
        setStealthMode(false)
        applyAndSaveSettings(fresh)
    }

    func start() {
        camera.checkPermissionsAndStart()
        server.start()
        webRTC.start()
        startTelemetryTimer()
    }

    func stop() {
        telemetryTimer?.invalidate()
        setStealthMode(false)
        camera.stopSession()
        encoder.stop()
        server.stop()
        webRTC.stop()
    }

    func setStealthMode(_ enabled: Bool) {
        if enabled == stealthMode { return }
        stealthMode = enabled
        var s = camera.settings
        s.stealthMode = enabled
        camera.applySettings(s)

        if enabled {
            savedBrightness = max(0.2, UIScreen.main.brightness)
            UIScreen.main.brightness = 0.0
        } else {
            UIScreen.main.brightness = savedBrightness
        }
        pushTelemetry()
    }

    private func handleControlCommand(_ cmd: ControlCommand) {
        switch cmd.action {
        case "set_settings":
            if let s = cmd.settings {
                if s.stealthMode != stealthMode {
                    setStealthMode(s.stealthMode)
                }
                applyAndSaveSettings(s)
            }
        case "request_keyframe":
            encoder.requestKeyframe()
        case "reset":
            resetToDefaults()
        case "get_state":
            pushTelemetry()
        default:
            break
        }
    }

    private func startTelemetryTimer() {
        telemetryTimer?.invalidate()
        // 2-second telemetry interval halves Wi-Fi control wakeups and SwiftUI redraws (setting changes still push instantly)
        telemetryTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) { [weak self] _ in
            self?.pushTelemetry()
        }
    }

    func buildTelemetryPayload() -> TelemetryPayload {
        let rawBat = UIDevice.current.batteryLevel
        let batPct = rawBat >= 0 ? Int(round(rawBat * 100)) : 100
        let batState: String
        switch UIDevice.current.batteryState {
        case .charging: batState = "charging"
        case .full: batState = "full"
        case .unplugged: batState = "unplugged"
        default: batState = "unknown"
        }

        let thermal: String
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: thermal = "nominal"
        case .fair: thermal = "fair"
        case .serious: thermal = "serious"
        case .critical: thermal = "critical"
        @unknown default: thermal = "nominal"
        }

        return TelemetryPayload(
            deviceName: UIDevice.current.name,
            model: UIDevice.current.model,
            batteryLevel: batPct,
            batteryState: batState,
            thermalState: thermal,
            actualFps: (camera.actualFps * 10).rounded() / 10,
            bitrateMbps: camera.settings.bitrateMbps,
            width: camera.currentWidth,
            height: camera.currentHeight,
            videoClients: server.videoClientCount + webRTC.activePeerCount,
            stealthMode: stealthMode,
            settings: camera.settings,
            capabilities: camera.capabilities
        )
    }

    func pushTelemetry() {
        let payload = buildTelemetryPayload()
        let thermalTR: String
        switch payload.thermalState {
        case "fair": thermalTR = "Ilık"
        case "serious": thermalTR = "Sıcak"
        case "critical": thermalTR = "Kritik"
        default: thermalTR = "Normal"
        }
        let newBatText = payload.batteryState == "charging" ? "Şarjda" : (payload.batteryState == "full" ? "Dolu" : "Pilde")
        if batteryLevel != payload.batteryLevel { batteryLevel = payload.batteryLevel }
        if batteryStateText != newBatText { batteryStateText = newBatText }
        if thermalStateText != thermalTR { thermalStateText = thermalTR }
        server.broadcastTelemetry(payload)
    }
}

struct CameraPreviewView: UIViewRepresentable {
    let session: AVCaptureSession
    let paused: Bool

    final class PreviewUIView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var videoPreviewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewUIView {
        let view = PreviewUIView()
        view.backgroundColor = .black
        view.videoPreviewLayer.videoGravity = .resizeAspect
        view.videoPreviewLayer.session = paused ? nil : session
        return view
    }

    func updateUIView(_ uiView: PreviewUIView, context: Context) {
        // Detaching preview layer session in stealth mode saves significant GPU/battery!
        if paused {
            if uiView.videoPreviewLayer.session != nil {
                uiView.videoPreviewLayer.session = nil
            }
        } else {
            if uiView.videoPreviewLayer.session !== session {
                uiView.videoPreviewLayer.session = session
            }
            if let conn = uiView.videoPreviewLayer.connection, conn.isVideoOrientationSupported {
                switch UIDevice.current.orientation {
                case .portrait: conn.videoOrientation = .portrait
                case .portraitUpsideDown: conn.videoOrientation = .portraitUpsideDown
                case .landscapeLeft: conn.videoOrientation = .landscapeRight
                case .landscapeRight: conn.videoOrientation = .landscapeLeft
                default: break
                }
            }
        }
    }
}

struct GridOverlayView: View {
    var body: some View {
        GeometryReader { geo in
            Path { path in
                let w = geo.size.width
                let h = geo.size.height
                path.move(to: CGPoint(x: w / 3, y: 0)); path.addLine(to: CGPoint(x: w / 3, y: h))
                path.move(to: CGPoint(x: 2 * w / 3, y: 0)); path.addLine(to: CGPoint(x: 2 * w / 3, y: h))
                path.move(to: CGPoint(x: 0, y: h / 3)); path.addLine(to: CGPoint(x: w, y: h / 3))
                path.move(to: CGPoint(x: 0, y: 2 * h / 3)); path.addLine(to: CGPoint(x: w, y: 2 * h / 3))
            }
            .stroke(Color.white.opacity(0.28), lineWidth: 1)
        }
        .allowsHitTesting(false)
    }
}

struct ContentView: View {
    @StateObject private var studio = StudioController()
    @StateObject private var cameraProxy = CameraObservableWrapper()
    @State private var showQuickControls = false

    var body: some View {
        ZStack {
            Color.black.ignoresSafeArea()

            // Live viewfinder (detached automatically in stealth mode)
            CameraPreviewView(session: studio.camera.session, paused: studio.stealthMode)
                .ignoresSafeArea()

            if studio.camera.settings.showGrid && !studio.stealthMode {
                GridOverlayView().ignoresSafeArea()
            }

            if studio.stealthMode {
                // Pitch-black low-power overlay
                Color.black.ignoresSafeArea()
                VStack(spacing: 12) {
                    Text("LUMINACAM • GÜÇ TASARRUFU AKTİF")
                        .font(.system(size: 12, weight: .semibold, design: .monospaced))
                        .foregroundColor(.white.opacity(0.22))
                    Text("\(studio.camera.currentWidth)x\(studio.camera.currentHeight) • \(Int(studio.camera.actualFps)) FPS • Pil %\(studio.batteryLevel)")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(.white.opacity(0.16))
                    Text("Uyandırmak için çift dokunun")
                        .font(.system(size: 11))
                        .foregroundColor(.white.opacity(0.14))
                }
                .contentShape(Rectangle())
                .onTapGesture(count: 2) {
                    studio.setStealthMode(false)
                }
            } else {
                // Active Pro HUD
                VStack {
                    topHUD
                    Spacer()
                    if let err = studio.camera.errorMessage {
                        Text(err)
                            .font(.footnote)
                            .foregroundColor(.white)
                            .padding(.horizontal, 14)
                            .padding(.vertical, 8)
                            .background(Color.red.opacity(0.85))
                            .cornerRadius(10)
                    }
                    bottomControls
                }
                .padding(18)
            }
        }
        .statusBar(hidden: true)
        .onAppear {
            studio.start()
        }
        .onDisappear {
            studio.stop()
        }
        .sheet(isPresented: $showQuickControls) {
            OnDeviceSettingsSheet(studio: studio)
        }
    }

    private var topHUD: some View {
        let totalClients = studio.server.videoClientCount + studio.webRTC.activePeerCount
        let udpOn = studio.server.udpEnabled
        return HStack(spacing: 10) {
            // Connection status badge
            HStack(spacing: 7) {
                Circle()
                    .fill((totalClients > 0 || udpOn) ? Color.green : Color.orange)
                    .frame(width: 9, height: 9)
                Text(udpOn ? "UDP 4K60 HEVC" : (studio.webRTC.activePeerCount > 0 ? "WEBRTC CANLI" : (studio.server.videoClientCount > 0 ? "CANLI AKTARIM" : "BAĞLANTI BEKLENİYOR")))
                    .font(.system(size: 12, weight: .bold, design: .monospaced))
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(.ultraThinMaterial)
            .cornerRadius(20)

            // Video format pill
            Text("\(studio.camera.currentWidth)×\(studio.camera.currentHeight) • \(Int(round(studio.camera.actualFps))) FPS • \(Int(studio.camera.settings.bitrateMbps)) Mbps")
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(.ultraThinMaterial)
                .cornerRadius(20)

            Spacer()

            // OBS Direct UDP / WebRTC pill
            Button(action: { studio.server.refreshIP() }) {
                HStack(spacing: 6) {
                    Image(systemName: "wifi")
                    Text(udpOn ? "OBS UDP → \(studio.server.udpTargetHost):47474" : "OBS: http://\(studio.server.localIPAddress):47473")
                        .font(.system(size: 12, weight: .medium, design: .monospaced))
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(.ultraThinMaterial)
                .cornerRadius(20)
            }
            .foregroundColor(.white)

            // Battery & Thermal pill
            HStack(spacing: 8) {
                Image(systemName: studio.batteryStateText == "Şarjda" ? "battery.100.bolt" : "battery.75")
                Text("%\(studio.batteryLevel)")
                Text("•")
                Text(studio.thermalStateText)
            }
            .font(.system(size: 12, weight: .semibold, design: .monospaced))
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(.ultraThinMaterial)
            .cornerRadius(20)
        }
        .foregroundColor(.white)
    }

    private var bottomControls: some View {
        HStack(spacing: 12) {
            // Switch lens quickly
            Button(action: cycleLens) {
                Label(currentLensName, systemImage: "camera.rotate")
                    .font(.system(size: 13, weight: .semibold))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(.ultraThinMaterial)
                    .cornerRadius(14)
            }

            // Resolution toggle
            Button(action: cycleResolution) {
                Label(studio.camera.settings.resolution.uppercased(), systemImage: "sparkles.tv")
                    .font(.system(size: 13, weight: .semibold))
                    .padding(.horizontal, 14)
                    .padding(.vertical, 10)
                    .background(.ultraThinMaterial)
                    .cornerRadius(14)
            }

            // Grid toggle
            Button(action: {
                var s = studio.camera.settings
                s.showGrid.toggle()
                studio.camera.applySettings(s)
            }) {
                Image(systemName: "grid")
                    .font(.system(size: 15, weight: .semibold))
                    .padding(11)
                    .background(studio.camera.settings.showGrid ? Color.blue.opacity(0.7) : Color.white.opacity(0.15))
                    .cornerRadius(14)
            }

            // Mirror toggle
            Button(action: {
                var s = studio.camera.settings
                s.mirror.toggle()
                studio.camera.applySettings(s)
            }) {
                Image(systemName: "arrow.left.and.right.righttriangle.left.righttriangle.right")
                    .font(.system(size: 15, weight: .semibold))
                    .padding(11)
                    .background(studio.camera.settings.mirror ? Color.blue.opacity(0.7) : Color.white.opacity(0.15))
                    .cornerRadius(14)
            }

            Spacer()

            // Stealth / Screen-off low-power mode
            Button(action: { studio.setStealthMode(true) }) {
                Label("Ekranı Karart (Pil)", systemImage: "moon.fill")
                    .font(.system(size: 13, weight: .semibold))
                    .padding(.horizontal, 16)
                    .padding(.vertical, 10)
                    .background(Color.indigo.opacity(0.85))
                    .cornerRadius(14)
            }

            // Full settings button
            Button(action: { showQuickControls = true }) {
                Label("Ayarlar", systemImage: "slider.horizontal.3")
                    .font(.system(size: 13, weight: .semibold))
                    .padding(.horizontal, 16)
                    .padding(.vertical, 10)
                    .background(Color.white.opacity(0.2))
                    .cornerRadius(14)
            }
        }
        .foregroundColor(.white)
    }

    private var currentLensName: String {
        studio.camera.capabilities.lenses.first(where: { $0.id == studio.camera.settings.lensId })?.name ?? "Lens"
    }

    private func cycleLens() {
        let lenses = studio.camera.capabilities.lenses
        guard !lenses.isEmpty else { return }
        let idx = lenses.firstIndex(where: { $0.id == studio.camera.settings.lensId }) ?? 0
        let next = lenses[(idx + 1) % lenses.count]
        var s = studio.camera.settings
        s.lensId = next.id
        studio.camera.applySettings(s)
        studio.pushTelemetry()
    }

    private func cycleResolution() {
        let order = ["1080p", "4k", "720p"]
        let idx = order.firstIndex(of: studio.camera.settings.resolution) ?? 0
        var s = studio.camera.settings
        s.resolution = order[(idx + 1) % order.count]
        if s.resolution == "4k" && s.bitrateMbps < 35 {
            s.bitrateMbps = 45
        }
        studio.camera.applySettings(s)
        studio.pushTelemetry()
    }
}

final class CameraObservableWrapper: ObservableObject {}

struct OnDeviceSettingsSheet: View {
    @ObservedObject var studio: StudioController
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationView {
            Form {
                Section(header: Text("Direkt OBS UDP MPEG-TS (4K 60 FPS HEVC • Sıfır PC Programı)")) {
                    Toggle("Doğrudan UDP Yayını (Port 47474)", isOn: Binding(
                        get: { studio.server.udpEnabled },
                        set: { studio.server.configureUDP(enabled: $0, host: studio.server.udpTargetHost) }
                    ))
                    HStack {
                        Text("PC IP Adresi")
                        Spacer()
                        TextField("192.168.1.2", text: Binding(
                            get: { studio.server.udpTargetHost },
                            set: { studio.server.configureUDP(enabled: studio.server.udpEnabled, host: $0) }
                        ))
                        .multilineTextAlignment(.trailing)
                        .keyboardType(.numbersAndPunctuation)
                        .font(.system(.body, design: .monospaced))
                    }
                    Text("OBS Medya Kaynağı Girdi: udp://@:47474?fifo_size=5000000&overrun_nonfatal=1  |  Biçim: mpegts  |  Arabellek: 0 MB")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                }

                Section(header: Text("Kamera & Yayın Kalitesi")) {
                    Picker("Kamera Lensi", selection: binding(\.lensId)) {
                        ForEach(studio.camera.capabilities.lenses) { lens in
                            Text(lens.name).tag(lens.id)
                        }
                    }
                    Picker("Çözünürlük", selection: binding(\.resolution)) {
                        Text("4K Ultra HD (3840×2160)").tag("4k")
                        Text("1080p Full HD").tag("1080p")
                        Text("720p HD").tag("720p")
                    }
                    Picker("Kare Hızı (FPS)", selection: binding(\.fps)) {
                        Text("60 FPS").tag(60)
                        Text("30 FPS").tag(30)
                    }
                    VStack(alignment: .leading) {
                        Text("Bitrate: \(Int(studio.camera.settings.bitrateMbps)) Mbps (\(Int(studio.camera.settings.bitrateMbps * 1000)) kbps)")
                        Slider(value: binding(\.bitrateMbps), in: 4...150, step: 2)
                    }
                    Picker("Kodek", selection: binding(\.codec)) {
                        Text("HEVC (H.265 — 4K60 Önerilen)").tag("hevc")
                        Text("H.264").tag("h264")
                    }
                }

                Section(header: Text("Kadraj & Sabitleme")) {
                    VStack(alignment: .leading) {
                        Text(String(format: "Dijital Zoom: %.1fx", studio.camera.settings.zoom))
                        Slider(value: binding(\.zoom), in: 1.0...max(1.5, studio.camera.capabilities.maxZoomFactor), step: 0.1)
                    }
                    Toggle("Yatay Ayna", isOn: binding(\.mirror))
                    Toggle("Dikey Çevir", isOn: binding(\.flipVertical))
                    Picker("Döndürme", selection: binding(\.rotation)) {
                        Text("0°").tag(0)
                        Text("90°").tag(90)
                        Text("180°").tag(180)
                        Text("270°").tag(270)
                    }
                    Picker("Sabitleme", selection: binding(\.stabilization)) {
                        Text("Kapalı (0 Gecikme)").tag("off")
                        Text("Standart").tag("standard")
                        Text("Sinematik").tag("cinematic")
                    }
                    Toggle("Kılavuz Izgarası", isOn: binding(\.showGrid))
                    if studio.camera.capabilities.supportsCenterStage {
                        Toggle("Center Stage", isOn: binding(\.centerStage))
                    }
                }

                Section(header: Text("Pro Pozlama, Odak & Beyaz Dengesi")) {
                    Picker("Pozlama Modu", selection: binding(\.exposureMode)) {
                        Text("Otomatik").tag("auto")
                        Text("Kilitli").tag("locked")
                        Text("Manuel").tag("manual")
                    }
                    VStack(alignment: .leading) {
                        Text(String(format: "Pozlama Telafisi (EV): %+.1f", studio.camera.settings.exposureBias))
                        Slider(value: binding(\.exposureBias), in: -2.0...2.0, step: 0.1)
                    }
                    if studio.camera.settings.exposureMode == "manual" {
                        VStack(alignment: .leading) {
                            Text("Manuel ISO: \(Int(studio.camera.settings.iso))")
                            Slider(value: binding(\.iso), in: studio.camera.capabilities.minISO...max(studio.camera.capabilities.minISO + 50, studio.camera.capabilities.maxISO), step: 10)
                        }
                        VStack(alignment: .leading) {
                            Text("Enstantane: 1/\(Int(studio.camera.settings.shutterSpeedDenom)) sn")
                            Slider(value: binding(\.shutterSpeedDenom), in: 24...500, step: 2)
                        }
                    }

                    Picker("Odak Modu", selection: binding(\.focusMode)) {
                        Text("Otomatik").tag("auto")
                        Text("Kilitli").tag("locked")
                        Text("Manuel").tag("manual")
                    }
                    if studio.camera.settings.focusMode == "manual" {
                        VStack(alignment: .leading) {
                            Text(String(format: "Manuel Odak: %.2f", studio.camera.settings.focusPosition))
                            Slider(value: binding(\.focusPosition), in: 0.0...1.0, step: 0.01)
                        }
                    }

                    Picker("Beyaz Dengesi", selection: binding(\.whiteBalanceMode)) {
                        Text("Otomatik").tag("auto")
                        Text("Kilitli").tag("locked")
                        Text("Manuel").tag("manual")
                    }
                    if studio.camera.settings.whiteBalanceMode == "manual" {
                        VStack(alignment: .leading) {
                            Text("Renk Sıcaklığı: \(Int(studio.camera.settings.wbTemperature)) K")
                            Slider(value: binding(\.wbTemperature), in: 2500...8000, step: 100)
                        }
                        VStack(alignment: .leading) {
                            Text("Ton (Tint): \(Int(studio.camera.settings.wbTint))")
                            Slider(value: binding(\.wbTint), in: -150...150, step: 5)
                        }
                    }
                }

                Section(header: Text("Apple Neural Engine AI (iPad Çipinde • %0 PC Yükü)")) {
                    Picker("Arka Plan Modu", selection: aiBinding(\.backgroundMode)) {
                        Text("Kapalı").tag("off")
                        Text("Bulanık (Bokeh)").tag("blur")
                        Text("Yeşil Perde").tag("greenscreen")
                    }
                    VStack(alignment: .leading) {
                        Text("Bokeh Şiddeti: %\(Int(studio.camera.settings.portraitBlur * 100))")
                        Slider(value: Binding(
                            get: { studio.camera.settings.portraitBlur },
                            set: { val in
                                var s = studio.camera.settings
                                s.aiEngine = "ipad"
                                s.portraitBlur = val
                                s.backgroundMode = val > 0.005 ? "blur" : "off"
                                studio.applyAndSaveSettings(s)
                            }
                        ), in: 0...1, step: 0.01)
                    }
                    VStack(alignment: .leading) {
                        Text("Sanal Stüdyo Işığı: %\(Int(studio.camera.settings.keyLightStrength * 100))")
                        Slider(value: aiBinding(\.keyLightStrength), in: 0...1, step: 0.02)
                    }
                    if studio.camera.settings.keyLightStrength > 0.01 {
                        VStack(alignment: .leading) {
                            Text("Işık Sıcaklığı: %\(Int(studio.camera.settings.keyLightWarmth * 100))")
                            Slider(value: aiBinding(\.keyLightWarmth), in: 0...1, step: 0.02)
                        }
                    }
                    Toggle("Auto Frame (Yüz Takibi)", isOn: aiBinding(\.autoFrame))
                    if studio.camera.settings.autoFrame {
                        VStack(alignment: .leading) {
                            Text("Auto Frame Yakınlaştırma: %\(Int(studio.camera.settings.autoFrameZoom * 100))")
                            Slider(value: aiBinding(\.autoFrameZoom), in: 0...1, step: 0.02)
                        }
                    }
                    Toggle("Yüz Takipli Vinyet", isOn: aiBinding(\.faceTrackingVignette))
                }

                Section(header: Text("Renk Profilleri & Görüntü Ayarı")) {
                    Picker("Renk Profili", selection: binding(\.colorPreset)) {
                        Text("Doğal (En Hızlı)").tag("natural")
                        Text("Stüdyo Net").tag("studio")
                        Text("Sıcak Sinema").tag("warm")
                        Text("Moody").tag("moody")
                        Text("Aydınlık").tag("highkey")
                        Text("Siyah-Beyaz").tag("noir")
                    }
                    VStack(alignment: .leading) {
                        Text(String(format: "Parlaklık: %+.2f", studio.camera.settings.brightness))
                        Slider(value: binding(\.brightness), in: -0.4...0.4, step: 0.02)
                    }
                    VStack(alignment: .leading) {
                        Text(String(format: "Kontrast: %.2f", studio.camera.settings.contrast))
                        Slider(value: binding(\.contrast), in: 0.5...1.8, step: 0.02)
                    }
                    VStack(alignment: .leading) {
                        Text(String(format: "Doygunluk: %.2f", studio.camera.settings.saturation))
                        Slider(value: binding(\.saturation), in: 0.0...2.0, step: 0.02)
                    }
                    VStack(alignment: .leading) {
                        Text(String(format: "Metal Keskinlik: %.2f", studio.camera.settings.sharpness))
                        Slider(value: binding(\.sharpness), in: 0.0...2.0, step: 0.05)
                    }
                    VStack(alignment: .leading) {
                        Text(String(format: "Sıcaklık: %+.2f", studio.camera.settings.warmth))
                        Slider(value: binding(\.warmth), in: -1.0...1.0, step: 0.04)
                    }
                    VStack(alignment: .leading) {
                        Text("Vinyet: %\(Int(studio.camera.settings.vignette * 100))")
                        Slider(value: binding(\.vignette), in: 0.0...1.0, step: 0.02)
                    }
                }

                Section(header: Text("OBS Bağlantısı & Güç")) {
                    VStack(alignment: .leading, spacing: 6) {
                        Text("OBS Tarayıcı Kaynağı (WebRTC):").font(.caption).foregroundColor(.secondary)
                        Text("http://\(studio.server.localIPAddress):47473").font(.system(.footnote, design: .monospaced))
                        Text("PC Web Kontrol Paneli (Python'suz):").font(.caption).foregroundColor(.secondary).padding(.top, 4)
                        Text("http://\(studio.server.localIPAddress):47473/panel").font(.system(.footnote, design: .monospaced))
                    }
                    Button("Ekranı Karart (Pil Tasarrufu %0)") {
                        dismiss()
                        DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) {
                            studio.setStealthMode(true)
                        }
                    }
                    Button("Standartlara Sıfırla (4K 60 FPS • 50 Mbps)", role: .destructive) {
                        studio.resetToDefaults()
                    }
                }
            }
            .navigationTitle("LuminaCam Pro Ayarlar")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Tamam") { dismiss() }
                }
            }
        }
    }

    private func binding<T>(_ keyPath: WritableKeyPath<CameraSettings, T>) -> Binding<T> {
        Binding(
            get: { studio.camera.settings[keyPath: keyPath] },
            set: { newValue in
                var s = studio.camera.settings
                s[keyPath: keyPath] = newValue
                studio.applyAndSaveSettings(s)
            }
        )
    }

    private func aiBinding<T>(_ keyPath: WritableKeyPath<CameraSettings, T>) -> Binding<T> {
        Binding(
            get: { studio.camera.settings[keyPath: keyPath] },
            set: { newValue in
                var s = studio.camera.settings
                s.aiEngine = "ipad"
                s[keyPath: keyPath] = newValue
                studio.applyAndSaveSettings(s)
            }
        )
    }
}
