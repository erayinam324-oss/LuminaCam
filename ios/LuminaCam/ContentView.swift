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
            // Only encode when a PC client is actually connected — massive battery savings when idle!
            if self.server.videoClientCount > 0 {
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
                camera.applySettings(s)
                pushTelemetry()
            }
        case "request_keyframe":
            encoder.requestKeyframe()
        case "reset":
            var fresh = CameraSettings()
            fresh.lensId = camera.capabilities.lenses.first?.id ?? ""
            setStealthMode(false)
            camera.applySettings(fresh)
            pushTelemetry()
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

    func pushTelemetry() {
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
        let thermalTR: String
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: thermal = "nominal"; thermalTR = "Normal"
        case .fair: thermal = "fair"; thermalTR = "Ilık"
        case .serious: thermal = "serious"; thermalTR = "Sıcak"
        case .critical: thermal = "critical"; thermalTR = "Kritik"
        @unknown default: thermal = "nominal"; thermalTR = "Normal"
        }

        let newBatText = batState == "charging" ? "Şarjda" : (batState == "full" ? "Dolu" : "Pilde")
        if batteryLevel != batPct { batteryLevel = batPct }
        if batteryStateText != newBatText { batteryStateText = newBatText }
        if thermalStateText != thermalTR { thermalStateText = thermalTR }

        let payload = TelemetryPayload(
            deviceName: UIDevice.current.name,
            model: UIDevice.current.model,
            batteryLevel: batPct,
            batteryState: batState,
            thermalState: thermal,
            actualFps: (camera.actualFps * 10).rounded() / 10,
            bitrateMbps: camera.settings.bitrateMbps,
            width: camera.currentWidth,
            height: camera.currentHeight,
            videoClients: server.videoClientCount,
            stealthMode: stealthMode,
            settings: camera.settings,
            capabilities: camera.capabilities
        )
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
        HStack(spacing: 10) {
            // Connection status badge
            HStack(spacing: 7) {
                Circle()
                    .fill(studio.server.videoClientCount > 0 ? Color.green : Color.orange)
                    .frame(width: 9, height: 9)
                Text(studio.server.videoClientCount > 0 ? "CANLI AKTARIM" : "BAĞLANTI BEKLENİYOR")
                    .font(.system(size: 12, weight: .bold, design: .monospaced))
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 7)
            .background(.ultraThinMaterial)
            .cornerRadius(20)

            // Video format pill
            Text("\(studio.camera.settings.codec.uppercased()) • \(studio.camera.currentWidth)×\(studio.camera.currentHeight) • \(Int(round(studio.camera.actualFps))) FPS • \(Int(studio.camera.settings.bitrateMbps)) Mbps")
                .font(.system(size: 12, weight: .semibold, design: .monospaced))
                .padding(.horizontal, 12)
                .padding(.vertical, 7)
                .background(.ultraThinMaterial)
                .cornerRadius(20)

            Spacer()

            // IP / USB info pill
            Button(action: { studio.server.refreshIP() }) {
                HStack(spacing: 6) {
                    Image(systemName: "cable.connector")
                    Text("USB veya \(studio.server.localIPAddress):47470")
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
                Section(header: Text("Kamera & Kalite")) {
                    Picker("Lens", selection: binding(\.lensId)) {
                        ForEach(studio.camera.capabilities.lenses) { lens in
                            Text(lens.name).tag(lens.id)
                        }
                    }
                    Picker("Çözünürlük", selection: binding(\.resolution)) {
                        Text("720p").tag("720p")
                        Text("1080p Full HD").tag("1080p")
                        Text("4K Ultra HD").tag("4k")
                    }
                    Picker("FPS", selection: binding(\.fps)) {
                        Text("30 FPS").tag(30)
                        Text("60 FPS").tag(60)
                    }
                    VStack(alignment: .leading) {
                        Text("Bitrate: \(Int(studio.camera.settings.bitrateMbps)) Mbps")
                        Slider(value: binding(\.bitrateMbps), in: 4...150, step: 2)
                    }
                }

                Section(header: Text("Kadraj & Özellikler")) {
                    VStack(alignment: .leading) {
                        Text(String(format: "Zoom: %.1fx", studio.camera.settings.zoom))
                        Slider(value: binding(\.zoom), in: 1.0...max(1.5, studio.camera.capabilities.maxZoomFactor))
                    }
                    Toggle("Aynala (Yatay)", isOn: binding(\.mirror))
                    if studio.camera.capabilities.supportsCenterStage {
                        Toggle("Center Stage (Otomatik Takip)", isOn: binding(\.centerStage))
                    }
                    VStack(alignment: .leading) {
                        Text("Portre Bulanıklığı: %\(Int(studio.camera.settings.portraitBlur * 100))")
                        Slider(value: binding(\.portraitBlur), in: 0...1)
                    }
                }

                Section(header: Text("Not")) {
                    Text("ISO, Enstantane, Odak, Beyaz Dengesi, Renk Profilleri ve tüm ince ayarları Windows'taki LuminaCam Studio panelinden canlı yönetebilirsiniz.")
                        .font(.footnote)
                        .foregroundColor(.secondary)
                }
            }
            .navigationTitle("LuminaCam Ayarları")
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
                studio.camera.applySettings(s)
                studio.pushTelemetry()
            }
        )
    }
}
