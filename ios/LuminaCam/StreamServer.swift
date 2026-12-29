import Foundation
import Network
import UIKit

final class StreamServer: ObservableObject {
    static let videoPort: UInt16 = 47470
    static let controlPort: UInt16 = 47471

    @Published var videoClientCount: Int = 0
    @Published var controlClientCount: Int = 0
    @Published var localIPAddress: String = "Wi-Fi / USB"
    @Published var isRunning: Bool = false

    private let networkQueue = DispatchQueue(label: "com.luminacam.network", qos: .userInteractive)
    private var videoListener: NWListener?
    private var controlListener: NWListener?

    private final class VideoClient {
        let id = UUID()
        let connection: NWConnection
        var inFlight: Int = 0
        var needsKeyframe: Bool = true
        init(connection: NWConnection) { self.connection = connection }
    }

    private final class ControlClient {
        let id = UUID()
        let connection: NWConnection
        var buffer = Data()
        init(connection: NWConnection) { self.connection = connection }
    }

    private var videoClients: [UUID: VideoClient] = [:]
    private var controlClients: [UUID: ControlClient] = [:]

    var onClientConnected: (() -> Void)?
    var onControlCommand: ((ControlCommand) -> Void)?
    var onRequestKeyframe: (() -> Void)?

    func start() {
        networkQueue.async { [weak self] in
            guard let self = self else { return }
            self.startVideoListenerLocked()
            self.startControlListenerLocked()
            let ip = Self.getWiFiIPAddress() ?? "USB / Yerel Ağ"
            DispatchQueue.main.async {
                self.localIPAddress = ip
                self.isRunning = true
            }
        }
    }

    func stop() {
        networkQueue.async { [weak self] in
            guard let self = self else { return }
            self.videoListener?.cancel()
            self.controlListener?.cancel()
            self.videoListener = nil
            self.controlListener = nil
            self.videoClients.values.forEach { $0.connection.cancel() }
            self.controlClients.values.forEach { $0.connection.cancel() }
            self.videoClients.removeAll()
            self.controlClients.removeAll()
            DispatchQueue.main.async {
                self.videoClientCount = 0
                self.controlClientCount = 0
                self.isRunning = false
            }
        }
    }

    func refreshIP() {
        let ip = Self.getWiFiIPAddress() ?? "USB / Yerel Ağ"
        DispatchQueue.main.async { self.localIPAddress = ip }
    }

    private func startVideoListenerLocked() {
        let tcpOpts = NWProtocolTCP.Options()
        tcpOpts.noDelay = true
        let params = NWParameters(tls: nil, tcp: tcpOpts)
        params.allowLocalEndpointReuse = true

        guard let port = NWEndpoint.Port(rawValue: Self.videoPort),
              let listener = try? NWListener(using: params, on: port) else { return }

        // Advertise via Bonjour so PC Studio discovers iPad automatically on Wi-Fi
        listener.service = NWListener.Service(name: UIDevice.current.name, type: "_luminacam._tcp")

        listener.newConnectionHandler = { [weak self] conn in
            self?.acceptVideoClient(conn)
        }
        listener.start(queue: networkQueue)
        videoListener = listener
    }

    private func startControlListenerLocked() {
        let tcpOpts = NWProtocolTCP.Options()
        tcpOpts.noDelay = true
        let params = NWParameters(tls: nil, tcp: tcpOpts)
        params.allowLocalEndpointReuse = true

        guard let port = NWEndpoint.Port(rawValue: Self.controlPort),
              let listener = try? NWListener(using: params, on: port) else { return }

        listener.newConnectionHandler = { [weak self] conn in
            self?.acceptControlClient(conn)
        }
        listener.start(queue: networkQueue)
        controlListener = listener
    }

    private func acceptVideoClient(_ conn: NWConnection) {
        let client = VideoClient(connection: conn)
        videoClients[client.id] = client

        conn.stateUpdateHandler = { [weak self] state in
            guard let self = self else { return }
            switch state {
            case .ready:
                self.updateCounts()
                self.onClientConnected?()
            case .failed, .cancelled:
                self.videoClients.removeValue(forKey: client.id)
                self.updateCounts()
            default:
                break
            }
        }
        conn.start(queue: networkQueue)
        updateCounts()
    }

    private func acceptControlClient(_ conn: NWConnection) {
        let client = ControlClient(connection: conn)
        controlClients[client.id] = client

        conn.stateUpdateHandler = { [weak self] state in
            guard let self = self else { return }
            switch state {
            case .ready:
                self.updateCounts()
                self.onClientConnected?()
                self.readControlLoop(client)
            case .failed, .cancelled:
                self.controlClients.removeValue(forKey: client.id)
                self.updateCounts()
            default:
                break
            }
        }
        conn.start(queue: networkQueue)
        updateCounts()
    }

    private func readControlLoop(_ client: ControlClient) {
        client.connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] data, _, isComplete, error in
            guard let self = self else { return }
            if let data = data, !data.isEmpty {
                client.buffer.append(data)
                while let nlRange = client.buffer.range(of: Data([0x0A])) {
                    let lineData = client.buffer.subdata(in: 0..<nlRange.lowerBound)
                    client.buffer.removeSubrange(0..<nlRange.upperBound)
                    if let cmd = try? JSONDecoder().decode(ControlCommand.self, from: lineData) {
                        self.onControlCommand?(cmd)
                    }
                }
            }
            if isComplete || error != nil {
                self.controlClients.removeValue(forKey: client.id)
                client.connection.cancel()
                self.updateCounts()
            } else {
                self.readControlLoop(client)
            }
        }
    }

    func broadcastVideoFrame(_ encodedData: Data, isKeyframe: Bool, frameType: UInt8) {
        networkQueue.async { [weak self] in
            guard let self = self, !self.videoClients.isEmpty else { return }
            let packet = StreamFrameHeader.pack(type: frameType, isKeyframe: isKeyframe, payload: encodedData)

            for client in self.videoClients.values {
                // Zero-ghosting rule: if a client ever dropped a frame, NEVER send P-frames until a clean IDR keyframe arrives
                if client.needsKeyframe {
                    if !isKeyframe {
                        continue
                    }
                    client.needsKeyframe = false
                }
                if !isKeyframe && client.inFlight >= 6 {
                    client.needsKeyframe = true
                    self.onRequestKeyframe?()
                    continue
                }
                if client.inFlight >= 10 {
                    client.needsKeyframe = true
                    self.onRequestKeyframe?()
                    continue
                }
                client.inFlight += 1
                client.connection.send(content: packet, completion: .contentProcessed { [weak self] error in
                    client.inFlight = max(0, client.inFlight - 1)
                    if error != nil {
                        self?.videoClients.removeValue(forKey: client.id)
                        client.connection.cancel()
                        self?.updateCounts()
                    }
                })
            }
        }
    }

    func broadcastTelemetry(_ payload: TelemetryPayload) {
        guard var data = try? JSONEncoder().encode(payload) else { return }
        data.append(0x0A) // newline delimited JSON

        networkQueue.async { [weak self] in
            guard let self = self, !self.controlClients.isEmpty else { return }
            for client in self.controlClients.values {
                client.connection.send(content: data, completion: .contentProcessed { [weak self] error in
                    if error != nil {
                        self?.controlClients.removeValue(forKey: client.id)
                        client.connection.cancel()
                        self?.updateCounts()
                    }
                })
            }
        }
    }

    private func updateCounts() {
        let vCount = videoClients.count
        let cCount = controlClients.count
        DispatchQueue.main.async {
            self.videoClientCount = vCount
            self.controlClientCount = cCount
        }
    }

    static func getWiFiIPAddress() -> String? {
        var address: String?
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let firstAddr = ifaddr else { return nil }
        defer { freeifaddrs(ifaddr) }

        for ptr in sequence(first: firstAddr, next: { $0.pointee.ifa_next }) {
            let flags = Int32(ptr.pointee.ifa_flags)
            let addr = ptr.pointee.ifa_addr.pointee
            if (flags & (IFF_UP | IFF_RUNNING | IFF_LOOPBACK)) == (IFF_UP | IFF_RUNNING),
               addr.sa_family == UInt8(AF_INET) {
                let name = String(cString: ptr.pointee.ifa_name)
                if name == "en0" || name == "en1" || name == "en2" {
                    var hostname = [CChar](repeating: 0, count: Int(NI_MAXHOST))
                    if getnameinfo(ptr.pointee.ifa_addr, socklen_t(addr.sa_len), &hostname, socklen_t(hostname.count), nil, 0, NI_NUMERICHOST) == 0 {
                        address = String(cString: hostname)
                        if name == "en0" { break }
                    }
                }
            }
        }
        return address
    }
}
