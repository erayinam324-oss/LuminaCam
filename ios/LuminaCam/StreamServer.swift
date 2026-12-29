import Foundation
import Darwin
import Network
import UIKit

final class StreamServer: ObservableObject {
    static let videoPort: UInt16 = 47470
    static let controlPort: UInt16 = 47471
    static let obsTsPort: UInt16 = 47472
    static let obsUdpPort: UInt16 = 47474

    @Published var videoClientCount: Int = 0
    @Published var controlClientCount: Int = 0
    @Published var localIPAddress: String = "Wi-Fi / USB"
    @Published var isRunning: Bool = false
    @Published var udpEnabled: Bool = true
    @Published var udpTargetHost: String = "192.168.1.2"

    var udpStreamingActive: Bool {
        os_unfair_lock_lock(&udpStateLock)
        let active = udpEnabledFlag && udpFd >= 0
        os_unfair_lock_unlock(&udpStateLock)
        return active
    }

    private let networkQueue = DispatchQueue(label: "com.luminacam.network", qos: .userInteractive)
    private var videoListener: NWListener?
    private var controlListener: NWListener?
    private var obsTsListener: NWListener?

    private var udpStateLock = os_unfair_lock()
    private var udpEnabledFlag: Bool = true
    private var udpHostStr: String = "192.168.1.2"
    private var udpFd: Int32 = -1
    private var udpAddr = sockaddr_in()
    private var udpMuxer = MiniTSMuxer()
    private var udpStartTime: CFAbsoluteTime = 0
    private var udpLastPts: UInt64 = 0
    private var udpNeedsKeyframe: Bool = true

    init() {
        let savedEnabled = UserDefaults.standard.object(forKey: "com.luminacam.udpEnabled") as? Bool ?? true
        let savedHost = UserDefaults.standard.string(forKey: "com.luminacam.udpHost") ?? "192.168.1.2"
        self.udpEnabled = savedEnabled
        self.udpTargetHost = savedHost
        self.udpEnabledFlag = savedEnabled
        self.udpHostStr = savedHost
    }

    func configureUDP(enabled: Bool, host: String) {
        let clean = host.trimmingCharacters(in: .whitespacesAndNewlines)
        let finalHost = clean.isEmpty ? "192.168.1.2" : clean
        UserDefaults.standard.set(enabled, forKey: "com.luminacam.udpEnabled")
        UserDefaults.standard.set(finalHost, forKey: "com.luminacam.udpHost")
        DispatchQueue.main.async {
            self.udpEnabled = enabled
            self.udpTargetHost = finalHost
        }
        networkQueue.async { [weak self] in
            guard let self = self else { return }
            os_unfair_lock_lock(&self.udpStateLock)
            self.udpEnabledFlag = enabled
            self.udpHostStr = finalHost
            os_unfair_lock_unlock(&self.udpStateLock)
            self.setupUdpSocketLocked()
            if enabled {
                self.onRequestKeyframe?()
            }
        }
    }

    private func closeUdpSocketLocked() {
        os_unfair_lock_lock(&udpStateLock)
        if udpFd >= 0 {
            Darwin.close(udpFd)
            udpFd = -1
        }
        os_unfair_lock_unlock(&udpStateLock)
    }

    private func setupUdpSocketLocked() {
        closeUdpSocketLocked()
        os_unfair_lock_lock(&udpStateLock)
        let enabled = udpEnabledFlag
        let host = udpHostStr
        os_unfair_lock_unlock(&udpStateLock)
        guard enabled else { return }

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = Self.obsUdpPort.bigEndian
        guard inet_pton(AF_INET, host, &addr.sin_addr) == 1 else { return }

        let fd = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP)
        guard fd >= 0 else { return }
        var sndBuf: Int32 = 2 * 1024 * 1024
        setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sndBuf, socklen_t(MemoryLayout<Int32>.size))
        var noSigPipe: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, socklen_t(MemoryLayout<Int32>.size))

        os_unfair_lock_lock(&udpStateLock)
        self.udpAddr = addr
        self.udpFd = fd
        self.udpNeedsKeyframe = true
        self.udpStartTime = 0
        self.udpLastPts = 0
        self.udpMuxer = MiniTSMuxer()
        os_unfair_lock_unlock(&udpStateLock)
    }

    private func sendUdpMpegTSLocked(annexB: Data, isKeyframe: Bool, isHEVC: Bool) {
        os_unfair_lock_lock(&udpStateLock)
        let enabled = udpEnabledFlag
        let fd = udpFd
        var addr = udpAddr
        os_unfair_lock_unlock(&udpStateLock)
        guard enabled, fd >= 0 else { return }

        let now = CFAbsoluteTimeGetCurrent()
        if udpNeedsKeyframe {
            if !isKeyframe { return }
            udpNeedsKeyframe = false
            udpStartTime = now
            udpLastPts = 0
        }
        let rawPts = UInt64(max(0.0, (now - udpStartTime) * 90000.0))
        let pts90k = udpLastPts == 0 ? rawPts : max(udpLastPts + 150, rawPts)
        udpLastPts = pts90k

        // Send PAT+PMT on EVERY frame (only 376 bytes!) so FFmpeg/OBS locks on with tiny probesize -> ultra-low latency!
        let tsData = udpMuxer.muxFrame(annexB: annexB, pts90k: pts90k, isKeyframe: isKeyframe, isHEVC: isHEVC, includePsi: true)
        let chunkSize = 1316 // 7 x 188-byte MPEG-TS packets (broadcast MTU standard, 0 IP fragmentation!)
        let total = tsData.count
        tsData.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            var off = 0
            while off < total {
                let len = min(chunkSize, total - off)
                withUnsafePointer(to: &addr) { ptr in
                    ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sa in
                        _ = sendto(fd, base.advanced(by: off), len, 0, sa, socklen_t(MemoryLayout<sockaddr_in>.size))
                    }
                }
                off += len
            }
        }
    }

    private struct MiniTSMuxer {
        private var ccPat: UInt8 = 0
        private var ccPmt: UInt8 = 0
        private var ccVid: UInt8 = 0

        private static func crc32MPEG(_ data: [UInt8]) -> UInt32 {
            var crc: UInt32 = 0xFFFFFFFF
            for b in data {
                crc ^= UInt32(b) << 24
                for _ in 0..<8 {
                    if (crc & 0x80000000) != 0 {
                        crc = (crc << 1) ^ 0x04C11DB7
                    } else {
                        crc <<= 1
                    }
                }
            }
            return crc
        }

        private static func makePsiPacket(pid: UInt16, section: [UInt8], cc: inout UInt8) -> [UInt8] {
            let cur = cc
            cc = (cc + 1) & 0x0F
            var pkt = [UInt8](repeating: 0xFF, count: 188)
            pkt[0] = 0x47
            pkt[1] = 0x40 | UInt8((pid >> 8) & 0x1F)
            pkt[2] = UInt8(pid & 0xFF)
            pkt[3] = 0x10 | cur
            pkt[4] = 0x00 // pointer_field
            for i in 0..<section.count {
                pkt[5 + i] = section[i]
            }
            let crc = Self.crc32MPEG(section)
            let cOff = 5 + section.count
            pkt[cOff] = UInt8((crc >> 24) & 0xFF)
            pkt[cOff + 1] = UInt8((crc >> 16) & 0xFF)
            pkt[cOff + 2] = UInt8((crc >> 8) & 0xFF)
            pkt[cOff + 3] = UInt8(crc & 0xFF)
            return pkt
        }

        mutating func muxFrame(annexB: Data, pts90k: UInt64, isKeyframe: Bool, isHEVC: Bool, includePsi: Bool = false) -> Data {
            var out = Data()
            out.reserveCapacity(annexB.count + (annexB.count / 180 + 4) * 188)

            if isKeyframe || includePsi {
                let pat: [UInt8] = [0x00, 0xB0, 13, 0x00, 0x01, 0xC1, 0x00, 0x00, 0x00, 0x01, 0xF0, 0x00]
                let stype: UInt8 = isHEVC ? 0x24 : 0x1B
                let pmt: [UInt8] = [
                    0x02, 0xB0, 18, 0x00, 0x01, 0xC1, 0x00, 0x00,
                    0xE1, 0x00, 0xF0, 0x00,
                    stype, 0xE1, 0x00, 0xF0, 0x00
                ]
                out.append(contentsOf: Self.makePsiPacket(pid: 0x0000, section: pat, cc: &ccPat))
                out.append(contentsOf: Self.makePsiPacket(pid: 0x1000, section: pmt, cc: &ccPmt))
            }

            let p = pts90k & 0x1FFFFFFFF
            let pesHeader: [UInt8] = [
                0x00, 0x00, 0x01, 0xE0, 0x00, 0x00, 0x80, 0x80, 0x05,
                UInt8(0x21 | (((p >> 30) & 0x07) << 1)),
                UInt8((p >> 22) & 0xFF),
                UInt8(0x01 | (((p >> 15) & 0x7F) << 1)),
                UInt8((p >> 7) & 0xFF),
                UInt8(0x01 | ((p & 0x7F) << 1))
            ]

            var pes = Data(capacity: pesHeader.count + annexB.count)
            pes.append(contentsOf: pesHeader)
            pes.append(annexB)

            let total = pes.count
            var off = 0
            var first = true
            var vidCC = ccVid

            pes.withUnsafeBytes { rawBuf in
                guard let base = rawBuf.bindMemory(to: UInt8.self).baseAddress else { return }
                while off < total {
                    let curCC = vidCC
                    vidCC = (vidCC + 1) & 0x0F
                    let pusi: UInt8 = first ? 0x40 : 0x00
                    let rem = total - off

                    var pkt = [UInt8](repeating: 0xFF, count: 188)
                    pkt[0] = 0x47
                    pkt[1] = pusi | 0x01
                    pkt[2] = 0x00

                    if first && isKeyframe {
                        let afBaseLen = 8
                        let maxPay = 184 - afBaseLen
                        let take = min(rem, maxPay)
                        let pad = maxPay - take
                        pkt[3] = 0x30 | curCC
                        pkt[4] = UInt8(7 + pad)
                        pkt[5] = 0x50 // random_access_indicator + PCR_flag
                        pkt[6] = UInt8((p >> 25) & 0xFF)
                        pkt[7] = UInt8((p >> 17) & 0xFF)
                        pkt[8] = UInt8((p >> 9) & 0xFF)
                        pkt[9] = UInt8((p >> 1) & 0xFF)
                        pkt[10] = UInt8(((p & 1) << 7) | 0x7E)
                        pkt[11] = 0x00
                        let payStart = 4 + afBaseLen + pad
                        for i in 0..<take {
                            pkt[payStart + i] = base[off + i]
                        }
                        off += take
                    } else if rem >= 184 {
                        pkt[3] = 0x10 | curCC
                        for i in 0..<184 {
                            pkt[4 + i] = base[off + i]
                        }
                        off += 184
                    } else {
                        let pad = 184 - rem
                        pkt[3] = 0x30 | curCC
                        if pad == 1 {
                            pkt[4] = 0
                        } else {
                            pkt[4] = UInt8(pad - 1)
                            pkt[5] = 0x00
                        }
                        let payStart = 4 + pad
                        for i in 0..<rem {
                            pkt[payStart + i] = base[off + i]
                        }
                        off += rem
                    }
                    out.append(contentsOf: pkt)
                    first = false
                }
            }
            ccVid = vidCC
            return out
        }
    }

    private final class VideoClient {
        let id = UUID()
        let connection: NWConnection
        var inFlight: Int = 0
        var needsKeyframe: Bool = true
        init(connection: NWConnection) { self.connection = connection }
    }

    private final class ObsTsClient {
        let id = UUID()
        let connection: NWConnection
        var inFlight: Int = 0
        var needsKeyframe: Bool = true
        var startTime: CFAbsoluteTime = 0
        var muxer = MiniTSMuxer()
        init(connection: NWConnection) { self.connection = connection }
    }

    private final class ControlClient {
        let id = UUID()
        let connection: NWConnection
        var buffer = Data()
        init(connection: NWConnection) { self.connection = connection }
    }

    private var videoClients: [UUID: VideoClient] = [:]
    private var obsTsClients: [UUID: ObsTsClient] = [:]
    private var controlClients: [UUID: ControlClient] = [:]

    var onClientConnected: (() -> Void)?
    var onControlCommand: ((ControlCommand) -> Void)?
    var onRequestKeyframe: (() -> Void)?

    func start() {
        networkQueue.async { [weak self] in
            guard let self = self else { return }
            self.startVideoListenerLocked()
            self.startControlListenerLocked()
            self.startObsTsListenerLocked()
            self.setupUdpSocketLocked()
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
            self.obsTsListener?.cancel()
            self.closeUdpSocketLocked()
            self.videoListener = nil
            self.controlListener = nil
            self.obsTsListener = nil
            self.videoClients.values.forEach { $0.connection.cancel() }
            self.obsTsClients.values.forEach { $0.connection.cancel() }
            self.controlClients.values.forEach { $0.connection.cancel() }
            self.videoClients.removeAll()
            self.obsTsClients.removeAll()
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

    private func startObsTsListenerLocked() {
        let tcpOpts = NWProtocolTCP.Options()
        tcpOpts.noDelay = true
        let params = NWParameters(tls: nil, tcp: tcpOpts)
        params.allowLocalEndpointReuse = true

        guard let port = NWEndpoint.Port(rawValue: Self.obsTsPort),
              let listener = try? NWListener(using: params, on: port) else { return }

        listener.newConnectionHandler = { [weak self] conn in
            self?.acceptObsTsClient(conn)
        }
        listener.start(queue: networkQueue)
        obsTsListener = listener
    }

    private func acceptObsTsClient(_ conn: NWConnection) {
        let client = ObsTsClient(connection: conn)
        obsTsClients[client.id] = client

        conn.stateUpdateHandler = { [weak self] state in
            guard let self = self else { return }
            switch state {
            case .ready:
                self.updateCounts()
                self.onRequestKeyframe?()
            case .failed, .cancelled:
                self.obsTsClients.removeValue(forKey: client.id)
                self.updateCounts()
            default:
                break
            }
        }
        conn.start(queue: networkQueue)
        updateCounts()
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

    func broadcastPreframedPacket(_ packet: Data, isKeyframe: Bool) {
        networkQueue.async { [weak self] in
            guard let self = self else { return }
            let hasStudio = !self.videoClients.isEmpty
            let hasObs = !self.obsTsClients.isEmpty
            let hasUdp = self.udpStreamingActive
            guard hasStudio || hasObs || hasUdp else { return }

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

            if (hasObs || hasUdp) && packet.count > 12 {
                let isHEVC = (packet[4] == 0x03)
                let annexB = packet.subdata(in: 12..<packet.count)
                if hasUdp {
                    self.sendUdpMpegTSLocked(annexB: annexB, isKeyframe: isKeyframe, isHEVC: isHEVC)
                }
                if hasObs {
                    let now = CFAbsoluteTimeGetCurrent()
                    for client in self.obsTsClients.values {
                        if client.needsKeyframe {
                            if !isKeyframe {
                                continue
                            }
                            client.needsKeyframe = false
                            client.startTime = now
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
                        let pts90k = UInt64(max(0.0, (now - client.startTime) * 90000.0))
                        let tsData = client.muxer.muxFrame(annexB: annexB, pts90k: pts90k, isKeyframe: isKeyframe, isHEVC: isHEVC)
                        client.inFlight += 1
                        client.connection.send(content: tsData, completion: .contentProcessed { [weak self] error in
                            client.inFlight = max(0, client.inFlight - 1)
                            if error != nil {
                                self?.obsTsClients.removeValue(forKey: client.id)
                                client.connection.cancel()
                                self?.updateCounts()
                            }
                        })
                    }
                }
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
        let vCount = videoClients.count + obsTsClients.count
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
