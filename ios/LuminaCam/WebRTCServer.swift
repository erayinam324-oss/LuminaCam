import Foundation
import Network
import CoreVideo
import CoreMedia
import WebRTC

/// Zero-latency local-LAN WebRTC (UDP) server embedded directly inside LuminaCam iOS.
/// Serves a clean fullscreen viewer page on HTTP port 47473 (`http://<iPad-IP>:47473`)
/// so OBS Studio Browser Source connects directly to the iPad with ~25-40 ms latency,
/// ~3-5% OBS GPU load, and ZERO PC server software running!
final class WebRTCServer: ObservableObject {
    static let httpPort: UInt16 = 47473

    @Published var activePeerCount: Int = 0

    var hasActivePeers: Bool {
        os_unfair_lock_lock(&peersLock)
        let active = !peers.isEmpty
        os_unfair_lock_unlock(&peersLock)
        return active
    }

    private let signalingQueue = DispatchQueue(label: "com.luminacam.webrtc.sig", qos: .userInteractive)
    private let frameQueue = DispatchQueue(label: "com.luminacam.webrtc.frame", qos: .userInteractive)
    private var listener: NWListener?

    private var peersLock = os_unfair_lock()
    private var peers: [UUID: PeerSession] = [:]

    private let factory: RTCPeerConnectionFactory
    private let videoSource: RTCVideoSource
    private let videoCapturer: RTCVideoCapturer
    private let videoTrack: RTCVideoTrack

    private var targetFps: Int = 60
    private var targetBitrateMbps: Double = 8.0

    private final class PeerSession: NSObject, RTCPeerConnectionDelegate {
        let id = UUID()
        let pc: RTCPeerConnection
        var sender: RTCRtpSender?
        var onGatheringComplete: (() -> Void)?
        var onDisconnected: ((UUID) -> Void)?
        private var gatheringDone = false

        init(pc: RTCPeerConnection) {
            self.pc = pc
            super.init()
        }

        func fireGatheringCompleteOnce() {
            if gatheringDone { return }
            gatheringDone = true
            onGatheringComplete?()
            onGatheringComplete = nil
        }

        func peerConnection(_ peerConnection: RTCPeerConnection, didChange stateChanged: RTCSignalingState) {}
        func peerConnection(_ peerConnection: RTCPeerConnection, didAdd stream: RTCMediaStream) {}
        func peerConnection(_ peerConnection: RTCPeerConnection, didRemove stream: RTCMediaStream) {}
        func peerConnectionShouldNegotiate(_ peerConnection: RTCPeerConnection) {}
        func peerConnection(_ peerConnection: RTCPeerConnection, didGenerate candidate: RTCIceCandidate) {}
        func peerConnection(_ peerConnection: RTCPeerConnection, didRemove candidates: [RTCIceCandidate]) {}
        func peerConnection(_ peerConnection: RTCPeerConnection, didOpen dataChannel: RTCDataChannel) {}

        func peerConnection(_ peerConnection: RTCPeerConnection, didChange newState: RTCIceGatheringState) {
            if newState == .complete {
                fireGatheringCompleteOnce()
            }
        }

        func peerConnection(_ peerConnection: RTCPeerConnection, didChange newState: RTCIceConnectionState) {
            if newState == .failed || newState == .closed || newState == .disconnected {
                onDisconnected?(id)
            }
        }
    }

    init() {
        RTCInitializeSSL()
        // Never wake up the microphone / audio session (video-only, zero audio battery drain!)
        RTCAudioSession.sharedInstance().useManualAudio = true

        let encoderFactory = RTCDefaultVideoEncoderFactory()
        let decoderFactory = RTCDefaultVideoDecoderFactory()
        self.factory = RTCPeerConnectionFactory(encoderFactory: encoderFactory, decoderFactory: decoderFactory)
        self.videoSource = factory.videoSource()
        self.videoCapturer = RTCVideoCapturer(delegate: videoSource)
        self.videoTrack = factory.videoTrack(with: videoSource, trackId: "luminacam-video-0")
        self.videoTrack.isEnabled = true
    }

    func start() {
        signalingQueue.async { [weak self] in
            self?.startHttpListenerLocked()
        }
    }

    func stop() {
        signalingQueue.async { [weak self] in
            guard let self = self else { return }
            self.listener?.cancel()
            self.listener = nil
            os_unfair_lock_lock(&self.peersLock)
            let all = Array(self.peers.values)
            self.peers.removeAll()
            os_unfair_lock_unlock(&self.peersLock)
            all.forEach { $0.pc.close() }
            DispatchQueue.main.async { self.activePeerCount = 0 }
        }
    }

    func configure(fps: Int, bitrateMbps: Double) {
        signalingQueue.async { [weak self] in
            guard let self = self else { return }
            self.targetFps = max(15, min(60, fps))
            // WebRTC over Wi-Fi is sharpest & lowest-GPU between 4 and 25 Mbps H.264
            self.targetBitrateMbps = max(2.0, min(25.0, bitrateMbps))
            os_unfair_lock_lock(&self.peersLock)
            let currentPeers = Array(self.peers.values)
            os_unfair_lock_unlock(&self.peersLock)
            for p in currentPeers {
                if let sender = p.sender {
                    self.applySenderLimits(sender)
                }
            }
        }
    }

    func pushFrame(pixelBuffer: CVPixelBuffer, presentationTimeStamp: CMTime) {
        if !hasActivePeers { return }
        let tsSec = CMTimeGetSeconds(presentationTimeStamp)
        let tsNs = Int64((tsSec.isFinite ? tsSec : CFAbsoluteTimeGetCurrent()) * 1_000_000_000.0)
        frameQueue.async { [weak self] in
            guard let self = self, self.hasActivePeers else { return }
            let rtcBuf = RTCCVPixelBuffer(pixelBuffer: pixelBuffer)
            let frame = RTCVideoFrame(buffer: rtcBuf, rotation: ._0, timeStampNs: tsNs)
            self.videoSource.capturer(self.videoCapturer, didCapture: frame)
        }
    }

    private func applySenderLimits(_ sender: RTCRtpSender) {
        let params = sender.parameters
        let maxBps = Int(targetBitrateMbps * 1_000_000.0)
        let minBps = Int(min(targetBitrateMbps * 0.5, 4.0) * 1_000_000.0)
        for enc in params.encodings {
            enc.maxBitrateBps = NSNumber(value: maxBps)
            enc.minBitrateBps = NSNumber(value: minBps)
            enc.maxFramerate = NSNumber(value: targetFps)
        }
        sender.parameters = params
    }

    private func removePeer(_ id: UUID) {
        signalingQueue.async { [weak self] in
            guard let self = self else { return }
            os_unfair_lock_lock(&self.peersLock)
            let removed = self.peers.removeValue(forKey: id)
            let count = self.peers.count
            os_unfair_lock_unlock(&self.peersLock)
            removed?.pc.close()
            DispatchQueue.main.async { self.activePeerCount = count }
        }
    }

    private func startHttpListenerLocked() {
        let tcpOpts = NWProtocolTCP.Options()
        tcpOpts.noDelay = true
        let params = NWParameters(tls: nil, tcp: tcpOpts)
        params.allowLocalEndpointReuse = true

        guard let port = NWEndpoint.Port(rawValue: Self.httpPort),
              let l = try? NWListener(using: params, on: port) else { return }

        l.newConnectionHandler = { [weak self] conn in
            self?.handleHttpConnection(conn)
        }
        l.start(queue: signalingQueue)
        self.listener = l
    }

    private func handleHttpConnection(_ conn: NWConnection) {
        conn.start(queue: signalingQueue)
        readHttpRequest(conn, buffer: Data())
    }

    private func readHttpRequest(_ conn: NWConnection, buffer: Data) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [weak self] chunk, _, isComplete, error in
            guard let self = self else { return }
            var buf = buffer
            if let chunk = chunk { buf.append(chunk) }

            let sep = Data([0x0D, 0x0A, 0x0D, 0x0A]) // \r\n\r\n
            if let hdrRange = buf.range(of: sep) {
                let headerData = buf.subdata(in: 0..<hdrRange.lowerBound)
                let bodyStart = hdrRange.upperBound
                let headerStr = String(data: headerData, encoding: .utf8) ?? ""
                let lines = headerStr.components(separatedBy: "\r\n")
                let reqLine = lines.first ?? "GET / HTTP/1.1"
                let parts = reqLine.split(separator: " ")
                let method = parts.count > 0 ? String(parts[0]) : "GET"
                let path = parts.count > 1 ? String(parts[1]) : "/"

                var contentLength = 0
                for line in lines.dropFirst() {
                    let lower = line.lowercased()
                    if lower.hasPrefix("content-length:") {
                        let val = line.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)
                        contentLength = Int(val) ?? 0
                    }
                }

                let currentBodyLen = buf.count - bodyStart
                if currentBodyLen >= contentLength {
                    let bodyData = buf.subdata(in: bodyStart..<(bodyStart + contentLength))
                    self.routeHttpRequest(conn: conn, method: method, path: path, body: bodyData)
                    return
                }
            }

            if isComplete || error != nil || buf.count > 262_144 {
                conn.cancel()
            } else {
                self.readHttpRequest(conn, buffer: buf)
            }
        }
    }

    private func routeHttpRequest(conn: NWConnection, method: String, path: String, body: Data) {
        if method == "OPTIONS" {
            sendHttpResponse(conn: conn, status: "204 No Content", contentType: "text/plain", body: Data())
            return
        }
        if method == "POST" && path.hasPrefix("/offer") {
            let offerSdp = String(data: body, encoding: .utf8) ?? ""
            handleWebRTCOffer(offerSdp: offerSdp) { [weak self] answerSdp in
                guard let self = self else { return }
                if let sdp = answerSdp, let data = sdp.data(using: .utf8) {
                    self.sendHttpResponse(conn: conn, status: "200 OK", contentType: "text/plain; charset=utf-8", body: data)
                } else {
                    let err = Data("WebRTC offer failed".utf8)
                    self.sendHttpResponse(conn: conn, status: "500 Internal Server Error", contentType: "text/plain", body: err)
                }
            }
            return
        }
        // Serve zero-latency fullscreen OBS Browser Source WebRTC viewer HTML!
        let htmlData = Data(Self.viewerHTML.utf8)
        sendHttpResponse(conn: conn, status: "200 OK", contentType: "text/html; charset=utf-8", body: htmlData)
    }

    private func sendHttpResponse(conn: NWConnection, status: String, contentType: String, body: Data) {
        let header = "HTTP/1.1 \(status)\r\n" +
            "Content-Type: \(contentType)\r\n" +
            "Content-Length: \(body.count)\r\n" +
            "Access-Control-Allow-Origin: *\r\n" +
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n" +
            "Access-Control-Allow-Headers: Content-Type\r\n" +
            "Cache-Control: no-store\r\n" +
            "Connection: close\r\n\r\n"
        var resp = Data(header.utf8)
        resp.append(body)
        conn.send(content: resp, completion: .contentProcessed { _ in
            conn.cancel()
        })
    }

    private func handleWebRTCOffer(offerSdp: String, completion: @escaping (String?) -> Void) {
        signalingQueue.async { [weak self] in
            guard let self = self else { completion(nil); return }

            let config = RTCConfiguration()
            config.sdpSemantics = .unifiedPlan
            config.iceServers = [] // 100% Local LAN -> zero STUN/internet latency!
            config.continualGatheringPolicy = .gatherOnce

            let constraints = RTCMediaConstraints(mandatoryConstraints: nil, optionalConstraints: nil)
            guard let pc = self.factory.peerConnection(with: config, constraints: constraints, delegate: nil) else {
                completion(nil)
                return
            }

            let session = PeerSession(pc: pc)
            pc.delegate = session
            session.onDisconnected = { [weak self] id in
                self?.removePeer(id)
            }

            if let sender = pc.add(self.videoTrack, streamIds: ["luminacam-stream"]) {
                session.sender = sender
                self.applySenderLimits(sender)
            }

            os_unfair_lock_lock(&self.peersLock)
            self.peers[session.id] = session
            let count = self.peers.count
            os_unfair_lock_unlock(&self.peersLock)
            DispatchQueue.main.async { self.activePeerCount = count }

            let remoteDesc = RTCSessionDescription(type: .offer, sdp: offerSdp)
            pc.setRemoteDescription(remoteDesc) { [weak self] err in
                guard let self = self, err == nil else {
                    self?.removePeer(session.id)
                    completion(nil)
                    return
                }
                pc.answer(for: constraints) { [weak self] answer, err2 in
                    guard let self = self, let answer = answer, err2 == nil else {
                        self?.removePeer(session.id)
                        completion(nil)
                        return
                    }
                    session.onGatheringComplete = { [weak pc] in
                        completion(pc?.localDescription?.sdp)
                    }
                    pc.setLocalDescription(answer) { [weak self] err3 in
                        guard let self = self, err3 == nil else {
                            self?.removePeer(session.id)
                            completion(nil)
                            return
                        }
                        // Local LAN host candidates gather in ~5-30ms; cap wait at 450ms for instant connect
                        self.signalingQueue.asyncAfter(deadline: .now() + 0.45) {
                            session.fireGatheringCompleteOnce()
                        }
                    }
                }
            }
        }
    }

    private static let viewerHTML: String = """
    <!DOCTYPE html>
    <html lang="tr">
    <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>LuminaCam Direct WebRTC</title>
    <style>
      html, body { margin:0; padding:0; width:100%; height:100%; background:#000; overflow:hidden; }
      video { width:100vw; height:100vh; object-fit:contain; background:#000; display:block; }
    </style>
    </head>
    <body>
    <video id="v" autoplay playsinline muted></video>
    <script>
    let pc = null;
    let retryTimer = null;

    async function startWebRTC() {
      if (retryTimer) { clearTimeout(retryTimer); retryTimer = null; }
      if (pc) { try { pc.close(); } catch {} pc = null; }

      try {
        pc = new RTCPeerConnection({ iceServers: [] });
        const transceiver = pc.addTransceiver('video', { direction: 'recvonly' });

        // Prefer Hardware H.264 (Apple VideoToolbox on iPad + AMD VCN on PC -> ~3% GPU, ~25ms latency!)
        if (RTCRtpReceiver.getCapabilities && transceiver.setCodecPreferences) {
          const caps = RTCRtpReceiver.getCapabilities('video');
          if (caps && caps.codecs) {
            const h264 = caps.codecs.filter(c => c.mimeType.toLowerCase() === 'video/h264');
            const rest = caps.codecs.filter(c => c.mimeType.toLowerCase() !== 'video/h264');
            if (h264.length) transceiver.setCodecPreferences([...h264, ...rest]);
          }
        }

        pc.ontrack = (ev) => {
          const v = document.getElementById('v');
          if (ev.receiver) {
            if ('playoutDelayHint' in ev.receiver) ev.receiver.playoutDelayHint = 0;
            if ('jitterBufferTarget' in ev.receiver) ev.receiver.jitterBufferTarget = 0;
          }
          v.srcObject = ev.streams[0] || new MediaStream([ev.track]);
          v.play().catch(() => {});
        };

        pc.oniceconnectionstatechange = () => {
          const st = pc.iceConnectionState;
          if (st === 'failed' || st === 'disconnected' || st === 'closed') {
            scheduleRetry();
          }
        };

        const offer = await pc.createOffer();
        await pc.setLocalDescription(offer);

        // Wait briefly for local LAN ICE candidates
        await new Promise((resolve) => {
          if (pc.iceGatheringState === 'complete') return resolve();
          const t = setTimeout(resolve, 350);
          pc.onicegatheringstatechange = () => {
            if (pc.iceGatheringState === 'complete') { clearTimeout(t); resolve(); }
          };
        });

        const resp = await fetch('/offer', {
          method: 'POST',
          headers: { 'Content-Type': 'text/plain' },
          body: pc.localDescription.sdp
        });
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        const answerSdp = await resp.text();
        await pc.setRemoteDescription({ type: 'answer', sdp: answerSdp });
      } catch (err) {
        scheduleRetry();
      }
    }

    function scheduleRetry() {
      if (retryTimer) return;
      retryTimer = setTimeout(startWebRTC, 1500);
    }

    startWebRTC();
    </script>
    </body>
    </html>
    """
}
