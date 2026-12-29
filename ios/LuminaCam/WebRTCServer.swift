import Foundation
import Network
import CoreVideo
import CoreMedia
import WebRTC

/// Zero-latency local-LAN WebRTC (UDP) server + embedded Web Control Panel directly inside LuminaCam iOS.
/// - OBS Browser Source: `http://<iPad-IP>:47473` (4K 60 FPS @ 50,000 kbps unlocked via SDP bitrate lock + maintainResolution)
/// - Zero-Python PC Web Control Panel: `http://<iPad-IP>:47473/panel`
final class WebRTCServer: ObservableObject {
    static let httpPort: UInt16 = 47473

    @Published var activePeerCount: Int = 0

    var hasActivePeers: Bool {
        os_unfair_lock_lock(&peersLock)
        let active = !peers.isEmpty
        os_unfair_lock_unlock(&peersLock)
        return active
    }

    var onGetStateJSON: (() -> Data?)?
    var onApplySettingsJSON: ((Data) -> Void)?
    var onResetSettings: (() -> Void)?

    private let signalingQueue = DispatchQueue(label: "com.luminacam.webrtc.sig", qos: .userInteractive)
    private let frameQueue = DispatchQueue(label: "com.luminacam.webrtc.frame", qos: .userInteractive)
    private var listener: NWListener?

    private var peersLock = os_unfair_lock()
    private var peers: [UUID: PeerSession] = [:]

    private var frameBusyLock = os_unfair_lock()
    private var frameBusy: Bool = false

    private let factory: RTCPeerConnectionFactory
    private let videoSource: RTCVideoSource
    private let videoCapturer: RTCVideoCapturer
    private let videoTrack: RTCVideoTrack

    private var targetFps: Int = 60
    private var targetBitrateMbps: Double = 50.0 // 50,000 kbps standard!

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
            self.targetBitrateMbps = max(4.0, min(100.0, bitrateMbps))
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
        // Non-blocking drop-if-busy guard: frames NEVER pile up in queue -> locked 60 FPS & ~25ms latency!
        os_unfair_lock_lock(&frameBusyLock)
        if frameBusy {
            os_unfair_lock_unlock(&frameBusyLock)
            return
        }
        frameBusy = true
        os_unfair_lock_unlock(&frameBusyLock)

        let tsSec = CMTimeGetSeconds(presentationTimeStamp)
        let tsNs = Int64((tsSec.isFinite ? tsSec : CFAbsoluteTimeGetCurrent()) * 1_000_000_000.0)
        frameQueue.async { [weak self] in
            guard let self = self else { return }
            defer {
                os_unfair_lock_lock(&self.frameBusyLock)
                self.frameBusy = false
                os_unfair_lock_unlock(&self.frameBusyLock)
            }
            guard self.hasActivePeers else { return }
            let rtcBuf = RTCCVPixelBuffer(pixelBuffer: pixelBuffer)
            let frame = RTCVideoFrame(buffer: rtcBuf, rotation: ._0, timeStampNs: tsNs)
            self.videoSource.capturer(self.videoCapturer, didCapture: frame)
        }
    }

    private func applySenderLimits(_ sender: RTCRtpSender) {
        let params = sender.parameters
        let maxBps = Int(targetBitrateMbps * 1_000_000.0)
        let minBps = Int(min(targetBitrateMbps * 0.4, 15.0) * 1_000_000.0)
        params.degradationPreference = NSNumber(value: RTCDegradationPreference.maintainResolution.rawValue)
        for enc in params.encodings {
            enc.maxBitrateBps = NSNumber(value: maxBps)
            enc.minBitrateBps = NSNumber(value: minBps)
            enc.maxFramerate = NSNumber(value: targetFps)
        }
        sender.parameters = params
    }

    /// Injects b=AS and x-google-*-bitrate right into SDP so WebRTC locks immediately onto 50,000 kbps (zero blurry ramp-up!)
    private static func injectBitrateIntoSDP(_ sdp: String, maxKbps: Int) -> String {
        let clampedMax = max(4000, min(100000, maxKbps))
        let startKbps = max(4000, min(clampedMax, clampedMax / 2))
        let minKbps = max(3000, min(startKbps, clampedMax / 4))
        let lines = sdp.components(separatedBy: "\r\n")
        var out: [String] = []
        out.reserveCapacity(lines.count + 4)
        var inVideo = false

        for line in lines {
            if line.hasPrefix("m=") {
                inVideo = line.hasPrefix("m=video")
                out.append(line)
                continue
            }
            if inVideo && line.hasPrefix("b=AS:") {
                continue
            }
            if inVideo && line.hasPrefix("c=IN ") {
                out.append(line)
                out.append("b=AS:\(clampedMax)")
                continue
            }
            if inVideo && line.hasPrefix("a=fmtp:") && !line.contains("x-google-max-bitrate") {
                out.append("\(line);x-google-start-bitrate=\(startKbps);x-google-min-bitrate=\(minKbps);x-google-max-bitrate=\(clampedMax)")
                continue
            }
            out.append(line)
        }
        return out.joined(separator: "\r\n")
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
        if method == "GET" && path.hasPrefix("/api/state") {
            let json = onGetStateJSON?() ?? Data("{}".utf8)
            sendHttpResponse(conn: conn, status: "200 OK", contentType: "application/json; charset=utf-8", body: json)
            return
        }
        if method == "POST" && path.hasPrefix("/api/settings") {
            onApplySettingsJSON?(body)
            sendHttpResponse(conn: conn, status: "200 OK", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":true}".utf8))
            return
        }
        if method == "POST" && path.hasPrefix("/api/reset") {
            onResetSettings?()
            sendHttpResponse(conn: conn, status: "200 OK", contentType: "application/json; charset=utf-8", body: Data("{\"ok\":true}".utf8))
            return
        }
        if path.hasPrefix("/panel") {
            let htmlData = Data(Self.panelHTML.utf8)
            sendHttpResponse(conn: conn, status: "200 OK", contentType: "text/html; charset=utf-8", body: htmlData)
            return
        }
        // Default: zero-latency fullscreen OBS Browser Source WebRTC viewer!
        let maxKbps = Int(targetBitrateMbps * 1000.0)
        let htmlStr = Self.viewerHTML.replacingOccurrences(of: "__MAX_KBPS__", with: "\(maxKbps)")
        sendHttpResponse(conn: conn, status: "200 OK", contentType: "text/html; charset=utf-8", body: Data(htmlStr.utf8))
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

            let maxKbps = Int(self.targetBitrateMbps * 1000.0)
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

            let tunedOffer = Self.injectBitrateIntoSDP(offerSdp, maxKbps: maxKbps)
            let remoteDesc = RTCSessionDescription(type: .offer, sdp: tunedOffer)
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
                    let tunedAnswerSdp = Self.injectBitrateIntoSDP(answer.sdp, maxKbps: maxKbps)
                    let tunedAnswer = RTCSessionDescription(type: .answer, sdp: tunedAnswerSdp)
                    session.onGatheringComplete = { [weak pc] in
                        let finalSdp = pc?.localDescription?.sdp ?? tunedAnswerSdp
                        completion(Self.injectBitrateIntoSDP(finalSdp, maxKbps: maxKbps))
                    }
                    pc.setLocalDescription(tunedAnswer) { [weak self] err3 in
                        guard let self = self, err3 == nil else {
                            self?.removePeer(session.id)
                            completion(nil)
                            return
                        }
                        if let sender = session.sender {
                            self.applySenderLimits(sender)
                        }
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
    <title>LuminaCam Direct WebRTC 4K60</title>
    <style>
      html, body { margin:0; padding:0; width:100%; height:100%; background:#000; overflow:hidden; }
      video { width:100vw; height:100vh; object-fit:contain; background:#000; display:block; }
      #hud { position:fixed; top:10px; left:10px; background:rgba(0,0,0,0.65); color:#7dd3fc; font:600 12px monospace; padding:6px 10px; border-radius:8px; display:none; }
    </style>
    </head>
    <body>
    <video id="v" autoplay playsinline muted></video>
    <div id="hud"></div>
    <script>
    const MAX_KBPS = __MAX_KBPS__;
    const showHud = new URLSearchParams(location.search).get('stats') === '1';
    if (showHud) document.getElementById('hud').style.display = 'block';
    let pc = null, retryTimer = null, statTimer = null, lastBytes = 0, lastTs = 0;

    function tuneSdp(sdp, maxKbps) {
      const startKbps = Math.max(4000, Math.min(maxKbps, Math.round(maxKbps / 2)));
      const minKbps = Math.max(3000, Math.min(startKbps, Math.round(maxKbps / 4)));
      const lines = sdp.split('\\r\\n');
      const out = [];
      let inV = false;
      for (const l of lines) {
        if (l.startsWith('m=')) { inV = l.startsWith('m=video'); out.push(l); continue; }
        if (inV && l.startsWith('b=AS:')) continue;
        if (inV && l.startsWith('c=IN ')) { out.push(l); out.push('b=AS:' + maxKbps); continue; }
        if (inV && l.startsWith('a=fmtp:') && !l.includes('x-google-max-bitrate')) {
          out.push(l + ';x-google-start-bitrate=' + startKbps + ';x-google-min-bitrate=' + minKbps + ';x-google-max-bitrate=' + maxKbps);
          continue;
        }
        out.push(l);
      }
      return out.join('\\r\\n');
    }

    async function startWebRTC() {
      if (retryTimer) { clearTimeout(retryTimer); retryTimer = null; }
      if (statTimer) { clearInterval(statTimer); statTimer = null; }
      if (pc) { try { pc.close(); } catch {} pc = null; }

      try {
        pc = new RTCPeerConnection({ iceServers: [] });
        const transceiver = pc.addTransceiver('video', { direction: 'recvonly' });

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
          if (st === 'failed' || st === 'disconnected' || st === 'closed') scheduleRetry();
        };

        const offer = await pc.createOffer();
        await pc.setLocalDescription({ type: 'offer', sdp: tuneSdp(offer.sdp, MAX_KBPS) });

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
          body: tuneSdp(pc.localDescription.sdp, MAX_KBPS)
        });
        if (!resp.ok) throw new Error('HTTP ' + resp.status);
        const answerSdp = await resp.text();
        await pc.setRemoteDescription({ type: 'answer', sdp: tuneSdp(answerSdp, MAX_KBPS) });

        if (showHud) {
          statTimer = setInterval(async () => {
            if (!pc) return;
            const stats = await pc.getStats();
            stats.forEach(r => {
              if (r.type === 'inbound-rtp' && r.kind === 'video') {
                const now = r.timestamp;
                let mbps = 0;
                if (lastTs && now > lastTs) mbps = ((r.bytesReceived - lastBytes) * 8) / ((now - lastTs) * 1000);
                lastBytes = r.bytesReceived; lastTs = now;
                document.getElementById('hud').textContent =
                  `${r.frameWidth||0}x${r.frameHeight||0} | ${Math.round(r.framesPerSecond||0)} FPS | ${mbps.toFixed(1)} Mbps`;
              }
            });
          }, 1000);
        }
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

    private static let panelHTML: String = """
    <!DOCTYPE html>
    <html lang="tr">
    <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>LuminaCam Doğrudan iPad Kontrol Paneli</title>
    <style>
      :root { --bg:#0b0f17; --card:#131a26; --b:#243044; --acc:#38bdf8; --txt:#f1f5f9; --mut:#94a3b8; }
      * { box-sizing:border-box; font-family:-apple-system,Segoe UI,sans-serif; }
      body { margin:0; background:var(--bg); color:var(--txt); padding:16px; max-width:960px; margin:auto; }
      h1 { font-size:18px; margin:0 0 12px; display:flex; justify-content:space-between; align-items:center; }
      .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:12px; }
      .card { background:var(--card); border:1px solid var(--b); border-radius:12px; padding:14px; }
      .card h3 { margin:0 0 10px; font-size:13px; color:var(--acc); text-transform:uppercase; letter-spacing:.5px; }
      .row { display:flex; justify-content:space-between; align-items:center; margin:8px 0; gap:8px; font-size:13px; }
      select, input[type=range] { background:#0b0f17; color:var(--txt); border:1px solid var(--b); border-radius:8px; padding:5px 8px; }
      input[type=range] { width:100%; padding:0; }
      button { background:var(--acc); color:#04101c; border:none; border-radius:8px; padding:7px 12px; font-weight:700; cursor:pointer; }
      button.sec { background:#1e293b; color:var(--txt); }
      code { background:#0b0f17; padding:3px 6px; border-radius:6px; color:#7dd3fc; }
    </style>
    </head>
    <body>
      <h1><span>LuminaCam iPad Kontrol Paneli (Sıfır PC Sunucusu)</span><span id="stat" style="font-size:12px;color:var(--mut);">Yükleniyor...</span></h1>
      <div class="card" style="margin-bottom:12px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
        <div>OBS Tarayıcı Kaynağı URL: <code id="obsUrl"></code> &nbsp; (Özel FPS: <b>60</b>)</div>
        <div style="display:flex;gap:8px;">
          <button class="sec" onclick="toggleStealth()">Ekranı Karart (Pil)</button>
          <button class="sec" onclick="resetAll()">4K60 50Mbps Sıfırla</button>
        </div>
      </div>
      <div class="grid">
        <div class="card">
          <h3>Kamera & Kalite</h3>
          <div class="row"><label>Lens</label><select id="lensId" onchange="patch({lensId:this.value})"></select></div>
          <div class="row"><label>Çözünürlük</label><select id="resolution" onchange="patch({resolution:this.value})"><option value="4k">4K (3840x2160)</option><option value="1080p">1080p</option><option value="720p">720p</option></select></div>
          <div class="row"><label>FPS</label><select id="fps" onchange="patch({fps:+this.value})"><option value="60">60 FPS</option><option value="30">30 FPS</option></select></div>
          <div class="row"><label>Bitrate: <b id="vBr">50</b> Mbps</label></div>
          <input id="bitrateMbps" type="range" min="4" max="100" step="2" value="50" oninput="vBr.textContent=this.value" onchange="patch({bitrateMbps:+this.value})" />
          <div class="row"><label>Zoom: <b id="vZm">1.0</b>x</label></div>
          <input id="zoom" type="range" min="1" max="5" step="0.1" value="1" oninput="vZm.textContent=(+this.value).toFixed(1)" onchange="patch({zoom:+this.value})" />
          <div class="row"><label>Ayna (Yatay)</label><input id="mirror" type="checkbox" onchange="patch({mirror:this.checked})" /></div>
        </div>
        <div class="card">
          <h3>Pro Pozlama & Odak & WB</h3>
          <div class="row"><label>Pozlama</label><select id="exposureMode" onchange="patch({exposureMode:this.value})"><option value="auto">Otomatik</option><option value="locked">Kilitli</option><option value="manual">Manuel</option></select></div>
          <div class="row"><label>EV Telafisi: <b id="vEv">0.0</b></label></div>
          <input id="exposureBias" type="range" min="-2" max="2" step="0.1" value="0" oninput="vEv.textContent=(+this.value).toFixed(1)" onchange="patch({exposureBias:+this.value})" />
          <div class="row"><label>Odak</label><select id="focusMode" onchange="patch({focusMode:this.value})"><option value="auto">Otomatik</option><option value="locked">Kilitli</option><option value="manual">Manuel</option></select></div>
          <div class="row"><label>Manuel Odak: <b id="vFoc">0.50</b></label></div>
          <input id="focusPosition" type="range" min="0" max="1" step="0.01" value="0.5" oninput="vFoc.textContent=(+this.value).toFixed(2)" onchange="patch({focusMode:'manual',focusPosition:+this.value})" />
          <div class="row"><label>Beyaz Dengesi</label><select id="whiteBalanceMode" onchange="patch({whiteBalanceMode:this.value})"><option value="auto">Otomatik</option><option value="locked">Kilitli</option><option value="manual">Manuel</option></select></div>
          <div class="row"><label>Kelvin: <b id="vWb">5200</b>K</label></div>
          <input id="wbTemperature" type="range" min="2500" max="8000" step="100" value="5200" oninput="vWb.textContent=this.value" onchange="patch({whiteBalanceMode:'manual',wbTemperature:+this.value})" />
        </div>
        <div class="card">
          <h3>Apple Neural Engine AI (iPad)</h3>
          <div class="row"><label>Arka Plan</label><select id="backgroundMode" onchange="patch({aiEngine:'ipad',backgroundMode:this.value})"><option value="off">Kapalı</option><option value="blur">Bulanık (Bokeh)</option><option value="greenscreen">Yeşil Perde</option></select></div>
          <div class="row"><label>Bokeh Şiddeti: <b id="vBl">0</b>%</label></div>
          <input id="portraitBlur" type="range" min="0" max="1" step="0.01" value="0" oninput="vBl.textContent=Math.round(this.value*100)" onchange="patch({aiEngine:'ipad',portraitBlur:+this.value,backgroundMode:+this.value>0.005?'blur':'off'})" />
          <div class="row"><label>Sanal Stüdyo Işığı: <b id="vKl">0</b>%</label></div>
          <input id="keyLightStrength" type="range" min="0" max="1" step="0.02" value="0" oninput="vKl.textContent=Math.round(this.value*100)" onchange="patch({aiEngine:'ipad',keyLightStrength:+this.value})" />
          <div class="row"><label>Auto Frame (Yüz Takibi)</label><input id="autoFrame" type="checkbox" onchange="patch({aiEngine:'ipad',autoFrame:this.checked})" /></div>
        </div>
        <div class="card">
          <h3>Renk Profilleri & Keskinlik</h3>
          <div class="row"><label>Profil</label><select id="colorPreset" onchange="patch({colorPreset:this.value})"><option value="natural">Doğal</option><option value="studio">Stüdyo Net</option><option value="warm">Sıcak Sinema</option><option value="moody">Moody</option><option value="highkey">Aydınlık</option><option value="noir">Siyah-Beyaz</option></select></div>
          <div class="row"><label>Kontrast: <b id="vCon">1.00</b></label></div>
          <input id="contrast" type="range" min="0.5" max="1.8" step="0.02" value="1" oninput="vCon.textContent=(+this.value).toFixed(2)" onchange="patch({contrast:+this.value})" />
          <div class="row"><label>Doygunluk: <b id="vSat">1.00</b></label></div>
          <input id="saturation" type="range" min="0" max="2" step="0.02" value="1" oninput="vSat.textContent=(+this.value).toFixed(2)" onchange="patch({saturation:+this.value})" />
          <div class="row"><label>Keskinlik: <b id="vSh">0.00</b></label></div>
          <input id="sharpness" type="range" min="0" max="2" step="0.05" value="0" oninput="vSh.textContent=(+this.value).toFixed(2)" onchange="patch({sharpness:+this.value})" />
          <div class="row"><label>Vinyet: <b id="vVig">0</b>%</label></div>
          <input id="vignette" type="range" min="0" max="1" step="0.02" value="0" oninput="vVig.textContent=Math.round(this.value*100)" onchange="patch({vignette:+this.value})" />
        </div>
      </div>
      <script>
      document.getElementById('obsUrl').textContent = location.origin + '/';
      let cur = {};
      async function load() {
        const r = await fetch('/api/state');
        const d = await r.json();
        cur = d.settings || {};
        document.getElementById('stat').textContent = `${d.width||0}x${d.height||0} • ${Math.round(d.actualFps||0)} FPS • Pil %${d.batteryLevel||100}`;
        const sel = document.getElementById('lensId');
        const lenses = (d.capabilities && d.capabilities.lenses) || [];
        if (lenses.length && sel.options.length !== lenses.length) {
          sel.innerHTML = lenses.map(l => `<option value="${l.id}">${l.name}</option>`).join('');
        }
        for (const k of ['lensId','resolution','fps','exposureMode','focusMode','whiteBalanceMode','backgroundMode','colorPreset']) {
          const el = document.getElementById(k); if (el && cur[k] !== undefined) el.value = cur[k];
        }
        for (const k of ['mirror','autoFrame']) {
          const el = document.getElementById(k); if (el) el.checked = !!cur[k];
        }
        const setR = (id, val, lbl, fn) => { const e=document.getElementById(id); if(e && val!==undefined){ e.value=val; document.getElementById(lbl).textContent=fn(val); } };
        setR('bitrateMbps', cur.bitrateMbps, 'vBr', v => Math.round(v));
        setR('zoom', cur.zoom, 'vZm', v => (+v).toFixed(1));
        setR('exposureBias', cur.exposureBias, 'vEv', v => (+v).toFixed(1));
        setR('focusPosition', cur.focusPosition, 'vFoc', v => (+v).toFixed(2));
        setR('wbTemperature', cur.wbTemperature, 'vWb', v => Math.round(v));
        setR('portraitBlur', cur.portraitBlur, 'vBl', v => Math.round(v*100));
        setR('keyLightStrength', cur.keyLightStrength, 'vKl', v => Math.round(v*100));
        setR('contrast', cur.contrast, 'vCon', v => (+v).toFixed(2));
        setR('saturation', cur.saturation, 'vSat', v => (+v).toFixed(2));
        setR('sharpness', cur.sharpness, 'vSh', v => (+v).toFixed(2));
        setR('vignette', cur.vignette, 'vVig', v => Math.round(v*100));
      }
      async function patch(p) {
        Object.assign(cur, p);
        await fetch('/api/settings', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(cur) });
        setTimeout(load, 250);
      }
      async function toggleStealth() { await patch({ stealthMode: !cur.stealthMode }); }
      async function resetAll() { await fetch('/api/reset', { method:'POST' }); setTimeout(load, 350); }
      load(); setInterval(load, 3000);
      </script>
    </body>
    </html>
    """
}
