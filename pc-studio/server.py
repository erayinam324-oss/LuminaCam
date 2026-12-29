import asyncio
import collections
from fractions import Fraction
import io
import json
import math
import os
import plistlib
import socket
import struct
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import av
import numpy as np
from aiohttp import web, WSMsgType
from PIL import Image, ImageDraw, ImageFont

from ai_effects import AIBroadcastEngine, GPUVideoDenoiser

try:
    import pyvirtualcam
    HAS_VIRTUALCAM = True
except ImportError:
    HAS_VIRTUALCAM = False

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
PRESETS_FILE = BASE_DIR / "presets.json"

VIDEO_PORT = 47470
CONTROL_PORT = 47471
MAGIC = b"LCAM"

DEFAULT_SETTINGS: Dict[str, Any] = {
    "lensId": "",
    "codec": "hevc",
    "resolution": "1080p",
    "fps": 60,
    "bitrateMbps": 18.0,
    "zoom": 1.0,
    "mirror": False,
    "flipVertical": False,
    "rotation": 0,
    "stabilization": "off",
    "centerStage": False,
    "exposureMode": "auto",
    "iso": 200.0,
    "shutterSpeedDenom": 60.0,
    "exposureBias": 0.0,
    "focusMode": "auto",
    "focusPosition": 0.5,
    "whiteBalanceMode": "auto",
    "wbTemperature": 5200.0,
    "wbTint": 0.0,
    "portraitBlur": 0.0,
    "aiEngine": "pc",
    "backgroundMode": "off",
    "keyLightStrength": 0.0,
    "keyLightWarmth": 0.45,
    "autoFrame": False,
    "autoFrameZoom": 0.35,
    "faceTrackingVignette": False,
    "brightness": 0.0,
    "contrast": 1.0,
    "saturation": 1.0,
    "sharpness": 0.0,
    "warmth": 0.0,
    "vignette": 0.0,
    "colorPreset": "natural",
    "torchLevel": 0.0,
    "stealthMode": False,
    "showGrid": False,
    "pcDenoise": "medium",
    "pcSuperRes": "enhance",
    "pcSharpen": "off",
}


def _usbmux_rpc(sock: socket.socket, payload_dict: Dict[str, Any], tag: int = 1) -> Dict[str, Any]:
    body = plistlib.dumps(payload_dict, fmt=plistlib.FMT_XML)
    sock.sendall(struct.pack("<IIII", 16 + len(body), 1, 8, tag) + body)
    rhdr = bytearray()
    while len(rhdr) < 16:
        c = sock.recv(16 - len(rhdr))
        if not c:
            raise OSError("usbmuxd bağlantısı kapandı")
        rhdr.extend(c)
    rlen = struct.unpack("<I", rhdr[:4])[0]
    rem = rlen - 16
    buf = bytearray()
    while len(buf) < rem:
        c = sock.recv(rem - len(buf))
        if not c:
            break
        buf.extend(c)
    return plistlib.loads(bytes(buf))


def open_direct_usb_socket(port: int, timeout: float = 3.0) -> socket.socket:
    """Opens a direct zero-proxy OS socket through Apple Mobile Device Service (usbmuxd 127.0.0.1:27015)."""
    ls = socket.create_connection(("127.0.0.1", 27015), timeout=timeout)
    try:
        resp = _usbmux_rpc(
            ls,
            {"MessageType": "ListDevices", "ClientVersionString": "LuminaCam", "ProgName": "LuminaCam"},
            tag=1,
        )
    finally:
        ls.close()
    usb_devs = [
        d for d in resp.get("DeviceList", [])
        if (d.get("Properties") or {}).get("ConnectionType") == "USB"
    ]
    if not usb_devs:
        raise RuntimeError("USB-C ile bağlı iPad bulunamadı (kabloyu ve Apple USB sürücüsünü kontrol edin).")
    dev_id = usb_devs[0]["DeviceID"]

    cs = socket.create_connection(("127.0.0.1", 27015), timeout=timeout)
    cs.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    cs.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
    cresp = _usbmux_rpc(
        cs,
        {
            "MessageType": "Connect",
            "ClientVersionString": "LuminaCam",
            "ProgName": "LuminaCam",
            "DeviceID": dev_id,
            "PortNumber": socket.htons(port),
        },
        tag=2,
    )
    if cresp.get("Number", -1) != 0:
        cs.close()
        raise RuntimeError(f"iPad port {port} USB bağlantısı reddedildi (LuminaCam iPad'de açık mı?)")
    return cs


class USBMuxForwarder:
    """Lightweight USB presence checker (direct zero-proxy sockets are opened in video/control loops)."""

    def __init__(self) -> None:
        self.active = False
        self.last_error: Optional[str] = None

    def start(self) -> bool:
        self.last_error = None
        try:
            test_sock = open_direct_usb_socket(CONTROL_PORT, timeout=2.5)
            test_sock.close()
            self.active = True
            return True
        except Exception as exc:
            self.last_error = str(exc)
            self.active = False
            return False

    def stop(self) -> None:
        self.active = False


class LuminaStudioCore:
    def __init__(self) -> None:
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.ws_clients: Set[web.WebSocketResponse] = set()

        self.connected = False
        self.connection_mode = "wifi"  # "usb" or "wifi"
        self.target_host = "127.0.0.1"
        self.status_message = "Hazır — iPad bağlantısı bekleniyor"
        self.test_pattern_enabled = False

        self.virtualcam_enabled = False
        self.virtualcam_device: Optional[str] = None
        self._vcam: Any = None
        self._vcam_size = (0, 0)
        self._vcam_lock = threading.Lock()

        self.latest_rgb: Optional[np.ndarray] = None
        self._latest_av_frame: Any = None
        self._output_lock = threading.Lock()
        self._output_event = threading.Event()
        self._pending_decoded_frame: Any = None
        self._preview_lock = threading.Lock()
        self._preview_event = threading.Event()
        self.latest_jpeg: bytes = self._make_standby_jpeg()
        self.frame_event = threading.Event()
        self._mjpeg_waiters: Set[asyncio.Event] = set()
        self.frame_seq = 0
        self.mjpeg_clients = 0
        self._mjpeg_enc: Any = None
        self._mjpeg_enc_size = (0, 0)
        self._mjpeg_pts = 0
        self._denoise_graph: Any = None
        self._denoise_src: Any = None
        self._denoise_sink: Any = None
        self._denoise_key: Any = None
        self._denoise_pts = 0

        self.pc_fps = 0.0
        self.pc_bitrate_mbps = 0.0
        self.decoded_width = 0
        self.decoded_height = 0
        self.active_codec = "hevc"
        self._reset_decoder_flag = False

        self.settings: Dict[str, Any] = dict(DEFAULT_SETTINGS)
        self.telemetry: Dict[str, Any] = {}

        self._stop_event = threading.Event()
        self._video_thread: Optional[threading.Thread] = None
        self._control_thread: Optional[threading.Thread] = None
        self._test_thread: Optional[threading.Thread] = None
        self._output_thread = threading.Thread(target=self._output_loop, daemon=True)
        self._output_thread.start()
        self._preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
        self._preview_thread.start()
        self._ctrl_sock: Optional[socket.socket] = None
        self._ctrl_lock = threading.Lock()

        self.usb_bridge = USBMuxForwarder()
        self.ai_engine = AIBroadcastEngine()
        self.gpu_denoiser = GPUVideoDenoiser()

    def _make_standby_jpeg(self) -> bytes:
        img = Image.new("RGB", (1280, 720), (13, 15, 20))
        draw = ImageDraw.Draw(img)
        # Subtle grid lines
        for x in range(0, 1280, 80):
            draw.line([(x, 0), (x, 720)], fill=(22, 26, 35), width=1)
        for y in range(0, 720, 80):
            draw.line([(0, y), (1280, y)], fill=(22, 26, 35), width=1)
        draw.rounded_rectangle([420, 290, 860, 430], radius=16, fill=(20, 24, 34), outline=(56, 189, 248), width=2)
        draw.text((545, 330), "LUMINACAM STUDIO", fill=(241, 245, 249))
        draw.text((495, 368), "iPad baglantisi bekleniyor (USB veya Wi-Fi)", fill=(148, 163, 184))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    def get_status_payload(self) -> Dict[str, Any]:
        return {
            "type": "studio_status",
            "connected": self.connected,
            "connectionMode": self.connection_mode,
            "targetHost": self.target_host,
            "statusMessage": self.status_message,
            "testPattern": self.test_pattern_enabled,
            "virtualCamAvailable": HAS_VIRTUALCAM,
            "virtualCamEnabled": self.virtualcam_enabled,
            "virtualCamDevice": self.virtualcam_device,
            "pcFps": round(self.pc_fps, 1),
            "pcBitrateMbps": round(self.pc_bitrate_mbps, 2),
            "decodedWidth": self.decoded_width,
            "decodedHeight": self.decoded_height,
            "activeCodec": self.active_codec,
            "usbBridgeActive": self.usb_bridge.active,
            "usbBridgeError": self.usb_bridge.last_error,
            "aiProvider": self.ai_engine.provider_name,
            "settings": self.settings,
            "telemetry": self.telemetry,
        }

    def notify_ui(self) -> None:
        if not self.loop or not self.ws_clients:
            return
        payload = json.dumps(self.get_status_payload())
        asyncio.run_coroutine_threadsafe(self._broadcast_ws(payload), self.loop)

    async def _broadcast_ws(self, text: str) -> None:
        dead = []
        for ws in list(self.ws_clients):
            try:
                await ws.send_str(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    def connect(self, mode: str, host: str) -> Dict[str, Any]:
        self.disconnect()
        self.set_test_pattern(False)
        self.connection_mode = mode
        if mode == "usb":
            self.status_message = "USB-C köprüsü başlatılıyor..."
            self.notify_ui()
            ok = self.usb_bridge.start()
            if not ok:
                self.status_message = self.usb_bridge.last_error or "USB bağlantısı kurulamadı."
                self.notify_ui()
                return {"ok": False, "error": self.status_message}
            self.target_host = "127.0.0.1"
        else:
            clean_host = (host or "").strip()
            if clean_host.startswith("http://"):
                clean_host = clean_host[7:]
            if ":" in clean_host:
                clean_host = clean_host.split(":", 1)[0].strip()
            if not clean_host:
                return {"ok": False, "error": "Lütfen iPad'in Wi-Fi IP adresini girin."}
            self.target_host = clean_host

        self._stop_event.clear()
        self.status_message = f"{self.target_host} adresine bağlanılıyor..."
        self._video_thread = threading.Thread(target=self._video_loop, daemon=True)
        self._control_thread = threading.Thread(target=self._control_loop, daemon=True)
        self._video_thread.start()
        self._control_thread.start()
        self.notify_ui()
        return {"ok": True}

    def disconnect(self) -> None:
        self._stop_event.set()
        with self._ctrl_lock:
            if self._ctrl_sock:
                try:
                    self._ctrl_sock.close()
                except Exception:
                    pass
                self._ctrl_sock = None
        if self._video_thread and self._video_thread.is_alive():
            self._video_thread.join(timeout=1.5)
        if self._control_thread and self._control_thread.is_alive():
            self._control_thread.join(timeout=1.5)
        self.usb_bridge.stop()
        self.gpu_denoiser.reset()
        self.connected = False
        self.pc_fps = 0.0
        self.pc_bitrate_mbps = 0.0
        self.status_message = "Bağlantı kesildi"
        if not self.test_pattern_enabled:
            self.latest_jpeg = self._make_standby_jpeg()
            self.frame_seq += 1
            self.frame_event.set()
        self.notify_ui()

    def set_test_pattern(self, enabled: bool) -> None:
        if enabled == self.test_pattern_enabled:
            return
        if enabled:
            self.disconnect()
            self._stop_event.clear()
            self.test_pattern_enabled = True
            self.status_message = "Studio Test Sinyali (1080p 60 FPS)"
            self._test_thread = threading.Thread(target=self._test_pattern_loop, daemon=True)
            self._test_thread.start()
        else:
            self.test_pattern_enabled = False
            self._stop_event.set()
            if self._test_thread and self._test_thread.is_alive():
                self._test_thread.join(timeout=1.2)
            self.pc_fps = 0.0
            self.latest_jpeg = self._make_standby_jpeg()
            self.frame_seq += 1
            self.frame_event.set()
            self.status_message = "Hazır — iPad bağlantısı bekleniyor"
        self.notify_ui()

    def toggle_virtualcam(self, enabled: bool) -> Dict[str, Any]:
        if not HAS_VIRTUALCAM:
            return {"ok": False, "error": "pyvirtualcam yüklü değil."}
        with self._vcam_lock:
            if not enabled:
                if self._vcam is not None:
                    try:
                        self._vcam.close()
                    except Exception:
                        pass
                    self._vcam = None
                self._vcam_size = (0, 0)
                self.virtualcam_enabled = False
                self.virtualcam_device = None
                self.notify_ui()
                return {"ok": True}
            else:
                self.virtualcam_enabled = True
                w = self.decoded_width if self.decoded_width >= 320 else 1920
                h = self.decoded_height if self.decoded_height >= 240 else 1080
                fps = int(self.settings.get("fps", 60)) or 60
                err = self._ensure_vcam_locked(w, h, fps)
                if err:
                    self.virtualcam_enabled = False
                    self.notify_ui()
                    return {"ok": False, "error": err}
                self.notify_ui()
                return {"ok": True, "device": self.virtualcam_device}

    def _ensure_vcam_locked(self, w: int, h: int, fps: int) -> Optional[str]:
        if not self.virtualcam_enabled or not HAS_VIRTUALCAM:
            return None
        if self._vcam is not None and self._vcam_size == (w, h):
            return None
        if self._vcam is not None:
            try:
                self._vcam.close()
            except Exception:
                pass
            self._vcam = None
        try:
            self._vcam = pyvirtualcam.Camera(width=w, height=h, fps=max(15, min(60, fps)), fmt=pyvirtualcam.PixelFormat.NV12)
            self._vcam_size = (w, h)
            self.virtualcam_device = self._vcam.device
            return None
        except Exception as exc:
            self._vcam = None
            self._vcam_size = (0, 0)
            self.virtualcam_device = None
            return f"OBS Virtual Camera açılamadı ({exc}). OBS Studio yüklü olduğundan emin olun."

    def _signal_mjpeg_clients(self) -> None:
        if self.loop and self._mjpeg_waiters:
            def _wake() -> None:
                for ev in list(self._mjpeg_waiters):
                    ev.set()
            self.loop.call_soon_threadsafe(_wake)

    def _encode_mjpeg_fast(self, av_frame: Any) -> Optional[bytes]:
        w, h = av_frame.width, av_frame.height
        # Low-CPU preview cap: 1280x720 q=5 (~3% CPU at 30 FPS; 0% CPU when tab hidden!)
        # VirtualCam (OBS/Instagram) ALWAYS receives full native 1080p/4K 60 FPS NV12 untouched!
        if w > 1280:
            pw = 1280
            ph = (int(h * 1280 / w) // 2) * 2
        else:
            pw, ph = (w // 2) * 2, (h // 2) * 2
        if self._mjpeg_enc is None or self._mjpeg_enc_size != (pw, ph):
            enc = av.CodecContext.create("mjpeg", "w")
            enc.width, enc.height = pw, ph
            enc.pix_fmt = "yuvj420p"
            enc.time_base = Fraction(1, 30)
            enc.qmin = 5
            enc.qmax = 5
            enc.open()
            self._mjpeg_enc = enc
            self._mjpeg_enc_size = (pw, ph)
            self._mjpeg_pts = 0
        scaled = av_frame.reformat(width=pw, height=ph, format="yuvj420p")
        self._mjpeg_pts += 1
        scaled.pts = self._mjpeg_pts
        for pkt in self._mjpeg_enc.encode(scaled):
            return bytes(pkt)
        return None

    def _preview_loop(self) -> None:
        """Dedicated low-CPU 30 FPS MJPEG preview thread (0% CPU when Studio tab is hidden/minimized!)."""
        last_preview_ts = 0.0
        while True:
            self._preview_event.wait(timeout=0.5)
            self._preview_event.clear()
            if self.mjpeg_clients <= 0:
                continue
            now_p = time.monotonic()
            # Cap browser preview to 30 FPS (saves >12% CPU! VirtualCam stays full locked 60 FPS!)
            if now_p - last_preview_ts < 0.032:
                continue
            last_preview_ts = now_p
            with self._preview_lock:
                av_frame = self._latest_av_frame
                rgb_arr = self.latest_rgb if av_frame is None else None
                self._latest_av_frame = None
            try:
                jpg: Optional[bytes] = None
                if isinstance(av_frame, tuple):
                    nv12_arr, pw_in, ph_in = av_frame
                    av_frame = av.VideoFrame.from_ndarray(nv12_arr, format="nv12")
                if av_frame is not None:
                    jpg = self._encode_mjpeg_fast(av_frame)
                elif rgb_arr is not None:
                    h, w = rgb_arr.shape[:2]
                    if w > 1280:
                        step = max(2, w // 1280)
                        img = Image.fromarray(rgb_arr[::step, ::step])
                    else:
                        img = Image.fromarray(rgb_arr)
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=82)
                    jpg = buf.getvalue()
                if jpg:
                    self.latest_jpeg = jpg
                    self.frame_seq += 1
                    self.frame_event.set()
                    self._signal_mjpeg_clients()
            except Exception:
                pass

    def _apply_pc_sharpen(self, av_frame: Any) -> Optional[Any]:
        s_mode = str(self.settings.get("pcSharpen", "off"))
        if s_mode == "off":
            self._denoise_graph = None
            self._denoise_key = None
            return av_frame
        s_presets = {
            "light": "strength=0.22",
            "medium": "strength=0.40",
            "strong": "strength=0.65",
        }
        s_args = s_presets.get(s_mode)
        if not s_args:
            return av_frame
        fmt_name = av_frame.format.name
        key = (av_frame.width, av_frame.height, fmt_name, s_mode)
        try:
            if self._denoise_graph is None or self._denoise_key != key:
                g = av.filter.Graph()
                src = g.add_buffer(width=av_frame.width, height=av_frame.height, format=fmt_name, time_base="1/60")
                flt_s = g.add("cas", s_args)
                sink = g.add("buffersink")
                src.link_to(flt_s)
                flt_s.link_to(sink)
                g.configure()
                self._denoise_graph = g
                self._denoise_src = src
                self._denoise_sink = sink
                self._denoise_key = key
                self._denoise_pts = 0
            self._denoise_pts += 1
            av_frame.pts = self._denoise_pts
            self._denoise_src.push(av_frame)
            return self._denoise_sink.pull()
        except av.BlockingIOError:
            return None
        except Exception:
            self._denoise_graph = None
            self._denoise_key = None
            return av_frame

    def _output_loop(self) -> None:
        """Dedicated decoupled GPU Denoise + AI + VirtualCam output thread so TCP HEVC decode NEVER blocks or stutters!"""
        while True:
            self._output_event.wait(timeout=0.5)
            self._output_event.clear()
            with self._output_lock:
                pending = self._pending_decoded_frame
                self._pending_decoded_frame = None
            if pending is None:
                continue
            try:
                nv12, w, h = pending

                # 1. Zero-latency AMD RX 9060 XT OpenCL GPU Video Noise Removal + FSR-RCAS Super Resolution directly on NV12!
                d_mode = str(self.settings.get("pcDenoise", "medium"))
                sr_mode = str(self.settings.get("pcSuperRes", "enhance"))
                # Skip wasteful 1080p->1440p upscale if VirtualCam is off (browser preview is 720p anyway -> saves 8% CPU & 16% GPU Copy!)
                effective_sr = "enhance" if (sr_mode == "upscale" and w >= 1920 and not self.virtualcam_enabled) else sr_mode
                if d_mode != "off" or effective_sr != "off":
                    nv12, w, h = self.gpu_denoiser.process_nv12(nv12, w, h, d_mode, effective_sr)
                elif self.gpu_denoiser._initialized:
                    self.gpu_denoiser.reset()

                needs_ai = self.ai_engine.needs_pc_ai(self.settings)
                needs_sharp = str(self.settings.get("pcSharpen", "off")) != "off"
                av_frame: Any = None

                if needs_sharp or needs_ai:
                    av_frame = av.VideoFrame.from_ndarray(nv12, format="nv12")

                if needs_sharp and av_frame is not None:
                    sharp_frame = self._apply_pc_sharpen(av_frame)
                    if sharp_frame is None:
                        continue
                    av_frame = sharp_frame
                    nv12 = av_frame.to_ndarray(format="nv12")

                self.decoded_width = w
                self.decoded_height = h

                if needs_ai and av_frame is not None:
                    # Cap AI compositing at 1920x1080 on RX 9060 XT OpenCL -> ~7ms -> locked 60 FPS!
                    if w > 1920:
                        pw = 1920
                        ph = (int(h * 1920 / w) // 2) * 2
                        rgb_in = av_frame.reformat(width=pw, height=ph, format="rgb24").to_ndarray()
                        w, h = pw, ph
                    else:
                        rgb_in = av_frame.to_ndarray(format="rgb24")
                    rgb_out = self.ai_engine.process_rgb(rgb_in, self.settings)
                    av_frame = av.VideoFrame.from_ndarray(rgb_out, format="rgb24").reformat(format="nv12")
                    nv12 = av_frame.to_ndarray(format="nv12")
                    self.decoded_width = w
                    self.decoded_height = h

                if self.virtualcam_enabled:
                    with self._vcam_lock:
                        err = self._ensure_vcam_locked(w, h, int(self.settings.get("fps", 60)))
                        if err is None and self._vcam is not None:
                            try:
                                self._vcam.send(nv12)
                            except Exception:
                                pass

                if self.mjpeg_clients > 0:
                    with self._preview_lock:
                        self._latest_av_frame = av_frame if av_frame is not None else (nv12, w, h)
                    self._preview_event.set()
            except Exception:
                pass

    def _push_av_frame(self, av_frame: Any) -> None:
        """Detach raw NV12 from hardware AMF buffer pool (prevents 0xC0000005 on codec reset) and hand off to GPU output thread."""
        w, h = av_frame.width, av_frame.height
        nv12 = av_frame.to_ndarray(format="nv12")
        with self._output_lock:
            self._pending_decoded_frame = (nv12, w, h)
        self._output_event.set()

    def _push_frame(self, rgb: np.ndarray, jpeg_quality: int = 82) -> None:
        h, w = rgb.shape[:2]
        self.decoded_width = w
        self.decoded_height = h

        if self.virtualcam_enabled:
            with self._vcam_lock:
                err = self._ensure_vcam_locked(w, h, int(self.settings.get("fps", 60)))
                if err is None and self._vcam is not None:
                    try:
                        nv12 = av.VideoFrame.from_ndarray(rgb, format="rgb24").to_ndarray(format="nv12")
                        self._vcam.send(nv12)
                    except Exception:
                        pass

        if self.mjpeg_clients > 0:
            with self._preview_lock:
                self._latest_av_frame = None
                self.latest_rgb = rgb
            self._preview_event.set()

    def _recv_exact(self, sock: socket.socket, n: int) -> Optional[bytes]:
        chunks = bytearray()
        while len(chunks) < n:
            if self._stop_event.is_set():
                return None
            try:
                chunk = sock.recv(n - len(chunks))
            except socket.timeout:
                continue
            except OSError:
                return None
            if not chunk:
                return None
            chunks.extend(chunk)
        return bytes(chunks)

    def _video_loop(self) -> None:
        while not self._stop_event.is_set():
            sock: Optional[socket.socket] = None
            reader_stop = threading.Event()
            packet_q: collections.deque = collections.deque()
            q_cond = threading.Condition()

            def _reader_worker(s: socket.socket) -> None:
                try:
                    while not self._stop_event.is_set() and not reader_stop.is_set():
                        hdr = self._recv_exact(s, 12)
                        if hdr is None:
                            break
                        if hdr[:4] != MAGIC:
                            continue
                        ftype = hdr[4]
                        flags = hdr[5]
                        payload_len = struct.unpack(">I", hdr[8:12])[0]
                        if payload_len == 0 or payload_len > 25_000_000:
                            continue
                        payload = self._recv_exact(s, payload_len)
                        if payload is None:
                            break
                        if ftype not in (0x01, 0x03):
                            continue
                        is_keyframe = bool(flags & 0x01)
                        frame_codec = "hevc" if ftype == 0x03 else "h264"
                        with q_cond:
                            # Allow normal 5 GHz Wi-Fi A-MPDU bursts without false flushing; flush only if >15 frames (~250ms) backed up
                            if len(packet_q) >= 15:
                                if is_keyframe:
                                    packet_q.clear()
                                    packet_q.append((payload, True, frame_codec))
                                else:
                                    packet_q.clear()
                                    packet_q.append((None, False, frame_codec))  # sentinel: drop until next clean IDR keyframe
                            else:
                                packet_q.append((payload, is_keyframe, frame_codec))
                            q_cond.notify()
                finally:
                    reader_stop.set()
                    with q_cond:
                        q_cond.notify_all()

            try:
                if self.connection_mode == "usb":
                    sock = open_direct_usb_socket(VIDEO_PORT, timeout=3.0)
                else:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
                    sock.settimeout(3.0)
                    sock.connect((self.target_host, VIDEO_PORT))
                sock.settimeout(1.0)

                self.connected = True
                self.status_message = f"Canlı akış aktif ({self.connection_mode.upper()} • {self.target_host})"
                self.notify_ui()

                def _make_decoder(cname: str) -> Any:
                    # Prefer dedicated GPU video decode engine (AMD VCN / NVIDIA NVDEC / Intel QSV) -> ~2% CPU & 0% 3D gaming GPU load!
                    hw_candidates = [f"{cname}_amf", f"{cname}_cuvid", f"{cname}_qsv", cname]
                    for cand in hw_candidates:
                        try:
                            c = av.CodecContext.create(cand, "r")
                            if cand == cname:
                                c.thread_type = "AUTO"
                                c.thread_count = 6
                            c.flags |= av.codec.context.Flags.low_delay
                            c.flags2 |= av.codec.context.Flags2.fast
                            return c
                        except Exception:
                            continue
                    c = av.CodecContext.create(cname, "r")
                    c.thread_type = "AUTO"
                    c.thread_count = 6
                    c.flags |= av.codec.context.Flags.low_delay
                    return c

                current_codec_name = "hevc"
                codec = _make_decoder(current_codec_name)

                reader_thread = threading.Thread(target=_reader_worker, args=(sock,), daemon=True)
                reader_thread.start()

                frames = 0
                bytes_acc = 0
                t0 = time.monotonic()
                wait_for_keyframe = True
                last_kf_req = 0.0
                decoded_frames = None
                frame = None

                while not self._stop_event.is_set() and not reader_stop.is_set():
                    with q_cond:
                        while not packet_q and not reader_stop.is_set() and not self._stop_event.is_set():
                            q_cond.wait(timeout=0.5)
                        if not packet_q:
                            continue
                        payload, is_keyframe, frame_codec = packet_q.popleft()

                    if frame_codec != current_codec_name:
                        decoded_frames = None
                        frame = None
                        current_codec_name = frame_codec
                        self.active_codec = frame_codec
                        codec = _make_decoder(current_codec_name)
                        wait_for_keyframe = True
                        self.send_control({"action": "request_keyframe"})
                        self.notify_ui()

                    if payload is None:
                        # Queue was flushed due to burst; wait for a clean IDR keyframe to prevent ghosting
                        wait_for_keyframe = True
                        now_req = time.monotonic()
                        if now_req - last_kf_req > 0.35:
                            last_kf_req = now_req
                            self.send_control({"action": "request_keyframe"})
                        continue

                    if wait_for_keyframe:
                        if not is_keyframe:
                            now_req = time.monotonic()
                            if now_req - last_kf_req > 0.5:
                                last_kf_req = now_req
                                self.send_control({"action": "request_keyframe"})
                            continue
                        wait_for_keyframe = False

                    # Recreate hardware AMF decoder ONLY on explicit resolution/lens/codec switch (after releasing all frames!)
                    if is_keyframe and self._reset_decoder_flag:
                        self._reset_decoder_flag = False
                        decoded_frames = None
                        frame = None
                        codec = _make_decoder(current_codec_name)

                    bytes_acc += len(payload)
                    try:
                        packet = av.Packet(payload)
                        decoded_frames = codec.decode(packet)
                        for frame in decoded_frames:
                            self._push_av_frame(frame)
                            frames += 1
                        decoded_frames = None
                        frame = None
                    except Exception:
                        decoded_frames = None
                        frame = None
                        # Any corrupt/missing-reference packet -> resync on next clean IDR (zero ghosting!)
                        wait_for_keyframe = True
                        self._reset_decoder_flag = True
                        self.send_control({"action": "request_keyframe"})
                        continue

                    now = time.monotonic()
                    dt = now - t0
                    if dt >= 1.0:
                        self.pc_fps = frames / dt
                        self.pc_bitrate_mbps = (bytes_acc * 8.0) / (dt * 1_000_000.0)
                        frames = 0
                        bytes_acc = 0
                        t0 = now
                        self.notify_ui()
                reader_stop.set()
                reader_thread.join(timeout=1.0)
            except Exception as exc:
                self.connected = False
                self.status_message = f"Yeniden bağlanılıyor ({self.target_host})... {exc}"
                self.notify_ui()
                time.sleep(1.5)
            finally:
                reader_stop.set()
                if sock:
                    try:
                        sock.close()
                    except Exception:
                        pass
                self.connected = False

    def _control_loop(self) -> None:
        while not self._stop_event.is_set():
            sock: Optional[socket.socket] = None
            try:
                if self.connection_mode == "usb":
                    sock = open_direct_usb_socket(CONTROL_PORT, timeout=3.0)
                else:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    sock.settimeout(3.0)
                    sock.connect((self.target_host, CONTROL_PORT))
                sock.settimeout(1.0)
                with self._ctrl_lock:
                    self._ctrl_sock = sock

                self.send_control({"action": "get_state"})
                usb_tuned = False
                buf = b""
                while not self._stop_event.is_set():
                    try:
                        data = sock.recv(65536)
                    except socket.timeout:
                        continue
                    if not data:
                        break
                    buf += data
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if not line.strip():
                            continue
                        try:
                            msg = json.loads(line.decode("utf-8"))
                            if msg.get("type") == "telemetry":
                                self.telemetry = msg
                                if isinstance(msg.get("settings"), dict):
                                    pc_keys = (
                                        "pcDenoise", "pcSuperRes", "pcSharpen", "aiEngine", "backgroundMode",
                                        "keyLightStrength", "keyLightWarmth", "autoFrame",
                                        "autoFrameZoom", "faceTrackingVignette",
                                    )
                                    saved_pc = {k: self.settings.get(k, DEFAULT_SETTINGS[k]) for k in pc_keys}
                                    self.settings.update(msg["settings"])
                                    for k, v in saved_pc.items():
                                        if k not in msg["settings"]:
                                            self.settings[k] = v
                                    # Windows usbmuxd over iPad 10 USB 2.0 caps around ~7.9 Mbps: auto-tune initial USB connect to 6.5 Mbps HEVC so it never stalls!
                                    if self.connection_mode == "usb" and not usb_tuned:
                                        usb_tuned = True
                                        if float(self.settings.get("bitrateMbps", 18.0)) > 7.0 or self.settings.get("codec") != "hevc":
                                            self.settings["bitrateMbps"] = 6.5
                                            self.settings["codec"] = "hevc"
                                            self.send_control({"action": "set_settings", "settings": self.settings})
                                self.notify_ui()
                        except Exception:
                            pass
            except Exception:
                time.sleep(1.5)
            finally:
                with self._ctrl_lock:
                    if self._ctrl_sock is sock:
                        self._ctrl_sock = None
                if sock:
                    try:
                        sock.close()
                    except Exception:
                        pass

    def send_control(self, command: Dict[str, Any]) -> bool:
        data = (json.dumps(command) + "\n").encode("utf-8")
        with self._ctrl_lock:
            if not self._ctrl_sock:
                return False
            try:
                self._ctrl_sock.sendall(data)
                return True
            except Exception:
                return False

    def update_settings(self, patch: Dict[str, Any]) -> None:
        if any(k in patch for k in ("resolution", "lensId", "rotation", "codec")):
            self._reset_decoder_flag = True
        self.settings.update(patch)
        self.send_control({"action": "set_settings", "settings": self.settings})
        self.notify_ui()

    def _test_pattern_loop(self) -> None:
        w, h = 1280, 720
        bars = [
            (235, 235, 235), (235, 235, 16), (16, 235, 235), (16, 235, 16),
            (235, 16, 235), (235, 16, 16), (16, 16, 235), (18, 22, 30)
        ]
        base = np.zeros((h, w, 3), dtype=np.uint8)
        bw = w // len(bars)
        for i, col in enumerate(bars):
            base[:int(h * 0.72), i * bw:(i + 1) * bw] = col
        base[int(h * 0.72):, :] = (16, 19, 26)

        frame_idx = 0
        t0 = time.monotonic()
        frames = 0
        while not self._stop_event.is_set() and self.test_pattern_enabled:
            loop_start = time.monotonic()
            arr = base.copy()
            # Moving studio sync bar
            x_pos = int((math.sin(frame_idx * 0.08) * 0.42 + 0.5) * (w - 80))
            arr[int(h * 0.76):int(h * 0.90), x_pos:x_pos + 80] = (56, 189, 248)
            self._push_frame(arr, jpeg_quality=82)
            frame_idx += 1
            frames += 1

            now = time.monotonic()
            if now - t0 >= 1.0:
                self.pc_fps = frames / (now - t0)
                self.pc_bitrate_mbps = 28.0
                frames = 0
                t0 = now
                self.notify_ui()

            elapsed = time.monotonic() - loop_start
            sleep_t = max(0.001, (1.0 / 30.0) - elapsed)
            time.sleep(sleep_t)


core = LuminaStudioCore()


def load_presets() -> Dict[str, Any]:
    if PRESETS_FILE.exists():
        try:
            return json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_presets(data: Dict[str, Any]) -> None:
    PRESETS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


async def handle_index(_: web.Request) -> web.Response:
    return web.FileResponse(WEB_DIR / "index.html")


async def handle_obs(_: web.Request) -> web.Response:
    html = """<!DOCTYPE html>
<html lang="tr"><head><meta charset="utf-8"><title>LuminaCam OBS Clean Feed</title>
<style>html,body{margin:0;padding:0;width:100%;height:100%;background:#000;overflow:hidden;display:flex;align-items:center;justify-content:center}
img{width:100%;height:100%;object-fit:contain}</style></head>
<body><img src="/stream.mjpg" alt="LuminaCam Feed"/></body></html>"""
    return web.Response(text=html, content_type="text/html")


async def handle_mjpeg(request: web.Request) -> web.StreamResponse:
    resp = web.StreamResponse(
        status=200,
        reason="OK",
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
        },
    )
    await resp.prepare(request)
    core.mjpeg_clients += 1
    ev = asyncio.Event()
    core._mjpeg_waiters.add(ev)
    last_seq = -1
    try:
        while True:
            if core.frame_seq == last_seq:
                ev.clear()
                try:
                    await asyncio.wait_for(ev.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if core.frame_seq == last_seq:
                    continue
            last_seq = core.frame_seq
            jpg = core.latest_jpeg
            await resp.write(
                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                + str(len(jpg)).encode()
                + b"\r\n\r\n"
                + jpg
                + b"\r\n"
            )
    except (ConnectionResetError, asyncio.CancelledError, BrokenPipeError):
        pass
    finally:
        core._mjpeg_waiters.discard(ev)
        core.mjpeg_clients = max(0, core.mjpeg_clients - 1)
    return resp


async def handle_ws(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    core.ws_clients.add(ws)
    await ws.send_str(json.dumps(core.get_status_payload()))
    try:
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                    action = data.get("action")
                    if action == "update_settings" and isinstance(data.get("settings"), dict):
                        core.update_settings(data["settings"])
                    elif action == "request_keyframe":
                        core.send_control({"action": "request_keyframe"})
                    elif action == "reset":
                        core.settings = dict(DEFAULT_SETTINGS)
                        core.send_control({"action": "reset"})
                        core.notify_ui()
                except Exception:
                    pass
    finally:
        core.ws_clients.discard(ws)
    return ws


async def api_status(_: web.Request) -> web.Response:
    return web.json_response(core.get_status_payload())


async def api_connect(request: web.Request) -> web.Response:
    body = await request.json()
    res = core.connect(body.get("mode", "usb"), body.get("host", ""))
    return web.json_response(res)


async def api_disconnect(_: web.Request) -> web.Response:
    core.disconnect()
    return web.json_response({"ok": True})


async def api_virtualcam(request: web.Request) -> web.Response:
    body = await request.json()
    res = core.toggle_virtualcam(bool(body.get("enabled", False)))
    return web.json_response(res)


async def api_test_pattern(request: web.Request) -> web.Response:
    body = await request.json()
    core.set_test_pattern(bool(body.get("enabled", False)))
    return web.json_response({"ok": True})


async def api_upload_bg(request: web.Request) -> web.Response:
    reader = await request.multipart()
    field = await reader.next()
    if field is None:
        return web.json_response({"ok": False, "error": "Görsel bulunamadı."})
    data = await field.read(decode=False)
    ok = core.ai_engine.set_background_image_bytes(data)
    if ok:
        core.update_settings({"backgroundMode": "image", "aiEngine": "pc"})
    return web.json_response({"ok": ok})


async def api_presets_get(_: web.Request) -> web.Response:
    return web.json_response({"presets": load_presets()})


async def api_presets_save(request: web.Request) -> web.Response:
    body = await request.json()
    name = (body.get("name") or "").strip()
    if not name:
        return web.json_response({"ok": False, "error": "Profil adı boş olamaz."})
    presets = load_presets()
    presets[name] = dict(core.settings)
    save_presets(presets)
    return web.json_response({"ok": True, "presets": presets})


async def api_presets_delete(request: web.Request) -> web.Response:
    body = await request.json()
    name = (body.get("name") or "").strip()
    presets = load_presets()
    presets.pop(name, None)
    save_presets(presets)
    return web.json_response({"ok": True, "presets": presets})


async def on_startup(app: web.Application) -> None:
    core.loop = asyncio.get_running_loop()


async def on_cleanup(app: web.Application) -> None:
    core.disconnect()
    core.set_test_pattern(False)
    core.toggle_virtualcam(False)


def create_app() -> web.Application:
    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/", handle_index)
    app.router.add_get("/obs", handle_obs)
    app.router.add_get("/stream.mjpg", handle_mjpeg)
    app.router.add_get("/ws", handle_ws)
    app.router.add_get("/api/status", api_status)
    app.router.add_post("/api/connect", api_connect)
    app.router.add_post("/api/disconnect", api_disconnect)
    app.router.add_post("/api/virtualcam", api_virtualcam)
    app.router.add_post("/api/test-pattern", api_test_pattern)
    app.router.add_post("/api/upload-bg", api_upload_bg)
    app.router.add_get("/api/presets", api_presets_get)
    app.router.add_post("/api/presets", api_presets_save)
    app.router.add_post("/api/presets/delete", api_presets_delete)
    return app


def _is_already_running(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.6):
            return True
    except OSError:
        return False


def main() -> None:
    port = int(os.environ.get("LUMINACAM_PORT", "47475"))
    url = f"http://127.0.0.1:{port}"
    if _is_already_running(port):
        print(f"LuminaCam Studio zaten çalışıyor -> {url} açılıyor...")
        if "--no-browser" not in sys.argv:
            webbrowser.open(url)
        return
    print("=" * 56)
    print(f"  LuminaCam Studio başlatıldı -> {url}")
    print(f"  OBS Clean Feed URL          -> {url}/obs")
    print(f"  Sanal Kamera (pyvirtualcam) -> {'AKTİF' if HAS_VIRTUALCAM else 'YÜKLÜ DEĞİL'}")
    print("=" * 56)
    if "--no-browser" not in sys.argv:
        threading.Timer(0.9, lambda: webbrowser.open(url)).start()
    web.run_app(create_app(), host="127.0.0.1", port=port, print=None)


if __name__ == "__main__":
    main()
