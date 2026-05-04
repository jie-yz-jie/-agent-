from __future__ import annotations

import json
import socket
import time
import uuid
from dataclasses import dataclass
from typing import Optional

import paho.mqtt.client as mqtt

from asr import AliyunAsrSession, create_asr_client


@dataclass
class ReceiverConfig:
    udp_host: str = "0.0.0.0"
    udp_port: int = 5004
    use_packet_header: bool = True
    packet_header_bytes: int = 8
    frame_samples: int = 960
    sample_rate: int = 16000
    channels: int = 1

    mqtt_host: str = "127.0.0.1"
    mqtt_port: int = 1883
    mqtt_username: Optional[str] = None
    mqtt_password: Optional[str] = None
    mqtt_control_topic: str = "audio/control/esp32"

    aliyun_appkey: Optional[str] = None
    aliyun_token: Optional[str] = None
    aliyun_access_key_id: Optional[str] = None
    aliyun_access_key_secret: Optional[str] = None
    aliyun_security_token: Optional[str] = None
    aliyun_endpoint: str = "https://nls-gateway-cn-shanghai.aliyuncs.com/stream/v1/asr"
    use_vad: bool = True
    chunk_bytes: int = 4000

    # If no stop command arrives, auto-stop after silence timeout.
    session_timeout_sec: float = 3.0
    # Wait a little after stop command to absorb final UDP packets.
    stop_grace_sec: float = 0.3


class RealtimeOpusAsrReceiver:
    """
    Two-step usage:
      1) receiver.setup(config)
      2) call receiver.tick() repeatedly; returns text when a session finishes.

    MQTT control payload examples:
      {"cmd":"start", "session_id":"abc"}
      {"cmd":"stop",  "session_id":"abc"}
    """

    def __init__(self) -> None:
        self.cfg: Optional[ReceiverConfig] = None
        self._udp: Optional[socket.socket] = None
        self._mqtt: Optional[mqtt.Client] = None
        self._asr_client = None
        self._asr_session: Optional[AliyunAsrSession] = None

        self._active = False
        self._session_id: Optional[str] = None
        self._last_packet_ts = 0.0
        self._need_finalize = False
        self._finalize_at = 0.0

        self._udp_packets_total = 0

    def _log(self, message: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {message}")

    def setup(self, cfg: ReceiverConfig) -> None:
        self.cfg = cfg
        self._setup_asr_client()
        self._setup_udp()
        self._setup_mqtt()

    def close(self) -> None:
        if self._mqtt is not None:
            self._mqtt.disconnect()
            self._mqtt = None

        if self._udp is not None:
            self._udp.close()
            self._udp = None

    def tick(self) -> Optional[str]:
        if self.cfg is None:
            raise RuntimeError("call setup() first")

        if self._mqtt is not None:
            self._mqtt.loop(timeout=0.01)

        self._drain_udp_packets(max_packets=32)

        if self._finalize_at > 0 and time.time() >= self._finalize_at:
            self._need_finalize = True
            self._finalize_at = 0.0

        if self._active and self._last_packet_ts > 0:
            if time.time() - self._last_packet_ts > self.cfg.session_timeout_sec:
                self._need_finalize = True

        if self._need_finalize:
            return self._finalize_session()

        return None

    # ---------- setup internals ----------

    def _setup_asr_client(self) -> None:
        assert self.cfg is not None
        self._asr_client = create_asr_client(
            appkey=self.cfg.aliyun_appkey,
            token=self.cfg.aliyun_token,
            access_key_id=self.cfg.aliyun_access_key_id,
            access_key_secret=self.cfg.aliyun_access_key_secret,
            security_token=self.cfg.aliyun_security_token,
            endpoint=self.cfg.aliyun_endpoint,
            default_use_vad=self.cfg.use_vad,
        )

    def _setup_udp(self) -> None:
        assert self.cfg is not None
        self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._udp.bind((self.cfg.udp_host, self.cfg.udp_port))
        self._udp.setblocking(False)

    def _setup_mqtt(self) -> None:
        assert self.cfg is not None

        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        if self.cfg.mqtt_username:
            client.username_pw_set(self.cfg.mqtt_username, self.cfg.mqtt_password)

        client.on_connect = self._on_mqtt_connect
        client.on_message = self._on_mqtt_message

        self._log(f"mqtt connecting to {self.cfg.mqtt_host}:{self.cfg.mqtt_port}")
        client.connect(self.cfg.mqtt_host, self.cfg.mqtt_port, keepalive=60)
        self._mqtt = client

    # ---------- mqtt ----------

    def _on_mqtt_connect(
        self,
        client: mqtt.Client,
        _userdata,
        _flags,
        reason_code,
        _properties=None,
    ) -> None:
        assert self.cfg is not None
        self._log(f"mqtt connected reason_code={reason_code}")
        result, mid = client.subscribe(self.cfg.mqtt_control_topic, qos=1)
        self._log(
            f"mqtt subscribe topic={self.cfg.mqtt_control_topic} result={result} mid={mid}"
        )

    def _on_mqtt_message(self, _client: mqtt.Client, _userdata, msg: mqtt.MQTTMessage) -> None:
        raw = msg.payload.decode("utf-8", errors="replace")
        self._log(f"mqtt message topic={msg.topic} payload={raw}")
        try:
            payload = json.loads(raw)
        except Exception as exc:
            self._log(f"mqtt payload json decode failed: {exc}")
            return

        cmd = (payload.get("cmd") or "").lower().strip()
        sid = str(payload.get("session_id") or "").strip() or None
        self._log(f"mqtt command cmd={cmd} session_id={sid}")

        if cmd == "start":
            self._start_session(sid)
        elif cmd == "stop":
            if sid is None or sid == self._session_id:
                assert self.cfg is not None
                self._finalize_at = time.time() + max(0.0, self.cfg.stop_grace_sec)

    # ---------- session ----------

    def _start_session(self, session_id: Optional[str]) -> None:
        self._active = True
        self._need_finalize = False
        self._session_id = session_id or uuid.uuid4().hex[:12]

        self._last_packet_ts = 0.0
        self._finalize_at = 0.0
        assert self.cfg is not None
        assert self._asr_client is not None
        self._asr_session = self._asr_client.start_session(
            codec="opus",
            sample_rate=self.cfg.sample_rate,
            channels=self.cfg.channels,
            frame_samples=self.cfg.frame_samples,
            use_packet_header=self.cfg.use_packet_header,
            packet_header_bytes=self.cfg.packet_header_bytes,
            use_vad=self.cfg.use_vad,
        )


    def _finalize_session(self) -> Optional[str]:
        self._need_finalize = False
        self._active = False
        if self._asr_session is None:
            return ""
        text = self._asr_session.finish()
        self._asr_session = None
        return text

    # ---------- udp / opus ----------

    def _drain_udp_packets(self, max_packets: int) -> None:
        if not self._active or self._udp is None:
            return

        for _ in range(max_packets):
            packet = self._recv_one_packet()
            if packet is None:
                break
            self._handle_packet(packet)

    def _recv_one_packet(self) -> Optional[bytes]:
        assert self._udp is not None
        try:
            data, _addr = self._udp.recvfrom(2048)
            return data
        except BlockingIOError:
            return None

    def _handle_packet(self, data: bytes) -> None:
        if not data:
            return

        self._udp_packets_total += 1
        if self._asr_session is None:
            return
        self._asr_session.push_opus(data)
        self._last_packet_ts = time.time()
        if self._finalize_at > 0 and self.cfg is not None:
            self._finalize_at = time.time() + max(0.0, self.cfg.stop_grace_sec)

    # ---------- optional helpers ----------

    def stats(self) -> dict:
        session_stats = {}
        if self._asr_session is not None:
            session_stats = self._asr_session.stats()
        return {
            "active": self._active,
            "session_id": self._session_id,
            "udp_packets_total": self._udp_packets_total,
            "asr_session": session_stats,
        }


if __name__ == "__main__":
    cfg = ReceiverConfig(
        udp_port=5004,
        mqtt_host="47.111.183.100",
        mqtt_control_topic="audio/control/esp32",
        use_vad=True,
        mqtt_username="ubuntu",
        mqtt_password="75334893",
    )

    receiver = RealtimeOpusAsrReceiver()
    receiver.setup(cfg)
    print("receiver ready")

    try:
        while True:
            text = receiver.tick()
            if text is not None:
                print("ASR:", text)
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        receiver.close()
