from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import paho.mqtt.client as mqtt

from config import (
    ALIYUN_ACCESS_KEY_ID,
    ALIYUN_ACCESS_KEY_SECRET,
    ALIYUN_APPKEY,
    ALIYUN_SECURITY_TOKEN,
)
from udp_opus import ReceiverConfig

try:
    from opuslib import Decoder as OpusDecoder
except Exception as exc:  # pragma: no cover
    OpusDecoder = None
    OPUS_IMPORT_ERROR = exc
else:
    OPUS_IMPORT_ERROR = None


@dataclass
class DumpState:
    session_id: str
    started_at: float
    opus_path: Path
    pcm_path: Path
    wav_path: Path
    mp3_path: Path
    opus_fh: object
    pcm_fh: object
    packets: int = 0
    decode_errors: int = 0
    dropped: int = 0
    seq_last: Optional[int] = None


class UdpOpusToMp3:
    def __init__(self, cfg: ReceiverConfig, output_dir: Path, bitrate: str = "64k") -> None:
        self.cfg = cfg
        self.output_dir = output_dir
        self.bitrate = bitrate

        self._udp: Optional[socket.socket] = None
        self._mqtt: Optional[mqtt.Client] = None
        self._decoder = None

        self._active = False
        self._finalize_at = 0.0
        self._last_packet_ts = 0.0
        self._state: Optional[DumpState] = None

    def _log(self, msg: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def setup(self) -> None:
        if OpusDecoder is None:
            raise RuntimeError(
                "opuslib not available. install: pip install opuslib\n"
                f"import error: {OPUS_IMPORT_ERROR}"
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._udp.bind((self.cfg.udp_host, self.cfg.udp_port))
        self._udp.setblocking(False)
        self._log(f"udp listening on {self.cfg.udp_host}:{self.cfg.udp_port}")

        self._mqtt = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        if self.cfg.mqtt_username:
            self._mqtt.username_pw_set(self.cfg.mqtt_username, self.cfg.mqtt_password)
        self._mqtt.on_connect = self._on_mqtt_connect
        self._mqtt.on_message = self._on_mqtt_message
        self._mqtt.connect(self.cfg.mqtt_host, self.cfg.mqtt_port, keepalive=60)
        self._log(f"mqtt connecting to {self.cfg.mqtt_host}:{self.cfg.mqtt_port}")

    def close(self) -> None:
        if self._mqtt is not None:
            self._mqtt.disconnect()
            self._mqtt = None
        if self._udp is not None:
            self._udp.close()
            self._udp = None

        if self._state is not None:
            self._close_state_files(self._state)
            self._state = None

    def tick(self) -> Optional[Path]:
        if self._mqtt is not None:
            self._mqtt.loop(timeout=0.01)

        self._drain_udp(max_packets=64)

        if self._active and self._last_packet_ts > 0:
            if time.time() - self._last_packet_ts > self.cfg.session_timeout_sec:
                self._finalize_at = time.time()

        if self._finalize_at > 0 and time.time() >= self._finalize_at:
            self._finalize_at = 0.0
            return self._finish_session()

        return None

    def _on_mqtt_connect(self, client: mqtt.Client, _userdata, _flags, reason_code, _properties=None) -> None:
        result, mid = client.subscribe(self.cfg.mqtt_control_topic, qos=1)
        self._log(
            f"mqtt connected reason_code={reason_code}, subscribe topic={self.cfg.mqtt_control_topic} result={result} mid={mid}"
        )

    def _on_mqtt_message(self, _client: mqtt.Client, _userdata, msg: mqtt.MQTTMessage) -> None:
        raw = msg.payload.decode("utf-8", errors="replace")
        self._log(f"mqtt message topic={msg.topic} payload={raw}")

        try:
            payload = json.loads(raw)
        except Exception as exc:
            self._log(f"mqtt payload json decode failed: {exc}")
            return

        cmd = str(payload.get("cmd") or "").strip().lower()
        sid = str(payload.get("session_id") or "").strip() or None

        if cmd == "start":
            self._start_session(sid)
        elif cmd == "stop":
            if self._active and (sid is None or sid == self._state.session_id if self._state else False):
                self._finalize_at = time.time() + max(0.0, self.cfg.stop_grace_sec)

    def _start_session(self, session_id: Optional[str]) -> None:
        if self._active:
            self._log("new start received while active; finalizing previous session first")
            self._finish_session()

        sid = session_id or uuid.uuid4().hex[:12]
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = self.output_dir / f"{stamp}-{sid}"

        opus_path = base.with_suffix(".opus.bin")
        pcm_path = base.with_suffix(".pcm")
        wav_path = base.with_suffix(".wav")
        mp3_path = base.with_suffix(".mp3")

        opus_fh = open(opus_path, "wb")
        pcm_fh = open(pcm_path, "wb")

        self._decoder = OpusDecoder(self.cfg.sample_rate, self.cfg.channels)
        self._state = DumpState(
            session_id=sid,
            started_at=time.time(),
            opus_path=opus_path,
            pcm_path=pcm_path,
            wav_path=wav_path,
            mp3_path=mp3_path,
            opus_fh=opus_fh,
            pcm_fh=pcm_fh,
        )
        self._active = True
        self._last_packet_ts = 0.0
        self._finalize_at = 0.0
        self._log(f"session started sid={sid}")

    def _recv_one(self) -> Optional[bytes]:
        assert self._udp is not None
        try:
            data, _ = self._udp.recvfrom(2048)
            return data
        except BlockingIOError:
            return None

    def _drain_udp(self, max_packets: int) -> None:
        if not self._active or self._state is None:
            return

        for _ in range(max_packets):
            pkt = self._recv_one()
            if pkt is None:
                break
            self._handle_packet(pkt)

    def _handle_packet(self, packet: bytes) -> None:
        if not packet or self._state is None:
            return

        payload = packet
        seq = None

        if self.cfg.use_packet_header:
            hb = int(self.cfg.packet_header_bytes)
            if len(packet) <= hb:
                return
            if hb >= 4:
                seq = int.from_bytes(packet[0:4], byteorder="big", signed=False)
            payload = packet[hb:]

        st = self._state
        if seq is not None:
            if st.seq_last is not None:
                expected = (st.seq_last + 1) & 0xFFFFFFFF
                if seq != expected:
                    if seq > st.seq_last:
                        st.dropped += seq - st.seq_last - 1
                    else:
                        st.dropped += 1
            st.seq_last = seq

        st.opus_fh.write(payload)

        try:
            if self._decoder is None:
                raise RuntimeError("decoder not ready")
            try:
                pcm = self._decoder.decode(payload, int(self.cfg.frame_samples), False)
            except TypeError:
                pcm = self._decoder.decode(payload, int(self.cfg.frame_samples))
        except Exception:
            st.decode_errors += 1
            return

        if not pcm:
            st.decode_errors += 1
            return

        st.pcm_fh.write(pcm)
        st.packets += 1
        self._last_packet_ts = time.time()

    def _close_state_files(self, st: DumpState) -> None:
        try:
            st.opus_fh.flush()
            st.opus_fh.close()
        except Exception:
            pass
        try:
            st.pcm_fh.flush()
            st.pcm_fh.close()
        except Exception:
            pass

    def _finish_session(self) -> Optional[Path]:
        st = self._state
        self._active = False
        self._state = None
        self._decoder = None

        if st is None:
            return None

        self._close_state_files(st)

        pcm_size = st.pcm_path.stat().st_size if st.pcm_path.exists() else 0
        if pcm_size == 0:
            self._log(
                f"session finish sid={st.session_id} with empty pcm, packets={st.packets}, decode_errors={st.decode_errors}, dropped={st.dropped}"
            )
            return None

        self._pcm_to_wav(st.pcm_path, st.wav_path)
        mp3_ok = self._wav_to_mp3(st.wav_path, st.mp3_path)

        self._log(
            "session finished "
            f"sid={st.session_id} packets={st.packets} decode_errors={st.decode_errors} dropped={st.dropped} "
            f"pcm_bytes={pcm_size} mp3={'ok' if mp3_ok else 'failed'} path={st.mp3_path if mp3_ok else st.wav_path}"
        )

        return st.mp3_path if mp3_ok else st.wav_path

    def _pcm_to_wav(self, pcm_path: Path, wav_path: Path) -> None:
        pcm_bytes = pcm_path.read_bytes()
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(int(self.cfg.channels))
            wf.setsampwidth(2)
            wf.setframerate(int(self.cfg.sample_rate))
            wf.writeframes(pcm_bytes)

    def _wav_to_mp3(self, wav_path: Path, mp3_path: Path) -> bool:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self._log("ffmpeg not found in PATH, skip mp3 conversion")
            return False

        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-codec:a",
            "libmp3lame",
            "-b:a",
            self.bitrate,
            str(mp3_path),
        ]
        try:
            subprocess.run(cmd, check=True)
            return mp3_path.exists() and mp3_path.stat().st_size > 0
        except Exception as exc:
            self._log(f"ffmpeg convert failed: {exc}")
            return False


def build_cfg_from_existing() -> ReceiverConfig:
    return ReceiverConfig(
        udp_port=5004,
        mqtt_host="47.111.183.100",
        mqtt_control_topic="audio/control/esp32",
        aliyun_appkey=ALIYUN_APPKEY,
        aliyun_access_key_id=ALIYUN_ACCESS_KEY_ID,
        aliyun_access_key_secret=ALIYUN_ACCESS_KEY_SECRET,
        aliyun_security_token=ALIYUN_SECURITY_TOKEN,
        mqtt_username="ubuntu",
        mqtt_password="75334893",
        use_vad=False,
        sample_rate=16000,
        channels=1,
        frame_samples=960,
        use_packet_header=True,
        packet_header_bytes=8,
        session_timeout_sec=3.0,
        stop_grace_sec=0.3,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Receive UDP Opus and dump to MP3 (MQTT start/stop controlled).")
    p.add_argument("--out-dir", default="records", help="output directory")
    p.add_argument("--bitrate", default="64k", help="mp3 bitrate, e.g. 64k/96k/128k")
    p.add_argument("--no-mqtt", action="store_true", help="start one immediate session without mqtt control")
    p.add_argument("--duration", type=float, default=10.0, help="when --no-mqtt, max seconds to capture")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = build_cfg_from_existing()

    worker = UdpOpusToMp3(cfg=cfg, output_dir=Path(args.out_dir), bitrate=args.bitrate)
    worker.setup()

    if args.no_mqtt:
        worker._start_session(session_id=f"manual-{uuid.uuid4().hex[:8]}")
        deadline = time.time() + max(0.5, args.duration)
        try:
            while time.time() < deadline:
                worker.tick()
                time.sleep(0.01)
        finally:
            worker._finish_session()
            worker.close()
        return

    print("udp-opus2mp3 ready. waiting mqtt start/stop...")
    try:
        while True:
            out = worker.tick()
            if out is not None:
                print(f"OUTPUT: {out}")
            time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        worker.close()


if __name__ == "__main__":
    main()
