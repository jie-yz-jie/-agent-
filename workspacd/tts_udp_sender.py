from __future__ import annotations 

import argparse
import socket
import struct
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Tuple


MAGIC = 0x585A
TYPE_HELLO = 0x01
TYPE_AUDIO = 0x02
TYPE_HEARTBEAT = 0x03
TYPE_OPUS_UPLOAD = 0x04
TYPE_OPUS_END = 0x05
FLAGS = 0x00

SAMPLE_RATE = 16000
CHANNELS = 1
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 320
SAMPLE_WIDTH = 2
PCM_BYTES_PER_FRAME = FRAME_SAMPLES * CHANNELS * SAMPLE_WIDTH  # 640
HEADER_STRUCT = struct.Struct(">HBBII")


ClientAddr = Tuple[str, int]


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def parse_packet(data: bytes) -> Optional[tuple[int, int, int, int, bytes]]:
    if len(data) < HEADER_STRUCT.size:
        return None

    magic, packet_type, flags, seq, timestamp_samples = HEADER_STRUCT.unpack_from(data)
    if magic != MAGIC:
        return None

    return packet_type, flags, seq, timestamp_samples, data[HEADER_STRUCT.size :]


def make_packet(
    packet_type: int,
    seq: int,
    timestamp_samples: int,
    payload: bytes = b"",
) -> bytes:
    return HEADER_STRUCT.pack(
        MAGIC,
        packet_type,
        FLAGS,
        seq & 0xFFFFFFFF,
        timestamp_samples & 0xFFFFFFFF,
    ) + payload


def create_opus_encoder():
    try:
        import opuslib
        from opuslib import Encoder
    except Exception as exc:
        raise RuntimeError(
            "opuslib is required for server-side Opus encoding. "
            "Install it with: pip install opuslib"
        ) from exc

    application_audio = getattr(opuslib, "APPLICATION_AUDIO", 2049)
    encoder = Encoder(SAMPLE_RATE, CHANNELS, application_audio)

    # Bitrate is intentionally modest for ESP32 playback and Wi-Fi debugging.
    try:
        encoder.bitrate = 24000
    except Exception:
        pass

    return encoder


def iter_pcm_frames(pcm_data: bytes):
    for offset in range(0, len(pcm_data), PCM_BYTES_PER_FRAME):
        frame = pcm_data[offset : offset + PCM_BYTES_PER_FRAME]
        if len(frame) < PCM_BYTES_PER_FRAME:
            frame += b"\x00" * (PCM_BYTES_PER_FRAME - len(frame))
        yield frame


def transcribe_upload_session(session: Any) -> str:
    return session.finish().strip()


def synthesize_text_to_pcm_bytes(text: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmpdir:
        from tts import synthesize_to_pcm_sync

        pcm_path = Path(tmpdir) / "tts.pcm"
        _log("synthesizing TTS to 16k mono PCM...")
        synthesize_to_pcm_sync(text, pcm_path)
        return pcm_path.read_bytes()


class TtsUdpSender:
    def __init__(self, host: str, port: int, asr_client: Optional[Any] = None) -> None:
        self.host = host
        self.port = port
        self.asr_client = asr_client
        self.sock: Optional[socket.socket] = None
        self.client_addr: Optional[ClientAddr] = None
        self.upload_session: Optional[Any] = None
        self.upload_frames = 0
        self.seq = 0
        self.timestamp_samples = 0

    def open(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.host, self.port))
        self.sock.settimeout(0.2)
        _log(f"UDP server listening on {self.host}:{self.port}")

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def wait_for_client(self) -> ClientAddr:
        if self.sock is None:
            raise RuntimeError("call open() first")

        _log("waiting ESP32 hello/heartbeat...")
        while True:
            try:
                data, addr = self.sock.recvfrom(2048)
            except socket.timeout:
                continue

            parsed = parse_packet(data)
            if parsed is None:
                _log(f"ignore non-protocol packet from {addr}, bytes={len(data)}")
                continue

            packet_type, flags, seq, timestamp_samples, payload = parsed
            if packet_type in (TYPE_HELLO, TYPE_HEARTBEAT):
                self.client_addr = addr
                name = "hello" if packet_type == TYPE_HELLO else "heartbeat"
                _log(
                    f"client {name} from {addr[0]}:{addr[1]} "
                    f"flags={flags} seq={seq} ts={timestamp_samples} payload={len(payload)}"
                )
                return addr

            _log(f"ignore packet type=0x{packet_type:02X} from {addr}")

    def drain_control_packets(self) -> None:
        if self.sock is None:
            raise RuntimeError("call open() first")

        old_timeout = self.sock.gettimeout()
        self.sock.settimeout(0.0)
        while True:
            try:
                data, addr = self.sock.recvfrom(2048)
            except (BlockingIOError, socket.timeout):
                self.sock.settimeout(old_timeout)
                return

            parsed = parse_packet(data)
            if parsed is None:
                continue

            packet_type, _flags, seq, timestamp_samples, _payload = parsed
            if packet_type in (TYPE_HELLO, TYPE_HEARTBEAT):
                self.client_addr = addr
                name = "hello" if packet_type == TYPE_HELLO else "heartbeat"
                _log(
                    f"refresh client by {name} from {addr[0]}:{addr[1]} "
                    f"seq={seq} ts={timestamp_samples}"
                )

    def start_upload_session(self) -> None:
        if self.asr_client is None:
            raise RuntimeError("ASR client is not configured")

        self.upload_session = self.asr_client.start_session(
            codec="opus",
            sample_rate=SAMPLE_RATE,
            channels=CHANNELS,
            frame_samples=FRAME_SAMPLES,
            use_packet_header=False,
            packet_header_bytes=0,
            use_vad=False,
            audio_format="pcm",
        )
        self.upload_frames = 0
        _log("started ESP32 opus upload session")

    def handle_packet(self, data: bytes, addr: ClientAddr) -> Optional[str]:
        parsed = parse_packet(data)
        if parsed is None:
            _log(f"ignore non-protocol packet from {addr}, bytes={len(data)}")
            return None

        packet_type, flags, seq, timestamp_samples, payload = parsed

        if packet_type in (TYPE_HELLO, TYPE_HEARTBEAT):
            self.client_addr = addr
            name = "hello" if packet_type == TYPE_HELLO else "heartbeat"
            _log(
                f"client {name} from {addr[0]}:{addr[1]} "
                f"flags={flags} seq={seq} ts={timestamp_samples} payload={len(payload)}"
            )
            return None

        if packet_type == TYPE_OPUS_UPLOAD:
            self.client_addr = addr
            if self.upload_session is None:
                self.start_upload_session()

            self.upload_session.push_opus(payload)
            self.upload_frames += 1
            if self.upload_frames % 50 == 0:
                _log(f"received upload opus frames={self.upload_frames}")
            return None

        if packet_type == TYPE_OPUS_END:
            self.client_addr = addr
            if self.upload_session is None:
                _log("received opus_end without active upload session")
                return None

            session = self.upload_session
            self.upload_session = None
            frames = self.upload_frames
            self.upload_frames = 0

            _log(f"opus upload ended, frames={frames}, running ASR...")
            try:
                _log(f"upload session stats: {session.stats()}")
            except Exception as exc:
                _log(f"upload session stats unavailable: {exc}")
            text = transcribe_upload_session(session)
            _log(f"ASR: {text!r}")
            return text

        _log(f"ignore packet type=0x{packet_type:02X} from {addr}")
        return None

    def tick(self) -> Optional[str]:
        if self.sock is None:
            raise RuntimeError("call open() first")

        try:
            data, addr = self.sock.recvfrom(2048)
        except socket.timeout:
            return None

        return self.handle_packet(data, addr)

    def receive_text(self) -> str:
        while True:
            text = self.tick()
            if text:
                return text

    def send_text(self, text: str) -> None:
        if self.sock is None:
            raise RuntimeError("call open() first")
        if self.client_addr is None:
            self.wait_for_client()
        if self.client_addr is None:
            raise RuntimeError("no ESP32 client address")

        pcm_data = synthesize_text_to_pcm_bytes(text)

        encoder = create_opus_encoder()
        frame_count = 0
        next_send_at = time.monotonic()

        _log(f"sending TTS audio to {self.client_addr[0]}:{self.client_addr[1]}")
        for pcm_frame in iter_pcm_frames(pcm_data):
            self.drain_control_packets()
            if self.client_addr is None:
                raise RuntimeError("client address disappeared")

            opus_payload = encoder.encode(pcm_frame, FRAME_SAMPLES)
            packet = make_packet(TYPE_AUDIO, self.seq, self.timestamp_samples, opus_payload)
            self.sock.sendto(packet, self.client_addr)

            self.seq = (self.seq + 1) & 0xFFFFFFFF
            self.timestamp_samples = (
                self.timestamp_samples + FRAME_SAMPLES
            ) & 0xFFFFFFFF
            frame_count += 1

            next_send_at += FRAME_MS / 1000.0
            delay = next_send_at - time.monotonic()
            if delay > 0:
                time.sleep(delay)

        _log(f"sent {frame_count} opus frames")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Receive ESP32 Opus upload, run ASR, then send TTS audio back over UDP."
    )
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5004)
    parser.add_argument("--text", default=None, help="Text to speak once, then exit.")
    args = parser.parse_args()

    asr_client = None
    if not args.text:
        from asr import create_asr_client
        from config import (
            ALIYUN_ACCESS_KEY_ID,
            ALIYUN_ACCESS_KEY_SECRET,
            ALIYUN_APPKEY,
            ALIYUN_SECURITY_TOKEN,
        )

        asr_client = create_asr_client(
            appkey=ALIYUN_APPKEY,
            access_key_id=ALIYUN_ACCESS_KEY_ID,
            access_key_secret=ALIYUN_ACCESS_KEY_SECRET,
            security_token=ALIYUN_SECURITY_TOKEN,
            default_sample_rate=SAMPLE_RATE,
            default_audio_format="pcm",
            default_use_vad=False,
        )

    sender = TtsUdpSender(args.host, args.port, asr_client=asr_client)
    sender.open()

    try:
        sender.wait_for_client()
        if args.text:
            sender.send_text(args.text)
            return

        _log("ready: waiting ESP32 opus_upload / opus_end packets")
        while True:
            text = sender.receive_text()
            if text:
                sender.send_text(text)
    except KeyboardInterrupt:
        pass
    finally:
        sender.close()


if __name__ == "__main__":
    main()
