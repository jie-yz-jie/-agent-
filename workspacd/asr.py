from __future__ import annotations

import argparse
import audioop
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Union


SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2  # 16-bit
CHANNELS = 1
FRAME_MS = 30
BYTES_PER_FRAME = int(SAMPLE_RATE * (FRAME_MS / 1000.0) * SAMPLE_WIDTH * CHANNELS)

# Aliyun NLS streaming ASR gateway
DEFAULT_ALIYUN_NLS_URL = "https://nls-gateway-cn-shanghai.aliyuncs.com/stream/v1/asr"

try:
    from opuslib import Decoder as OpusDecoder
except Exception as exc:  # pragma: no cover - import guard
    OpusDecoder = None
    _OPUS_IMPORT_ERROR = exc
else:
    _OPUS_IMPORT_ERROR = None


def iter_chunks(data: bytes, chunk_size: int) -> Iterable[bytes]:
    for i in range(0, len(data), chunk_size):
        yield data[i : i + chunk_size]


def simple_vad_filter(
    pcm_data: bytes,
    rms_threshold: int = 280,
    keep_silence_frames: int = 3,
) -> bytes:
    """
    Lightweight silence filter (VAD-like):
    - Compute RMS per fixed frame
    - Keep frames above threshold as speech
    - Keep a few trailing silence frames to avoid clipping words
    """
    if not pcm_data:
        return pcm_data

    out = bytearray()
    trailing_silence = 0

    for frame in iter_chunks(pcm_data, BYTES_PER_FRAME):
        if len(frame) < BYTES_PER_FRAME:
            # Pad the last short frame to keep RMS computation stable.
            frame = frame + (b"\x00" * (BYTES_PER_FRAME - len(frame)))

        rms = audioop.rms(frame, SAMPLE_WIDTH)
        if rms >= rms_threshold:
            out.extend(frame)
            trailing_silence = keep_silence_frames
        elif trailing_silence > 0:
            out.extend(frame)
            trailing_silence -= 1

    return bytes(out)


def _require_env(name: str) -> str:
    import os

    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(
            f"Missing env var: {name}. Please configure Aliyun ASR credentials first."
        )
    return value


def _aliyun_asr_request(
    pcm_data: bytes,
    *,
    appkey: str,
    token: str,
    sample_rate: int,
    audio_format: str,
    enable_punctuation_prediction: bool,
    enable_inverse_text_normalization: bool,
    enable_voice_detection: bool,
    aliyun_nls_url: str,
) -> str:
    params = {
        "appkey": appkey,
        "format": audio_format,
        "sample_rate": str(sample_rate),
        "enable_punctuation_prediction": str(enable_punctuation_prediction).lower(),
        "enable_inverse_text_normalization": str(
            enable_inverse_text_normalization
        ).lower(),
        "enable_voice_detection": str(enable_voice_detection).lower(),
    }
    query = urllib.parse.urlencode(params)
    url = f"{aliyun_nls_url}?{query}"

    req = urllib.request.Request(
        url=url,
        data=pcm_data,
        method="POST",
        headers={
            "Content-Type": "application/octet-stream",
            "X-NLS-Token": token,
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Aliyun ASR HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Aliyun ASR connection failed: {exc}") from exc

    try:
        result = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Aliyun ASR returned non-JSON response: {body}") from exc

    status = int(result.get("status", -1))
    if status != 20000000:
        msg = result.get("message") or "unknown error"
        rid = result.get("request_id")
        raise RuntimeError(f"Aliyun ASR failed(status={status}, request_id={rid}): {msg}")

    return (result.get("result") or "").strip()


@dataclass
class AsrClientConfig:
    appkey: Optional[str] = None
    token: Optional[str] = None
    access_key_id: Optional[str] = None
    access_key_secret: Optional[str] = None
    security_token: Optional[str] = None
    token_expire_buffer_sec: int = 60
    endpoint: str = DEFAULT_ALIYUN_NLS_URL

    default_sample_rate: int = SAMPLE_RATE
    default_audio_format: str = "pcm"

    default_use_vad: bool = False
    default_rms_threshold: int = 280
    default_keep_silence_frames: int = 3

    enable_punctuation_prediction: bool = True
    enable_inverse_text_normalization: bool = True
    enable_voice_detection: bool = False


@dataclass
class OpusSessionConfig:
    sample_rate: int = SAMPLE_RATE
    channels: int = 1
    frame_samples: int = 960
    use_packet_header: bool = True


class AliyunAsrSession:
    """Session object for push-style ASR input."""

    def __init__(
        self,
        *,
        client: "AliyunAsrClient",
        codec: str,
        sample_rate: int,
        channels: int,
        frame_samples: int,
        use_packet_header: bool,
        packet_header_bytes: int,
        use_vad: bool,
        rms_threshold: int,
        keep_silence_frames: int,
        audio_format: str,
    ) -> None:
        self._client = client
        self.codec = codec.lower().strip()
        self.sample_rate = sample_rate
        self.channels = channels
        self.frame_samples = frame_samples
        self.use_packet_header = use_packet_header
        self.packet_header_bytes = max(0, int(packet_header_bytes))
        self.use_vad = use_vad
        self.rms_threshold = rms_threshold
        self.keep_silence_frames = keep_silence_frames
        self.audio_format = audio_format

        self._pcm_buffer = bytearray()
        self._packets = 0
        self._dropped = 0
        self._decode_errors = 0
        self._seq_last: Optional[int] = None

        self._decoder = None
        if self.codec == "opus":
            if OpusDecoder is None:
                raise RuntimeError(
                    "opuslib is not available. Install with: pip install opuslib\n"
                    f"import error: {_OPUS_IMPORT_ERROR}"
                )
            self._decoder = OpusDecoder(self.sample_rate, self.channels)

    def push_pcm(self, pcm_data: bytes) -> None:
        if not pcm_data:
            return
        self._pcm_buffer.extend(pcm_data)

    def push_opus(self, packet: bytes) -> None:
        if self.codec != "opus":
            raise RuntimeError("push_opus() is only valid when session codec is 'opus'.")
        if not packet:
            return

        payload = packet
        seq: Optional[int] = None

        if self.use_packet_header:
            if len(packet) <= self.packet_header_bytes:
                return
            # By convention, first 4 bytes may be sequence in custom header.
            if self.packet_header_bytes >= 4:
                seq = int.from_bytes(packet[0:4], byteorder="big", signed=False)
            payload = packet[self.packet_header_bytes :]

        if seq is not None:
            self._track_seq(seq)

        pcm = self._decode_opus(payload)
        if not pcm:
            self._decode_errors += 1
            return

        self._pcm_buffer.extend(pcm)
        self._packets += 1

    def _track_seq(self, seq: int) -> None:
        if self._seq_last is None:
            self._seq_last = seq
            return

        expected = (self._seq_last + 1) & 0xFFFFFFFF
        if seq != expected:
            if seq > self._seq_last:
                self._dropped += (seq - self._seq_last - 1)
            else:
                self._dropped += 1
        self._seq_last = seq

    def _decode_opus(self, payload: bytes) -> bytes:
        if self._decoder is None:
            return b""

        try:
            return self._decoder.decode(payload, self.frame_samples, False)
        except TypeError:
            return self._decoder.decode(payload, self.frame_samples)
        except Exception:
            return b""

    def finish(self) -> str:
        pcm_data = bytes(self._pcm_buffer)
        if not pcm_data:
            return ""

        if self.use_vad:
            pcm_data = simple_vad_filter(
                pcm_data,
                rms_threshold=self.rms_threshold,
                keep_silence_frames=self.keep_silence_frames,
            )

        return self._client.transcribe_pcm_bytes(
            pcm_data,
            sample_rate=self.sample_rate,
            audio_format=self.audio_format,
            use_vad=False,
        )

    def stats(self) -> dict:
        return {
            "codec": self.codec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "packet_header_bytes": self.packet_header_bytes,
            "packets": self._packets,
            "dropped": self._dropped,
            "decode_errors": self._decode_errors,
            "pcm_bytes": len(self._pcm_buffer),
        }


class AliyunAsrClient:
    def __init__(self, config: AsrClientConfig) -> None:
        self.config = config
        self.appkey = (config.appkey or "").strip() or _require_env("ALIYUN_NLS_APPKEY")
        self._access_key_id = (config.access_key_id or "").strip()
        self._access_key_secret = (config.access_key_secret or "").strip()
        self._security_token = (config.security_token or "").strip() or None
        self._token_expire_buffer_sec = int(config.token_expire_buffer_sec)
        self._token: Optional[str] = (config.token or "").strip() or None
        self._token_expire_epoch: Optional[int] = None
        self.endpoint = config.endpoint

        if not self._token:
            # Prefer explicit AK/SK, fallback to env.
            if not self._access_key_id:
                self._access_key_id = (self._getenv("ALIYUN_ACCESS_KEY_ID") or "").strip()
            if not self._access_key_secret:
                self._access_key_secret = (
                    self._getenv("ALIYUN_ACCESS_KEY_SECRET") or ""
                ).strip()

            if self._access_key_id and self._access_key_secret:
                self._refresh_token_from_ak()
            else:
                self._token = _require_env("ALIYUN_NLS_TOKEN")

    @staticmethod
    def _getenv(name: str) -> Optional[str]:
        import os

        return os.getenv(name)

    def _is_token_valid(self) -> bool:
        if not self._token:
            return False
        if self._token_expire_epoch is None:
            # Unknown expiry, assume valid (for user-provided static token).
            return True
        now = int(time.time())
        return now + self._token_expire_buffer_sec < self._token_expire_epoch

    def _refresh_token_from_ak(self) -> None:
        try:
            import inspect
            from aliyunsdkcore.client import AcsClient
            from aliyunsdkcore.request import CommonRequest
        except Exception as exc:
            raise RuntimeError(
                "Auto token requires aliyun-python-sdk-core. "
                "Install with: pip install aliyun-python-sdk-core"
            ) from exc

        # Compatibility: some sdk versions do not accept `security_token` in ctor.
        init_params = inspect.signature(AcsClient.__init__).parameters
        supports_security_token = "security_token" in init_params

        if supports_security_token:
            client = AcsClient(
                self._access_key_id,
                self._access_key_secret,
                "cn-shanghai",
                security_token=self._security_token,
            )
        else:
            client = AcsClient(
                self._access_key_id,
                self._access_key_secret,
                "cn-shanghai",
            )
            if self._security_token and hasattr(client, "set_security_token"):
                client.set_security_token(self._security_token)
        request = CommonRequest()
        request.set_method("POST")
        request.set_domain("nls-meta.cn-shanghai.aliyuncs.com")
        request.set_version("2019-02-28")
        request.set_action_name("CreateToken")

        try:
            resp = client.do_action_with_exception(request)
            payload = json.loads(resp.decode("utf-8", errors="replace"))
            token_info = payload.get("Token") or {}
            token_id = (token_info.get("Id") or "").strip()
            expire_time = token_info.get("ExpireTime")
            if not token_id:
                raise RuntimeError(f"CreateToken returned invalid payload: {payload}")
            self._token = token_id
            self._token_expire_epoch = int(expire_time) if expire_time else None
        except Exception as exc:
            raise RuntimeError(f"Failed to create Aliyun NLS token from AK/SK: {exc}") from exc

    def _get_valid_token(self) -> str:
        if self._is_token_valid():
            assert self._token is not None
            return self._token

        if self._access_key_id and self._access_key_secret:
            self._refresh_token_from_ak()
            assert self._token is not None
            return self._token

        # No AK/SK available and token invalid/missing.
        self._token = _require_env("ALIYUN_NLS_TOKEN")
        self._token_expire_epoch = None
        return self._token

    def start_session(
        self,
        *,
        codec: str,
        sample_rate: Optional[int] = None,
        channels: int = 1,
        frame_samples: int = 960,
        use_packet_header: bool = True,
        packet_header_bytes: int = 8,
        use_vad: Optional[bool] = None,
        rms_threshold: Optional[int] = None,
        keep_silence_frames: Optional[int] = None,
        audio_format: Optional[str] = None,
    ) -> AliyunAsrSession:
        actual_sample_rate = sample_rate or self.config.default_sample_rate
        actual_use_vad = (
            self.config.default_use_vad if use_vad is None else bool(use_vad)
        )
        actual_rms = (
            self.config.default_rms_threshold
            if rms_threshold is None
            else int(rms_threshold)
        )
        actual_keep = (
            self.config.default_keep_silence_frames
            if keep_silence_frames is None
            else int(keep_silence_frames)
        )
        actual_format = (audio_format or self.config.default_audio_format).strip() or "pcm"

        return AliyunAsrSession(
            client=self,
            codec=codec,
            sample_rate=actual_sample_rate,
            channels=channels,
            frame_samples=frame_samples,
            use_packet_header=use_packet_header,
            packet_header_bytes=packet_header_bytes,
            use_vad=actual_use_vad,
            rms_threshold=actual_rms,
            keep_silence_frames=actual_keep,
            audio_format=actual_format,
        )

    def transcribe_pcm_bytes(
        self,
        pcm_data: bytes,
        *,
        sample_rate: Optional[int] = None,
        audio_format: Optional[str] = None,
        use_vad: Optional[bool] = None,
        rms_threshold: Optional[int] = None,
        keep_silence_frames: Optional[int] = None,
    ) -> str:
        if not pcm_data:
            return ""

        actual_use_vad = self.config.default_use_vad if use_vad is None else bool(use_vad)
        if actual_use_vad:
            pcm_data = simple_vad_filter(
                pcm_data,
                rms_threshold=(
                    self.config.default_rms_threshold
                    if rms_threshold is None
                    else int(rms_threshold)
                ),
                keep_silence_frames=(
                    self.config.default_keep_silence_frames
                    if keep_silence_frames is None
                    else int(keep_silence_frames)
                ),
            )

        return _aliyun_asr_request(
            pcm_data,
            appkey=self.appkey,
            token=self._get_valid_token(),
            sample_rate=sample_rate or self.config.default_sample_rate,
            audio_format=(audio_format or self.config.default_audio_format).strip() or "pcm",
            enable_punctuation_prediction=self.config.enable_punctuation_prediction,
            enable_inverse_text_normalization=self.config.enable_inverse_text_normalization,
            enable_voice_detection=self.config.enable_voice_detection,
            aliyun_nls_url=self.endpoint,
        )

    def transcribe_pcm_file(
        self,
        pcm_file: Union[str, Path],
        *,
        use_vad: Optional[bool] = None,
        rms_threshold: Optional[int] = None,
        keep_silence_frames: Optional[int] = None,
        sample_rate: Optional[int] = None,
        audio_format: Optional[str] = None,
    ) -> str:
        pcm_path = Path(pcm_file)
        if not pcm_path.exists():
            raise FileNotFoundError(f"PCM file not found: {pcm_path}")

        pcm_data = pcm_path.read_bytes()
        return self.transcribe_pcm_bytes(
            pcm_data,
            sample_rate=sample_rate,
            audio_format=audio_format,
            use_vad=use_vad,
            rms_threshold=rms_threshold,
            keep_silence_frames=keep_silence_frames,
        )


def create_asr_client(
    *,
    appkey: Optional[str] = None,
    token: Optional[str] = None,
    access_key_id: Optional[str] = None,
    access_key_secret: Optional[str] = None,
    security_token: Optional[str] = None,
    token_expire_buffer_sec: int = 60,
    endpoint: str = DEFAULT_ALIYUN_NLS_URL,
    default_sample_rate: int = SAMPLE_RATE,
    default_audio_format: str = "pcm",
    default_use_vad: bool = False,
    default_rms_threshold: int = 280,
    default_keep_silence_frames: int = 3,
    enable_punctuation_prediction: bool = True,
    enable_inverse_text_normalization: bool = True,
    enable_voice_detection: bool = False,
) -> AliyunAsrClient:
    return AliyunAsrClient(
        AsrClientConfig(
            appkey=appkey,
            token=token,
            access_key_id=access_key_id,
            access_key_secret=access_key_secret,
            security_token=security_token,
            token_expire_buffer_sec=token_expire_buffer_sec,
            endpoint=endpoint,
            default_sample_rate=default_sample_rate,
            default_audio_format=default_audio_format,
            default_use_vad=default_use_vad,
            default_rms_threshold=default_rms_threshold,
            default_keep_silence_frames=default_keep_silence_frames,
            enable_punctuation_prediction=enable_punctuation_prediction,
            enable_inverse_text_normalization=enable_inverse_text_normalization,
            enable_voice_detection=enable_voice_detection,
        )
    )


# ---------------- Backward-compatible wrappers ----------------

def transcribe_pcm_bytes(
    pcm_data: bytes,
    model_path: Optional[Union[str, Path]] = None,
    chunk_bytes: int = 4000,
    *,
    appkey: Optional[str] = None,
    token: Optional[str] = None,
    access_key_id: Optional[str] = None,
    access_key_secret: Optional[str] = None,
    security_token: Optional[str] = None,
    sample_rate: int = SAMPLE_RATE,
    audio_format: str = "pcm",
    aliyun_nls_url: str = DEFAULT_ALIYUN_NLS_URL,
    use_vad: bool = False,
    rms_threshold: int = 280,
    keep_silence_frames: int = 3,
) -> str:
    _ = model_path
    _ = chunk_bytes

    client = create_asr_client(
        appkey=appkey,
        token=token,
        access_key_id=access_key_id,
        access_key_secret=access_key_secret,
        security_token=security_token,
        endpoint=aliyun_nls_url,
        default_sample_rate=sample_rate,
        default_audio_format=audio_format,
        default_use_vad=use_vad,
        default_rms_threshold=rms_threshold,
        default_keep_silence_frames=keep_silence_frames,
    )
    return client.transcribe_pcm_bytes(pcm_data)


def transcribe_pcm_file(
    pcm_file: Union[str, Path],
    model_dir: Union[str, Path, None] = None,
    use_vad: bool = False,
    rms_threshold: int = 280,
    keep_silence_frames: int = 3,
    chunk_bytes: int = 4000,
    quiet: bool = True,
    *,
    appkey: Optional[str] = None,
    token: Optional[str] = None,
    access_key_id: Optional[str] = None,
    access_key_secret: Optional[str] = None,
    security_token: Optional[str] = None,
    sample_rate: int = SAMPLE_RATE,
    audio_format: str = "pcm",
    aliyun_nls_url: str = DEFAULT_ALIYUN_NLS_URL,
) -> str:
    _ = model_dir
    _ = chunk_bytes
    _ = quiet

    client = create_asr_client(
        appkey=appkey,
        token=token,
        access_key_id=access_key_id,
        access_key_secret=access_key_secret,
        security_token=security_token,
        endpoint=aliyun_nls_url,
        default_sample_rate=sample_rate,
        default_audio_format=audio_format,
        default_use_vad=use_vad,
        default_rms_threshold=rms_threshold,
        default_keep_silence_frames=keep_silence_frames,
    )
    return client.transcribe_pcm_file(pcm_file)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ASR: 16kHz/16bit/mono/little-endian PCM -> text (Aliyun NLS)."
    )
    parser.add_argument("--pcm", required=True, help="Input raw PCM file path.")
    parser.add_argument("--appkey", required=False, default=None)
    parser.add_argument("--token", required=False, default=None)
    parser.add_argument("--access-key-id", required=False, default=None)
    parser.add_argument("--access-key-secret", required=False, default=None)
    parser.add_argument("--security-token", required=False, default=None)
    parser.add_argument("--use-vad", action="store_true")
    parser.add_argument("--rms-threshold", type=int, default=280)
    parser.add_argument("--keep-silence-frames", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = create_asr_client(
        appkey=args.appkey,
        token=args.token,
        access_key_id=args.access_key_id,
        access_key_secret=args.access_key_secret,
        security_token=args.security_token,
        default_use_vad=args.use_vad,
        default_rms_threshold=args.rms_threshold,
        default_keep_silence_frames=args.keep_silence_frames,
    )
    text = client.transcribe_pcm_file(args.pcm)
    print(text)


if __name__ == "__main__":
    main()
