from __future__ import annotations

import argparse
import asyncio
import time

from asr import create_asr_client
from config import (
    ALIYUN_ACCESS_KEY_ID,
    ALIYUN_ACCESS_KEY_SECRET,
    ALIYUN_APPKEY,
    ALIYUN_SECURITY_TOKEN,
)
from llm import LLMClient
from tts_udp_sender import SAMPLE_RATE, TtsUdpSender, _log


def create_udp_assistant(host: str, port: int) -> TtsUdpSender:
    asr_client = create_asr_client(
        appkey=ALIYUN_APPKEY,
        access_key_id=ALIYUN_ACCESS_KEY_ID,
        access_key_secret=ALIYUN_ACCESS_KEY_SECRET,
        security_token=ALIYUN_SECURITY_TOKEN,
        default_sample_rate=SAMPLE_RATE,
        default_audio_format="pcm",
        default_use_vad=False,
    )
    return TtsUdpSender(host, port, asr_client=asr_client)


def ask_ai(client: LLMClient, user_text: str) -> str:
    messages = [
        {"role": "system", "content": "你是一个简洁、自然的语音对话助手。"},
        {"role": "user", "content": user_text},
    ]
    return asyncio.run(client.chat(messages)).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="ESP32 voice assistant: ASR -> LLM -> TTS.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5004)
    args = parser.parse_args()

    udp = create_udp_assistant(args.host, args.port)
    llm = LLMClient()

    last_user_text = ""
    last_user_text_at = 0.0
    duplicate_window_sec = 3.0

    udp.open()
    try:
        udp.wait_for_client()
        _log("assistant ready")

        while True:
            user_text = udp.receive_text()
            if not user_text:
                continue

            now = time.monotonic()
            if user_text == last_user_text and now - last_user_text_at < duplicate_window_sec:
                _log(f"skip duplicate user text: {user_text!r}")
                continue
            last_user_text = user_text
            last_user_text_at = now

            ai_text = ask_ai(llm, user_text)
            if not ai_text:
                continue

            udp.send_text(ai_text)
    except KeyboardInterrupt:
        pass
    finally:
        udp.close()


if __name__ == "__main__":
    main()
