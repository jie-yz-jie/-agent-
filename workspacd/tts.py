import asyncio
import tempfile
from pathlib import Path
from typing import Union

import edge_tts
from pydub import AudioSegment


async def synthesize_to_pcm(
    text: str,
    output_pcm: Path,
    voice: str = "zh-CN-XiaoxiaoNeural",
    rate: str = "+0%",
    volume: str = "+0%",
    leading_silence_ms: int = 150,
    trailing_silence_ms: int = 200,
) -> None:
    # 防御性校验，避免生成空语音文件。
    if not text.strip():
        raise ValueError("text is empty")

    output_pcm.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        # edge-tts 先输出压缩音频（这里用 mp3）到临时文件。
        tts_file = Path(tmpdir) / "tts.mp3"

        communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, volume=volume)
        await communicate.save(str(tts_file))

        # 这里虽未显式写 ffmpeg 命令，但 pydub 读写音频时通常会调用系统 ffmpeg。
        audio = AudioSegment.from_file(tts_file)
        # 在句首句尾补静音，让听感更自然（可通过参数调整时长）。
        audio = (
            AudioSegment.silent(duration=max(0, leading_silence_ms))
            + audio
            + AudioSegment.silent(duration=max(0, trailing_silence_ms))
        )

        # 强制转换为验收要求：16kHz / 单声道 / 16-bit。
        audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
        # 导出 raw 裸流（无文件头），即 S16_LE PCM 数据。
        audio.export(output_pcm, format="raw")


def synthesize_to_pcm_sync(
    text: str,
    output_pcm: Union[str, Path],
    voice: str = "zh-CN-XiaoxiaoNeural",
    rate: str = "+0%",
    volume: str = "+0%",
    leading_silence_ms: int = 150,
    trailing_silence_ms: int = 200,
) -> None:
    """
    代码内直接调用入口。
    示例：
        synthesize_to_pcm_sync("你好", "test.pcm")
    """
    asyncio.run(
        synthesize_to_pcm(
            text=text,
            output_pcm=Path(output_pcm),
            voice=voice,
            rate=rate,
            volume=volume,
            leading_silence_ms=leading_silence_ms,
            trailing_silence_ms=trailing_silence_ms,
        )
    )
