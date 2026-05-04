from asr import create_asr_client
from pathlib import Path
import config

# Step 1: initialize once (recommended in process startup code)
client = create_asr_client(
    appkey=config.ALIYUN_APPKEY,
    access_key_id=config.ALIYUN_ACCESS_KEY_ID,
    access_key_secret=config.ALIYUN_ACCESS_KEY_SECRET,
    security_token=config.ALIYUN_SECURITY_TOKEN,
    default_use_vad=True,
)

# Step 2: create a session and feed audio data for this recognition round
session = client.start_session(
    codec="pcm",
    sample_rate=16000,
    channels=1,
    use_packet_header=False,
)
session.push_pcm(Path("test.pcm").read_bytes())
text = session.finish()
print(text)
