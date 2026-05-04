import time
from config import (
    ALIYUN_ACCESS_KEY_ID,
    ALIYUN_ACCESS_KEY_SECRET,
    ALIYUN_APPKEY,
    ALIYUN_SECURITY_TOKEN,
)
from udp_opus import ReceiverConfig, RealtimeOpusAsrReceiver

cfg = ReceiverConfig(
    udp_port=5004,
    mqtt_host="47.111.183.100",
    mqtt_control_topic="audio/control/esp32",
    # Aliyun ASR auth (choose one):
    # 1) appkey + token
    # 2) appkey + access_key_id + access_key_secret (auto token refresh)
    aliyun_appkey=ALIYUN_APPKEY,
    # aliyun_token="YOUR_TEMP_TOKEN",
    aliyun_access_key_id=ALIYUN_ACCESS_KEY_ID,
    aliyun_access_key_secret=ALIYUN_ACCESS_KEY_SECRET,
    aliyun_security_token=ALIYUN_SECURITY_TOKEN,
    mqtt_username="ubuntu",
    mqtt_password="75334893",
    # For first-pass debugging, disable VAD to avoid clipping weak syllables.
    use_vad=False,
    sample_rate=16000,
    channels=1,
    frame_samples=960,
    use_packet_header=True,
    # If use_packet_header=True, set your real header length (commonly 8/12).
    packet_header_bytes=8,
    session_timeout_sec=3.0,
    stop_grace_sec=0.3,
)

r = RealtimeOpusAsrReceiver()
r.setup(cfg)
print("receiver ready")

try:
    last_stats_ts = time.time()
    while True:
        text = r.tick()
        if text is not None:
            print("ASR:", repr(text))

        now = time.time()
        if now - last_stats_ts >= 5:
            print("STATS:", r.stats())
            last_stats_ts = now

        time.sleep(0.01)
except KeyboardInterrupt:
    pass
finally:
    r.close()
