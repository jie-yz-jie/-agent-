import os

# Central config for ASR credentials.
# Fill real values before deployment.

ALIYUN_APPKEY = "YOUR_APPKEY"
ALIYUN_ACCESS_KEY_ID = "YOUR_ACCESS_KEY_ID"
ALIYUN_ACCESS_KEY_SECRET = "YOUR_ACCESS_KEY_SECRET"

# Optional: if you use STS token, fill this; otherwise keep None.
ALIYUN_SECURITY_TOKEN = None

# LLM / One API config.
ONE_API_BASE_URL = os.getenv("ONE_API_BASE_URL", "http://127.0.0.1:3000")
ONE_API_KEY = os.getenv("ONE_API_KEY", "")
ONE_API_MODEL = os.getenv("ONE_API_MODEL", "gpt-4o-mini")
