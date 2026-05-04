import logging
import httpx
from config import ONE_API_BASE_URL, ONE_API_KEY, ONE_API_MODEL

logger = logging.getLogger("lobster.llm")

class LLMClient:
    def __init__(self):
        self.base_url = ONE_API_BASE_URL
        self.api_key = ONE_API_KEY
        self.model = ONE_API_MODEL

    async def chat(self, messages, model=None, temperature=0.7, max_tokens=2048):
        url = f"{self.base_url}/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            resp = httpx.post(url, headers=headers, json=payload, timeout=120.0)
            if resp.status_code != 200:
                logger.error("LLM返回 %d: %s", resp.status_code, resp.text)
                raise RuntimeError(f"返回 {resp.status_code}: {resp.text[:200]}")
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            logger.error("LLM失败: %s", e)
            raise
