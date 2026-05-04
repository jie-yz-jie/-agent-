import asyncio
from llm import LLMClient

async def test():
    client = LLMClient()
    messages = [{"role": "user", "content": "你好"}]
    
    try:
        result = await client.chat(messages)
        print("成功:", result)
    except Exception as e:
        print("失败:", e)

if __name__ == "__main__":
    asyncio.run(test())