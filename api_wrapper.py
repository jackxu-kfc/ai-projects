"""带「重试 + 限流」的 API 调用封装（生产级）

解决批量调用、限流、异常重试、稳定性、成本控制。
三个东西：
  - RateLimiter     ：限流器，控制每秒请求次数
  - chat_with_retry ：带指数退避重试的单次调用
  - batch_chat      ：批量调用（限流 + 单条失败不影响整体）

运行：python api_wrapper.py
"""
import os
import random
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).parent / ".env")
client = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url="https://api.deepseek.com")


class RateLimiter:
    """简单限流器：控制每秒最多发几次请求，避免触发 API 的限流（429）。

    原理：记录上一次调用时间，如果距离上次太近，就 sleep 补足间隔。
    """

    def __init__(self, max_per_second=5):
        self.min_interval = 1.0 / max_per_second  # 两次调用的最小间隔
        self.last = 0.0

    def wait(self):
        now = time.time()
        gap = now - self.last
        if gap < self.min_interval:
            time.sleep(self.min_interval - gap)  # 睡到满足最小间隔
        self.last = time.time()


def chat_with_retry(messages, model="deepseek-chat", max_retries=3, timeout=30):
    """带「指数退避重试」的对话调用。

    失败时自动重试，等待时间 1s → 2s → 4s（指数退避），再加随机抖动。
    超时、限流(429)、网络错误都会触发重试；重试次数用完就抛出异常。
    """
    for attempt in range(max_retries + 1):  # 第 0 次是首次，之后是重试
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                timeout=timeout,
            )
            return resp.choices[0].message.content
        except Exception as e:
            if attempt >= max_retries:
                raise  # 重试次数用完，放弃并抛出
            # 指数退避：1s、2s、4s... + 随机抖动 0~0.5s
            delay = (2 ** attempt) + random.uniform(0, 0.5)
            print(f"  ⚠️ 失败（{type(e).__name__}），{delay:.1f}s 后重试（{attempt + 1}/{max_retries}）")
            time.sleep(delay)


def batch_chat(questions, max_per_second=5, **kwargs):
    """批量调用：带限流 + 单个失败不影响整体。

    返回一个结果列表，和 questions 一一对应，失败的为 None。
    """
    limiter = RateLimiter(max_per_second)
    results = []
    for i, q in enumerate(questions):
        limiter.wait()  # 先限流，避免发太快触发 429
        try:
            ans = chat_with_retry([{"role": "user", "content": q}], **kwargs)
        except Exception:
            ans = None  # 单个失败不中断整体，记录为 None 继续跑
        results.append(ans)
        preview = str(ans)[:30] if ans else "失败"
        print(f"  [{i + 1}/{len(questions)}] {q[:20]} -> {preview}")
    return results


if __name__ == "__main__":
    print("=== 演示：批量调用（带限流 + 重试）===\n")
    questions = [
        "用一句话介绍你自己",
        "1+1等于几",
        "什么是大模型",
    ]
    results = batch_chat(questions, max_per_second=3)
    ok = len([r for r in results if r])
    print(f"\n=== 完成：{ok}/{len(questions)} 条成功 ===")
