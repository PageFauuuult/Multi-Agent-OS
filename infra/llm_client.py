from core.config import app_config
from typing import List, Dict, Optional
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

class AsyncLLMClient:
    """
    统一的异步大模型推理客户端 (基础设施层)\n
    屏蔽底层具体的模型引擎（Ollama / vLLM / OpenAI API）\n
    外部 Agent 只需调用暴露的 generate 或 chat 接口，无需关心连接细节\n
    这个类不处理任何“业务状态”（比如记住用户的对话历史），只实现无状态对话功能""
    """
    def __init__(
            self,
            base_url: str,  # 默认指向本地 Ollama
            api_key: str,            # Ollama 随意填，vLLM 填设定的密码
            model_name: str,        # 默认使用的模型名称
            default_temperature: float = 0.7
    ):
        # 内部属性
        self._model_name = model_name
        self._default_temperature = default_temperature

        # 实例化官方的异步 OpenAI 客户端作为底层的物理连接器
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=60.0,   # 设置合理的超时时间，防止底层引擎卡死导致主程序永远挂起
            max_retries=2
        )

    @classmethod
    def create_ollama(
            cls,
            host: str = "172.30.128.1",
            port: str = "11434",
            model_name: str = "qwen2.5:3b",
            temperature: float = 0.7
    ) -> "AsyncLLMClient":
        """ 创建 Ollama 客户端 """
        return cls(
            base_url=f"http://{host}:{port}/v1",
            api_key="ollama", # Ollama 不需要真实的 API Key
            model_name=model_name,
            default_temperature=temperature
        )

    @classmethod
    def create_aliyun(
            cls,
            model_name: str = "qwen-plus",
            temperature: float = 0.7
    ) -> "AsyncLLMClient":
        """ 创建阿里云客户端 """
        key = app_config.get('aliyun', 'api-key')
        if not key:
            raise ValueError("调用阿里云大模型失败: api-key 为空")

        return cls(
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key=key,
            model_name=model_name,
            default_temperature=temperature
        )

    async def generate(
            self,
            prompt: str,
            system_prompt: Optional[str] = None,
            temperature: Optional[float] = None
    ) -> str:
        """
        文本生成接口：传入字符串，返回字符串。
        适合“总结文章”、“提取关键字”等简单的一问一答场景。
        """
        # 1. 调用内部方法组装标准消息体
        messages = self._build_messages(prompt, system_prompt)

        # 2. 确定本次调用的温度参数
        temp = temperature if temperature is not None else self._default_temperature

        # 3. 发起异步推理请求
        response_text = await self._execute_inference(messages, temp)
        return response_text

    async def chat(
            self,
            messages: List[Dict[str, str]],
            temperature: Optional[float] = None
    ) -> str:
        """
        多轮对话接口：传入符合 OpenAI 规范的 messages 列表。
        适合 LangGraph 中需要保留上下文记忆的复杂 Agent 交互。

        参数示例:
        messages = [
            {"role": "system", "content": "你是一个严谨的架构师。"},
            {"role": "user", "content": "什么是微服务？"}
        ]
        """
        temp = temperature if temperature is not None else self._default_temperature
        return await self._execute_inference(messages, temp)

    def _build_messages(self, user_prompt: str, system_prompt: Optional[str]) -> List[Dict[str, str]]:
        """
        将离散的字符串组装成标准的大模型对话结构 (List of Dicts)
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": user_prompt})
        return messages

    async def _execute_inference(self, messages: List[Dict[str, str]], temperature: float) -> str:
        """
        实际与 LLM 引擎进行异步网络通信的方法。
        集中处理了异常捕获和数据解析，让外部 API 保持纯粹。
        """
        try:
            print(f"[LLM Client] 正在请求模型 '{self._model_name}'...")

            # 调用 AsyncOpenAI 原生接口
            response: ChatCompletion = await self._client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                temperature=temperature,
            )

            # 解析并提取底层返回的纯文本内容
            return response.choices[0].message.content

        except Exception as e:
            # 生产环境中，这里应该使用 logging 记录错误栈，并触发 Prometheus 报警
            error_msg = f"大模型推理失败: {str(e)}"
            print(f"[LLM Client Error] {error_msg}")
            # 抛出自定义或内置异常，交由上层业务逻辑处理（如触发 Agent 的重试机制）
            raise RuntimeError(error_msg)


# ==========================================
# 开发调试方法
# ==========================================
if __name__ == "__main__":
    import asyncio

    async def main():
        # 测试 1: 连接本地 Ollama (代步车模式)
        # 确保你在终端已经运行了 `ollama run qwen:7b`
        print("=== 初始化本地推理客户端 ===")
        local_client = AsyncLLMClient(
            base_url="http://localhost:11434/v1",
            api_key="ollama",
            model_name="qwen:7b"  # 替换为你实际 run 的模型名
        )

        # 调用公有接口 1: 单次生成
        print("\n--- 测试单次文本生成 ---")
        answer1 = await local_client.generate(
            prompt="用一句话解释什么是 Redis？",
            system_prompt="你是一个资深的后端工程师，说话极其精简。"
        )
        print(f"🤖 回答: {answer1}")

        # 调用公有接口 2: 多轮对话结构
        print("\n--- 测试多轮对话 ---")
        history = [
            {"role": "system", "content": "你是一个严谨的数学家。"},
            {"role": "user", "content": "1 + 1 等于几？"},
            {"role": "assistant", "content": "在标准的十进制算术中，1加1等于2。"},
            {"role": "user", "content": "为什么？请简述公理。"}
        ]
        answer2 = await local_client.chat(messages=history, temperature=0.1)
        print(f"🤖 回答: {answer2}")

    # 运行异步测试
    asyncio.run(main())