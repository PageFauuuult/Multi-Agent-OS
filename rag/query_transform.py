import json
import re
from dataclasses import dataclass, field
from infra.llm_client import AsyncLLMClient

@dataclass(slots=True)
class QueryTransformResult:
    """ Query Transformation 的标准输出 """
    original_query: str         # 原始问题
    rewritten_query: str        # 主改写查询
    sub_queries: list[str] = field(default_factory=list)        # 子查询列表
    retrieval_queries: list[str] = field(default_factory=list)  # 检索时最终要用的查询列表

class QueryTransform:
    """ 查询转换编排器 """
    def __init__(
            self,
            llm_client: AsyncLLMClient,
            *,
            max_sub_queries: int = 10,
            enable_rewrite: bool = True,
            enable_decomposition: bool = True,
            deduplicate_queries: bool = True
    ) -> None:
        self._llm_client = llm_client
        self._max_sub_queries = max_sub_queries
        self._enable_rewrite = enable_rewrite
        self._enable_decomposition = enable_decomposition
        self._deduplicate_queries = deduplicate_queries

    async def transform(self, query: str) -> QueryTransformResult:
        """ 进行查询转换 """
        query = query.strip()       # strip() 会自动移除字符串前后的空格、制表符和换行符
        if not query:
            return QueryTransformResult(original_query="", rewritten_query="", sub_queries=[], retrieval_queries=[])

        if self._enable_rewrite:
            rewritten_query = await self.rewrite(query)
        else:
            rewritten_query = query

        if self._enable_decomposition:
            sub_queries = await self.decompose(query)
        else:
            sub_queries = []

        retrieval_queries = [rewritten_query] + sub_queries

        if self._deduplicate_queries:
            retrieval_queries = self._deduplicate(retrieval_queries)

        return QueryTransformResult(
            original_query=query,
            rewritten_query=rewritten_query,
            sub_queries=sub_queries,
            retrieval_queries=retrieval_queries
        )

    async def rewrite(self, query: str) -> str:
        """ 将原始 query 改写为更适合检索的标准表达 """
        prompt = f"""
            你是一个 RAG 检索系统中的 Query Rewrite 模块。
    
            任务：
            请把用户的原始问题改写为“更适合知识库检索”的标准查询。
    
            要求：
            1. 保留原始问题的核心语义，不要改变用户意图
            2. 去掉口语化、模糊化、无信息量的表达
            3. 补全检索所需的关键术语，但不要凭空捏造事实
            4. 输出只保留一行改写后的查询，不要解释
    
            用户原始问题：
            {query}
        """.strip()

        result = await self._llm_client.generate(
            prompt=prompt,
            system_prompt="你是一个专门负责 RAG 查询改写的助手。",
            temperature=0.1
        )

        cleaned = self._clean_text(result)
        return cleaned

    async def decompose(self, query: str) -> list[str]:
        """ 把复杂问题拆成多路子查询 """
        prompt = f"""
            你是一个 RAG 检索系统中的 Query Decomposition 模块。
    
            任务：
            判断下面这个用户问题是否需要拆分成多个子查询，以提升召回率。
    
            要求：
            1. 如果问题本身已经很简单，只返回空数组
            2. 如果问题包含多个并列意图、比较关系、步骤关系或复合目标，则拆成多个子查询
            3. 子查询要适合直接送入检索器
            4. 最多返回 {self._max_sub_queries} 个子查询
            5. 必须输出 JSON 数组，不要输出任何解释
    
            用户原始问题：
            {query}
        """.strip()

        result = await self._llm_client.generate(
            prompt=prompt,
            system_prompt="你是一个专门负责 RAG 查询拆分的助手。",
            temperature=0.1,
        )

        return self._parse_json_array(result)

    def _parse_json_array(self, text: str) -> list[str]:
        """
        从模型输出中解析 JSON 数组
        """
        text = text.strip()

        # 大模型非常喜欢用 Markdown 的代码块（```json ... ```）来包裹结果。因此需要使用正则表达式扫描全文，
        # 如果发现有 ``` 包裹的内容，就使用提取组 `(.*?)` 把中间真正的 JSON 字符串抠出来，并去掉两头的空白符。`re.DOTALL` 确保正则可以跨越多行进行匹配。
        code_block_match = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
        if code_block_match:
            text = code_block_match.group(1).strip()        # 只要第 1 号捕获组

        try:
            # 尝试将纯文本解析为 list 对象，如果解析失败则拒绝处理
            data = json.loads(text)
            if not isinstance(data, list):
                return []

            results = []
            for item in data:
                # 防止模型在数组里塞入奇怪的东西（比如 `["查询1", {"key": "value"}]`）。如果元素不是字符串，直接跳过
                if not isinstance(item, str):
                    continue
                item = self._clean_text(item)
                if item:
                    results.append(item)
            # 将分好的子查询去重并截断
            return self._deduplicate(results)[:self._max_sub_queries]
        except Exception:
            return []

    def _deduplicate(self, queries: list[str]) -> list[str]:
        """
        去重并保持顺序
        """
        seen = set()
        results = []
        for query in queries:
            normalized = query.strip()
            if not normalized:
                continue
            if normalized in seen:
                continue
            seen.add(normalized)
            results.append(normalized)
        return results

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        清洗模型返回的单行文本
        """
        text = text.strip()
        text = text.replace("\n", " ")
        text = re.sub(r"\s+", " ", text)
        text = text.strip(' \t\r\n"\'')
        return text