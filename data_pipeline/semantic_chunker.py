import re
from typing import List, Dict, Any
import uuid

class MultimodalSemanticChunker:
    def __init__(self, max_chunk_size: int = 1000, overlap_lines: int = 2):
        self.max_chunk_size = max_chunk_size    # 一个块的最大字数
        self.overlap_lines_count = overlap_lines    # 切分时前后重叠的行数

        # 正则表达式预编译，提升性能
        self.header_pattern = re.compile(r'^(#{1,6})\s+(.*)')     # 专门探测以 # 开头的标题行，能区分几级标题和提取标题内容
        self.table_row_pattern = re.compile(r'^\|.*\|$')          # 探测以 | 开头和结尾的行（markdown 表格）
        self.image_pattern = re.compile(r'!\[(.*?)\]\((.*?)\)')   # 探测 ![说明](路径) 格式的图片插入语法

    def chunk_markdown(self, markdown_text: str, source_meta: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        基于状态机和层级标题的 Markdown 语义分块
        """
        print("chunk_markdown...")
        chunks = []           # 最终切好的小块都会装进这个列表
        current_headers = {}  # 用于维护当前读取的标题层级树，例如 {"H1": "背景", "H2": "目的"}
        current_chunk_lines = []      # 暂存区：一行行文字先放在这里，攒够了再切
        current_chunk_size = 0        # 暂存区当前字数

        in_table = False    # 状态机标志：当前是否正在读一个表格
        table_lines = []    # 表格暂存区：把表格的每一行拼起来

        lines = markdown_text.split('\n')   # 把长文按换行符切分

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # 1. 当前行是表格 (原子保护：绝对不能切断表格)
            if self.table_row_pattern.match(line):
                in_table = True             # 切换状态：进入进入表格区域
                table_lines.append(line)    # 把这一行塞进表格专属暂存区
                continue
            elif in_table:
                # 当前行不是表格但表格状态还存在，说明刚刚离开表格区域
                table_text = "\n".join(table_lines)     # 把刚才攒的表格行拼成一个完整的表
                # 整个表作为一个 Chunk 存起来
                chunks.append(self._build_chunk(table_text, current_headers, source_meta, has_table=True))
                in_table = False
                # 清空表格暂存区，关掉开关，恢复正常模式
                table_lines = []
                current_chunk_size = 0
                current_chunk_lines = []

            # 2. 处理多模态图片
            image_match = self.image_pattern.search(line)
            if image_match:
                # image_pattern 的匹配规则的最内层的两个圆括号会将图片表述和路径提取出来，用.groups可以把这两个数据打包成一个元组返回
                alt_text, img_path = image_match.groups()
                # 【多模态扩展点】：这里可以异步调用 VLM 获取图片描述
                # 暂时用 alt_text 代替视觉模型的描述
                enriched_image_text = f"[插图: {alt_text}, 路径: {img_path}]"
                current_chunk_lines.append(enriched_image_text)
                continue

            # 3. 当前行是标题 (更新当前上下文)
            header_match = self.header_pattern.match(line)
            if header_match:
                level = len(header_match.group(1))      # 几个 # 就是几级标题
                header_text = header_match.group(2)     # 提取出标题文字

                # 清理更深层级的旧标题 (比如遇到新的 H2，就清空旧的 H3)
                keys_to_remove = [k for k in current_headers.keys() if int(k[1]) >= level]
                for k in keys_to_remove:
                    del current_headers[k]

                # 记录新标题
                current_headers[f"H{level}"] = header_text

                # 遇到新标题，通常意味着语义转折，把之前积攒的正文先切分出去
                if current_chunk_lines:
                    text = "\n".join(current_chunk_lines)
                    chunks.append(self._build_chunk(text, current_headers, source_meta))
                    current_chunk_lines = []
                    current_chunk_size = 0
                continue

            # 4. 处理普通正文段落
            current_chunk_lines.append(line)
            current_chunk_size += len(line)

            # 如果正文太长，基于标点符号进行软切分 (避免硬切断句子)

            if current_chunk_size >= self.max_chunk_size:
                text = "\n".join(current_chunk_lines)
                chunks.append(self._build_chunk(text, current_headers, source_meta))
                current_chunk_lines = current_chunk_lines[-self.overlap_lines_count:]    # 保留重叠部分，其他部分丢弃
                current_chunk_size = sum(len(l) for l in current_chunk_lines)   # 重新计算保留下来的字数

        # 收尾：把最后剩下的内容装进 Chunk
        if current_chunk_lines:
            text = "\n".join(current_chunk_lines)
            chunks.append(self._build_chunk(text, current_headers, source_meta))

        return chunks

    def _build_chunk(self, text: str, headers: Dict[str, str], source_meta: Dict[str, Any], has_table: bool = False) -> \
    Dict[str, Any]:
        """构建标准化的 Chunk 数据结构"""
        # 将标题树和来源元数据合并
        metadata = {**source_meta, **headers, "has_table": has_table}

        return {
            "chunk_id": str(uuid.uuid4()),
            "text": text,
            "metadata": metadata
        }