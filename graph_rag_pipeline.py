"""
工业级 Graph-RAG 流水线
========================
从 PDF 文档到知识图谱的完整处理链路

架构层次：
1. 解析层 - 使用 PyMuPDF 解析 PDF
2. 提取层 - LLM 进行三元组生成
3. 清洗层 - 实体消歧与去重
4. 存储层 - 写入图数据库（NetworkX）
"""

import json
import re
import time
from pathlib import Path
from typing import List, Dict, Set, Tuple
from dataclasses import dataclass, field
from collections import defaultdict

import networkx as nx
import pymupdf4llm
from zhipuai import ZhipuAI

# ============================================
# 数据结构定义
# ============================================

@dataclass
class Triple:
    """三元组数据结构"""
    subject: str
    relation: str
    object: str
    chunk_id: int = 0
    confidence: float = 1.0

    def to_dict(self) -> dict:
        return {
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "chunk_id": self.chunk_id,
            "confidence": self.confidence
        }

    def to_tuple(self) -> Tuple[str, str, str]:
        return (self.subject, self.relation, self.object)

    def __hash__(self):
        return hash((self.subject.lower(), self.relation.lower(), self.object.lower()))


@dataclass
class Entity:
    """实体数据结构"""
    name: str
    type: str  # 公司、人物、技术、产品、日期、其他
    aliases: Set[str] = field(default_factory=set)
    mentions: int = 0

    def add_alias(self, alias: str):
        """添加别名"""
        if alias.lower() != self.name.lower():
            self.aliases.add(alias)

    def matches(self, text: str) -> bool:
        """检查文本是否匹配该实体（包括别名）"""
        text_lower = text.lower()
        if self.name.lower() == text_lower:
            return True
        return any(alias.lower() == text_lower for alias in self.aliases)


# ============================================
# 第一层：解析层 (Document Parsing)
# ============================================

class DocumentParser:
    """文档解析器 - 将 PDF 转换为文本 Chunks"""

    def __init__(self, chunk_size: int = 2000, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def parse_pdf(self, pdf_path: str) -> List[Dict]:
        """
        解析 PDF 文件，返回分块后的文本

        Args:
            pdf_path: PDF 文件路径

        Returns:
            包含 chunk_id 和 text 的字典列表
        """
        print(f"\n{'='*50}")
        print(f"第一层：解析 PDF 文档")
        print(f"{'='*50}")
        print(f"文件路径: {pdf_path}")

        # 使用 pymupdf4lma 提取文本
        md_text = pymupdf4llm.to_markdown(pdf_path)
        print(f"✓ 提取文本长度: {len(md_text):,} 字符")

        # 清理文本
        md_text = self._clean_text(md_text)

        # 分块
        chunks = self._split_into_chunks(md_text)
        print(f"✓ 分块数量: {len(chunks)}")
        print(f"  - 每块大小: ~{self.chunk_size} 字符")
        print(f"  - 重叠大小: {self.overlap} 字符")

        return chunks

    def _clean_text(self, text: str) -> str:
        """清理文本，移除多余空白和特殊字符"""
        # 移除多余空行
        text = re.sub(r'\n{3,}', '\n\n', text)
        # 移除页面标记等
        text = re.sub(r'\|\s*\d+\s*\|', '|', text)
        return text.strip()

    def _split_into_chunks(self, text: str) -> List[Dict]:
        """将文本分割成重叠的 Chunks"""
        chunks = []
        start = 0
        chunk_id = 0

        while start < len(text):
            end = start + self.chunk_size

            # 尝试在句子边界分割
            if end < len(text):
                # 寻找最近的句号、问号或换行
                for boundary in ['。', '！', '？', '\n\n', '！', '. ']:
                    last_boundary = text.rfind(boundary, start, end)
                    if last_boundary > start + self.chunk_size // 2:
                        end = last_boundary + len(boundary)
                        break

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "start": start,
                    "end": end
                })
                chunk_id += 1

            start = end - self.overlap

        return chunks


# ============================================
# 第二层：提取层 (Triple Extraction with LLM)
# ============================================

class TripleExtractor:
    """三元组提取器 - 使用滑动窗口策略"""

    EXTRACTION_PROMPT = """你是一个专业的知识图谱专家。请阅读以下文本，提取其中的实体和它们之间的关系。

输出要求：
- 仅输出 JSON 格式的列表，包含 [Subject, Relation, Object]
- Subject 和 Object 是实体，Relation 是它们之间的关系

实体类型：
- 公司: 公司名称、组织机构
- 人物: 人名、角色
- 技术: 技术名称、协议、方法
- 产品: 产品名、服务名
- 日期: 时间、日期
- 概念: 业务概念、需求、功能

关系类型（示例）：
- 包含、属于、需要、涉及、用于、管理、处理、发送、接收、依赖

注意事项：
1. 只提取文本中明确陈述的关系，不要推测
2. 同一实体可能以不同形式出现（如"订单"、"包裹"等）
3. 关系应该简洁明确（2-4个字）
4. 忽略通用词汇和停用词

已有实体列表（用于指代消解）：
{existing_entities}

文本内容：
{chunk_text}

输出 JSON 格式示例：
[
    ["包裹", "包含", "商品"],
    ["系统", "需要", "订单信息"]
]

请只输出 JSON 数组，不要有任何其他文字："""

    def __init__(self, api_key: str = None):
        """初始化智谱AI客户端"""
        self.client = ZhipuAI(api_key=api_key) if api_key else None

    def extract_from_chunks(self, chunks: List[Dict]) -> List[Triple]:
        """
        使用滑动窗口策略从所有 Chunks 中提取三元组

        Args:
            chunks: 文本块列表

        Returns:
            提取的三元组列表
        """
        print(f"\n{'='*50}")
        print(f"第二层：三元组提取（滑动窗口）")
        print(f"{'='*50}")

        all_triples = []
        all_entities = set()  # 跨 Chunk 的实体集合，用于指代消解

        for i, chunk in enumerate(chunks):
            print(f"\n处理 Chunk {i+1}/{len(chunks)} "
                  f"(字符: {len(chunk['text'])})...")

            triples = self._extract_from_single_chunk(
                chunk['text'],
                chunk['chunk_id'],
                existing_entities=list(all_entities)
            )

            print(f"  提取三元组: {len(triples)} 个")

            # 收集新实体
            for triple in triples:
                all_entities.add(triple.subject)
                all_entities.add(triple.object)

            all_triples.extend(triples)

        print(f"\n✓ 总计提取三元组: {len(all_triples)} 个")
        print(f"✓ 发现唯一实体: {len(all_entities)} 个")

        return all_triples

    def _extract_from_single_chunk(
        self,
        text: str,
        chunk_id: int,
        existing_entities: List[str]
    ) -> List[Triple]:
        """从单个 Chunk 提取三元组"""
        if not self.client:
            # 如果没有 API key，使用模拟提取
            return self._mock_extract(text, chunk_id)

        prompt = self.EXTRACTION_PROMPT.format(
            chunk_text=text[:4000],  # 限制长度
            existing_entities=json.dumps(list(existing_entities), ensure_ascii=False)
        )

        try:
            response = self.client.chat.completions.create(
                model="glm-4-flash",  # 使用智谱的flash模型，速度快
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=2000
            )

            result_text = response.choices[0].message.content
            return self._parse_llm_output(result_text, chunk_id)

        except Exception as e:
            print(f"  ⚠️  LLM 调用失败: {e}")
            return self._mock_extract(text, chunk_id)

    def _parse_llm_output(self, text: str, chunk_id: int) -> List[Triple]:
        """解析 LLM 输出为 Triple 对象"""
        triples = []

        # 尝试提取 JSON
        json_match = re.search(r'\[\s*\[.*?\]\s*(?:,\s*\[.*?\]\s*)*\]', text, re.DOTALL)
        if not json_match:
            json_match = re.search(r'\[.*?\]', text, re.DOTALL)

        if json_match:
            try:
                data = json.loads(json_match.group(0))
                for item in data:
                    if isinstance(item, list) and len(item) >= 3:
                        triples.append(Triple(
                            subject=str(item[0]).strip(),
                            relation=str(item[1]).strip(),
                            object=str(item[2]).strip(),
                            chunk_id=chunk_id
                        ))
            except json.JSONDecodeError:
                pass

        return triples

    def _mock_extract(self, text: str, chunk_id: int) -> List[Triple]:
        """模拟提取（当没有 LLM API 时）"""
        triples = []

        # 简单的关键词匹配模式
        patterns = [
            (r'(\w+)\s*[包含属于涉及用于管理]+\s*(\w+)', "包含"),
            (r'(\w+)\s*[需要需求]+\s*(\w+)', "需要"),
            (r'(\w+)\s*[发送接收]+\s*(\w+)', "发送"),
            (r'(\w+)\s*[可以能够]+\s*(\w+)', "可以"),
        ]

        for pattern, default_rel in patterns:
            for match in re.finditer(pattern, text):
                s, o = match.groups()
                if len(s) > 1 and len(o) > 1:
                    triples.append(Triple(
                        subject=s,
                        relation=default_rel,
                        object=o,
                        chunk_id=chunk_id
                    ))

        return triples


# ============================================
# 第三层：清洗层 (Entity Resolution & Dedup)
# ============================================

class GraphCleaner:
    """图谱清洗器 - 实体消歧与去重"""

    def __init__(self, similarity_threshold: float = 0.85):
        self.similarity_threshold = similarity_threshold

    def clean_and_deduplicate(
        self,
        triples: List[Triple]
    ) -> Tuple[List[Triple], Dict[str, Entity]]:
        """
        清洗三元组，进行实体消歧和去重

        Args:
            triples: 原始三元组列表

        Returns:
            (清洗后的三元组, 实体字典)
        """
        print(f"\n{'='*50}")
        print(f"第三层：实体消歧与去重")
        print(f"{'='*50}")

        # 1. 构建实体字典
        entity_dict = self._build_entity_dict(triples)
        print(f"✓ 原始实体数量: {len(entity_dict)}")

        # 2. 实体消歧（合并相似实体）
        merged_entities = self._merge_similar_entities(entity_dict)
        print(f"✓ 消歧后实体数量: {len(merged_entities)}")

        # 3. 使用合并后的实体更新三元组
        cleaned_triples = self._update_triples_with_merged_entities(
            triples, merged_entities
        )

        # 4. 去重三元组
        unique_triples = self._deduplicate_triples(cleaned_triples)
        print(f"✓ 原始三元组: {len(triples)}")
        print(f"✓ 去重后三元组: {len(unique_triples)}")

        return unique_triples, merged_entities

    def _build_entity_dict(self, triples: List[Triple]) -> Dict[str, Entity]:
        """从三元组构建实体字典"""
        entities = {}

        for triple in triples:
            for name in [triple.subject, triple.object]:
                name_clean = name.strip()
                if name_clean and len(name_clean) > 1:
                    if name_clean not in entities:
                        entities[name_clean] = Entity(
                            name=name_clean,
                            type="未知"
                        )
                    entities[name_clean].mentions += 1

        return entities

    def _merge_similar_entities(
        self,
        entities: Dict[str, Entity]
    ) -> Dict[str, Entity]:
        """合并相似的实体（基于字符串相似度）"""
        merged = {}
        processed = set()

        entity_names = sorted(entities.keys(), key=lambda x: -len(x))

        for name in entity_names:
            if name in processed:
                continue

            # 查找相似实体
            main_entity = entities[name]
            processed.add(name)

            for other_name in entity_names:
                if other_name in processed:
                    continue

                # 计算相似度
                similarity = self._string_similarity(name, other_name)

                if similarity >= self.similarity_threshold:
                    # 合并到主实体
                    main_entity.add_alias(other_name)
                    main_entity.mentions += entities[other_name].mentions
                    processed.add(other_name)

                    if len(other_name) > len(main_entity.name):
                        # 保留更长的名称作为主名称
                        old_name = main_entity.name
                        main_entity.name = other_name
                        main_entity.add_alias(old_name)

            merged[main_entity.name] = main_entity

        # 打印合并信息
        print(f"\n实体合并示例：")
        for entity in list(merged.values())[:5]:
            if entity.aliases:
                aliases_str = ", ".join(list(entity.aliases)[:3])
                print(f"  '{entity.name}' ← 合并了: {aliases_str}")

        return merged

    def _string_similarity(self, s1: str, s2: str) -> float:
        """计算两个字符串的相似度"""
        # 简单的 Jaccard 相似度
        set1 = set(s1.lower())
        set2 = set(s2.lower())
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        return intersection / union if union > 0 else 0

    def _update_triples_with_merged_entities(
        self,
        triples: List[Triple],
        merged_entities: Dict[str, Entity]
    ) -> List[Triple]:
        """使用合并后的实体更新三元组"""
        updated = []

        # 构建名称映射
        name_mapping = {}
        for entity in merged_entities.values():
            # 主名称映射到自己
            name_mapping[entity.name.lower()] = entity.name
            # 别名映射到主名称
            for alias in entity.aliases:
                name_mapping[alias.lower()] = entity.name

        for triple in triples:
            new_subject = name_mapping.get(
                triple.subject.lower(),
                triple.subject
            )
            new_object = name_mapping.get(
                triple.object.lower(),
                triple.object
            )

            updated.append(Triple(
                subject=new_subject,
                relation=triple.relation,
                object=new_object,
                chunk_id=triple.chunk_id,
                confidence=triple.confidence
            ))

        return updated

    def _deduplicate_triples(self, triples: List[Triple]) -> List[Triple]:
        """去重三元组"""
        seen = set()
        unique = []

        for triple in triples:
            # 标准化后比较
            key = (
                triple.subject.lower(),
                triple.relation.lower(),
                triple.object.lower()
            )

            if key not in seen:
                seen.add(key)
                unique.append(triple)

        return unique


# ============================================
# 第四层：存储层 (Graph Database)
# ============================================

class GraphStorage:
    """图存储层 - 使用 NetworkX 构建并存储知识图谱"""

    def __init__(self):
        self.graph = nx.DiGraph()

    def build_graph(
        self,
        triples: List[Triple],
        entities: Dict[str, Entity]
    ) -> nx.DiGraph:
        """从三元组构建知识图谱"""
        print(f"\n{'='*50}")
        print(f"第四层：构建知识图谱")
        print(f"{'='*50}")

        # 添加节点（实体）
        for entity_name, entity in entities.items():
            self.graph.add_node(
                entity_name,
                type=entity.type,
                mentions=entity.mentions,
                aliases=list(entity.aliases)
            )

        print(f"✓ 添加节点: {self.graph.number_of_nodes()} 个")

        # 添加边（关系）
        relation_count = defaultdict(int)
        for triple in triples:
            self.graph.add_edge(
                triple.subject,
                triple.object,
                relation=triple.relation,
                confidence=triple.confidence
            )
            relation_count[triple.relation] += 1

        print(f"✓ 添加边: {self.graph.number_of_edges()} 条")

        # 打印关系统计
        print(f"\n关系类型分布：")
        for rel, count in sorted(relation_count.items(),
                                key=lambda x: -x[1])[:10]:
            print(f"  [{rel}]: {count} 次")

        return self.graph

    def analyze_graph(self) -> Dict:
        """分析图谱统计信息"""
        print(f"\n{'='*50}")
        print(f"图谱分析")
        print(f"{'='*50}")

        stats = {
            "节点数": self.graph.number_of_nodes(),
            "边数": self.graph.number_of_edges(),
            "密度": nx.density(self.graph),
        }

        # 度中心性
        if self.graph.number_of_nodes() > 0:
            centrality = nx.degree_centrality(self.graph)
            top_nodes = sorted(centrality.items(),
                             key=lambda x: -x[1])[:10]

            print(f"\n最重要实体（度中心性）：")
            for node, score in top_nodes:
                degree = self.graph.degree(node)
                print(f"  {node}: 连接数={degree}, 中心性={score:.3f}")

            stats["top_entities"] = top_nodes

        return stats

    def visualize_graph(
        self,
        output_path: str = "knowledge_graph.png",
        max_nodes: int = 50
    ):
        """可视化知识图谱"""
        import matplotlib.pyplot as plt

        print(f"\n正在生成可视化...")

        # 如果节点太多，只保留重要的
        if self.graph.number_of_nodes() > max_nodes:
            centrality = nx.degree_centrality(self.graph)
            top_nodes = sorted(centrality.items(),
                             key=lambda x: -x[1])[:max_nodes]
            subgraph = self.graph.subgraph([n for n, _ in top_nodes])
        else:
            subgraph = self.graph

        fig, ax = plt.subplots(figsize=(16, 12))

        # 布局
        pos = nx.spring_layout(subgraph, k=2, iterations=50, seed=42)

        # 绘制节点
        nx.draw_networkx_nodes(
            subgraph, pos,
            node_color='lightblue',
            node_size=2000,
            alpha=0.8,
            ax=ax
        )

        # 绘制边
        nx.draw_networkx_edges(
            subgraph, pos,
            edge_color='gray',
            arrows=True,
            arrowsize=20,
            width=1.5,
            alpha=0.5,
            ax=ax
        )

        # 节点标签
        nx.draw_networkx_labels(
            subgraph, pos,
            font_size=10,
            font_weight='bold',
            ax=ax
        )

        # 边标签
        edge_labels = nx.get_edge_attributes(subgraph, 'relation')
        nx.draw_networkx_edge_labels(
            subgraph, pos,
            edge_labels,
            font_size=8,
            ax=ax
        )

        ax.set_title("知识图谱可视化", fontsize=16, fontweight='bold')
        ax.axis('off')

        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ 图谱已保存: {output_path}")
        plt.close()

    def query_paths(self, start: str, end: str) -> List[List[str]]:
        """查询两个实体之间的路径"""
        try:
            paths = list(nx.all_simple_paths(
                self.graph, start, end, cutoff=3
            ))
            return paths
        except (nx.NodeNotFound, nx.NetworkXNoPath):
            return []

    def save_graph(self, output_path: str):
        """保存图谱到文件"""
        # 保存为 GML 格式
        nx.write_gml(self.graph, output_path)
        print(f"✓ 图谱已保存: {output_path}")

    def export_triples(self, triples: List[Triple], output_path: str):
        """导出三元组到 JSON"""
        data = {
            "triples": [t.to_dict() for t in triples],
            "count": len(triples)
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"✓ 三元组已导出: {output_path}")


# ============================================
# 完整流水线
# ============================================

class GraphRAGPipeline:
    """完整的 Graph-RAG 处理流水线"""

    def __init__(self, api_key: str = None):
        self.parser = DocumentParser(chunk_size=2000, overlap=200)
        self.extractor = TripleExtractor(api_key=api_key)
        self.cleaner = GraphCleaner()
        self.storage = GraphStorage()

    def process(self, pdf_path: str, output_dir: str = ".") -> Dict:
        """
        处理 PDF 文件，生成知识图谱

        Args:
            pdf_path: PDF 文件路径
            output_dir: 输出目录

        Returns:
            处理结果统计
        """
        start_time = time.time()

        print("\n" + "🚀" * 25)
        print("Graph-RAG 工业级流水线")
        print("🚀" * 25)

        # 第一步：解析
        chunks = self.parser.parse_pdf(pdf_path)

        # 第二步：提取
        triples = self.extractor.extract_from_chunks(chunks)

        # 第三步：清洗
        cleaned_triples, entities = self.cleaner.clean_and_deduplicate(triples)

        # 第四步：存储与构建图谱
        graph = self.storage.build_graph(cleaned_triples, entities)
        stats = self.storage.analyze_graph()

        # 导出结果
        output_dir = Path(output_dir)
        self.storage.export_triples(
            cleaned_triples,
            output_dir / "triples.json"
        )
        self.storage.save_graph(output_dir / "knowledge_graph.gml")
        self.storage.visualize_graph(
            output_dir / "knowledge_graph.png"
        )

        # 统计
        elapsed = time.time() - start_time
        stats["处理时间"] = f"{elapsed:.2f}秒"

        print(f"\n{'='*50}")
        print(f"✓ 流水线处理完成！")
        print(f"{'='*50}")
        print(f"处理时间: {stats['处理时间']}")
        print(f"输出文件:")
        print(f"  - triples.json (三元组)")
        print(f"  - knowledge_graph.gml (图谱数据)")
        print(f"  - knowledge_graph.png (可视化)")

        return stats


# ============================================
# 主程序
# ============================================

def main():
    """主程序"""
    import os

    pdf_path = "/Users/lizhichao/Downloads/FBA发货合单需求文档.pdf"

    if not Path(pdf_path).exists():
        print(f"❌ 文件不存在: {pdf_path}")
        return

    # 智谱AI API key
    api_key = "9a246d0f16a0413791f0a8723aba5b65.uenChOyoHRWFqMfa"

    # 创建流水线
    pipeline = GraphRAGPipeline(api_key=api_key)

    # 处理 PDF
    stats = pipeline.process(pdf_path, output_dir=".")

    return stats


if __name__ == "__main__":
    main()
