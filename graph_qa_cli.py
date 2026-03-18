"""
Graph-RAG 交互式问答系统
========================
基于本地知识图谱的智能问答
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Optional

import networkx as nx
from zhipuai import ZhipuAI


class GraphQA:
    """基于知识图谱的问答系统"""

    def __init__(
        self,
        graph_path: str = "knowledge_graph.gml",
        triples_path: str = "triples.json",
        api_key: str = None
    ):
        """初始化问答系统"""
        print("🔧 正在加载知识图谱...")

        # 加载图谱
        self.graph = nx.read_gml(graph_path)
        print(f"  ✓ 节点数: {self.graph.number_of_nodes()}")
        print(f"  ✓ 边数: {self.graph.number_of_edges()}")

        # 加载三元组
        with open(triples_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.triples = [t for t in data["triples"]]
        print(f"  ✓ 三元组数: {len(self.triples)}")

        # 初始化 LLM（用于复杂推理）
        self.client = ZhipuAI(api_key=api_key) if api_key else None

        # 构建实体索引（用于快速查找）
        self.entity_index = set(self.graph.nodes())

        print("✓ 知识图谱加载完成！\n")

    def query(self, question: str) -> str:
        """
        处理用户问题

        Args:
            question: 用户问题

        Returns:
            回答
        """
        print(f"\n{'='*50}")
        print(f"问题: {question}")
        print(f"{'='*50}")

        # 1. 识别问题中的实体
        entities = self._extract_entities(question)
        print(f"📌 识别实体: {', '.join(entities) if entities else '未找到'}")

        # 2. 检索相关子图
        context = self._retrieve_context(entities)

        # 3. 生成回答
        answer = self._generate_answer(question, context, entities)

        return answer

    def _extract_entities(self, text: str) -> List[str]:
        """从文本中提取存在的实体"""
        found = []

        for entity in self.entity_index:
            if entity.lower() in text.lower():
                found.append(entity)

        return found

    def _retrieve_context(self, entities: List[str]) -> Dict:
        """
        检索与实体相关的上下文

        返回:
            {
                "direct_relations": 直接关系,
                "paths": 路径信息,
                "neighbors": 邻居信息
            }
        """
        context = {
            "direct_relations": [],
            "paths": [],
            "neighbors": {}
        }

        if not entities:
            return context

        # 收集所有相关实体的邻居
        for entity in entities:
            if entity not in self.graph:
                continue

            # 直接关系
            for neighbor in self.graph.neighbors(entity):
                rel = self.graph[entity][neighbor].get('relation', '相关')
                context["direct_relations"].append({
                    "from": entity,
                    "relation": rel,
                    "to": neighbor
                })
                context["neighbors"][neighbor] = list(self.graph.neighbors(neighbor))

            # 反向关系（指向该实体的）
            for predecessor in self.graph.predecessors(entity):
                rel = self.graph[predecessor][entity].get('relation', '相关')
                context["direct_relations"].append({
                    "from": predecessor,
                    "relation": rel,
                    "to": entity
                })

        # 实体间路径（如果识别出多个实体）
        if len(entities) >= 2:
            for i, start in enumerate(entities):
                for end in entities[i+1:]:
                    if start in self.graph and end in self.graph:
                        try:
                            path = nx.shortest_path(self.graph, start, end)
                            if len(path) > 1:
                                path_rels = []
                                for j in range(len(path) - 1):
                                    rel = self.graph[path[j]][path[j+1]].get('relation', '相关')
                                    path_rels.append(f"{path[j]} --[{rel}]-->")

                                path_rels.append(path[-1])
                                context["paths"].append(" --> ".join(path_rels))
                        except (nx.NetworkXNoPath, nx.NodeNotFound):
                            pass

        return context

    def _generate_answer(
        self,
        question: str,
        context: Dict,
        entities: List[str]
    ) -> str:
        """生成回答"""

        # 如果没有找到实体，返回提示
        if not entities:
            return (
                "❓ 我在知识图谱中没有找到相关的实体。\n"
                f"图谱中的主要实体包括:\n"
                f"  {self._get_top_entities()}"
            )

        # 构建上下文描述
        context_desc = self._format_context(context)

        # 如果有 LLM，使用 LLM 生成自然回答
        if self.client:
            return self._llm_generate(question, context_desc, entities)

        # 简单规则回答
        return self._rule_generate(question, context)

    def _format_context(self, context: Dict) -> str:
        """格式化上下文"""
        parts = []

        if context["direct_relations"]:
            parts.append("\n【直接关系】")
            for rel in context["direct_relations"][:10]:
                parts.append(f"  • {rel['from']} --[{rel['relation']}]--> {rel['to']}")

        if context["paths"]:
            parts.append("\n【实体关联路径】")
            for path in context["paths"][:3]:
                parts.append(f"  • {path}")

        return "\n".join(parts)

    def _llm_generate(
        self,
        question: str,
        context_desc: str,
        entities: List[str]
    ) -> str:
        """使用 LLM 生成回答"""
        prompt = f"""你是一个基于知识图谱的问答助手。请根据以下知识图谱信息回答用户问题。

知识图谱信息:
{context_desc}

用户问题: {question}

请基于图谱信息给出准确、简洁的回答。如果图谱信息不足以回答问题，请说明。

回答格式：
- 直接回答问题
- 引用相关的图谱关系
- 如果需要推理，说明推理过程"""

        try:
            response = self.client.chat.completions.create(
                model="glm-4-flash",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=500
            )

            answer = response.choices[0].message.content
            return f"\n📖 回答:\n{answer}"

        except Exception as e:
            return f"⚠️  LLM 生成失败: {e}\n\n{self._format_context(context)}"

    def _rule_generate(self, question: str, context: Dict) -> str:
        """规则生成回答"""
        answer = ["\n📊 基于图谱的回答:"]

        if context["direct_relations"]:
            answer.append("\n直接相关:")
            for rel in context["direct_relations"][:5]:
                answer.append(f"  • {rel['from']} {rel['relation']} {rel['to']}")

        if context["paths"]:
            answer.append("\n关联路径:")
            for path in context["paths"][:2]:
                answer.append(f"  • {path}")

        return "\n".join(answer)

    def _get_top_entities(self, n: int = 10) -> str:
        """获取主要实体列表"""
        centrality = nx.degree_centrality(self.graph)
        top = sorted(centrality.items(), key=lambda x: -x[1])[:n]
        return ", ".join([e[0] for e in top])

    def explore_entity(self, entity: str, depth: int = 2):
        """探索单个实体的周边"""
        if entity not in self.graph:
            return f"❌ 实体 '{entity}' 不在图谱中"

        print(f"\n{'='*50}")
        print(f"探索实体: {entity}")
        print(f"{'='*50}")

        # 基本信息
        node_data = self.graph.nodes[entity]
        print(f"\n属性:")
        for k, v in node_data.items():
            print(f"  {k}: {v}")

        # 直接关系
        print(f"\n直接关系:")
        neighbors = list(self.graph.neighbors(entity))
        print(f"  出度邻居 ({len(neighbors)}): {', '.join(neighbors[:10])}")

        predecessors = list(self.graph.predecessors(entity))
        print(f"  入度邻居 ({len(predecessors)}): {', '.join(predecessors[:10])}")

        # 二度关系
        if depth >= 2:
            print(f"\n二度关系:")
            for neighbor in neighbors[:3]:
                second_hop = list(self.graph.neighbors(neighbor))
                second_hop = [n for n in second_hop if n != entity]
                if second_hop:
                    rel = self.graph[entity][neighbor].get('relation', '相关')
                    print(f"  通过 [{rel}] {neighbor} 可以到达:")
                    print(f"    {', '.join(second_hop[:5])}")

    def show_stats(self):
        """显示图谱统计"""
        print(f"\n{'='*50}")
        print(f"知识图谱统计")
        print(f"{'='*50}")

        print(f"\n节点数: {self.graph.number_of_nodes()}")
        print(f"边数: {self.graph.number_of_edges()}")

        # 中心性
        centrality = nx.degree_centrality(self.graph)
        print(f"\n度中心性 Top 10:")
        for i, (node, score) in enumerate(sorted(centrality.items(), key=lambda x: -x[1])[:10], 1):
            degree = self.graph.degree(node)
            print(f"  {i:2}. {node} (连接={degree}, 中心性={score:.3f})")

        # 关系类型
        rel_types = {}
        for u, v, data in self.graph.edges(data=True):
            rel = data.get('relation', '相关')
            rel_types[rel] = rel_types.get(rel, 0) + 1

        print(f"\n关系类型分布:")
        for rel, count in sorted(rel_types.items(), key=lambda x: -x[1])[:10]:
            print(f"  [{rel}]: {count} 次")


def interactive_mode():
    """交互式问答模式"""
    api_key = "9a246d0f16a0413791f0a8723aba5b65.uenChOyoHRWFqMfa"

    qa = GraphQA(api_key=api_key)

    print("\n" + "🚀" * 25)
    print("Graph-RAG 交互式问答系统")
    print("🚀" * 25)
    print("\n可用命令:")
    print("  直接输入问题  - 提问")
    print("  /explore <实体>  - 探索实体详情")
    print("  /stats  - 显示图谱统计")
    print("  /entities  - 列出所有实体")
    print("  /help  - 显示帮助")
    print("  /quit 或 /exit  - 退出")
    print("")

    while True:
        try:
            user_input = input("\n🤖 请输入问题: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ['/quit', '/exit', 'quit', 'exit']:
                print("\n👋 再见！")
                break

            if user_input == '/help':
                print("\n可用命令:")
                print("  直接输入问题  - 提问")
                print("  /explore <实体>  - 探索实体详情")
                print("  /stats  - 显示图谱统计")
                print("  /entities  - 列出所有实体")
                print("  /quit 或 /exit  - 退出")
                continue

            if user_input == '/stats':
                qa.show_stats()
                continue

            if user_input == '/entities':
                print(f"\n所有实体 (共{len(qa.entity_index)}个):")
                for i, entity in enumerate(sorted(qa.entity_index), 1):
                    print(f"  {i:3}. {entity}")
                continue

            if user_input.startswith('/explore '):
                entity = user_input[9:].strip()
                qa.explore_entity(entity)
                continue

            # 普通问答
            answer = qa.query(user_input)
            print(answer)

        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            print(f"\n❌ 错误: {e}")


if __name__ == "__main__":
    interactive_mode()
