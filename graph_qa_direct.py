"""
直接问答接口 - 在对话中调用
"""

import json
import networkx as nx
from zhipuai import ZhipuAI


class DirectGraphQA:
    """直接问答类 - 用于对话内调用"""

    def __init__(self):
        self.graph = nx.read_gml("knowledge_graph.gml")
        with open("triples.json", 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.triples = data["triples"]
        self.entity_index = set(self.graph.nodes())
        self.client = ZhipuAI(api_key="9a246d0f16a0413791f0a8723aba5b65.uenChOyoHRWFqMfa")

    def ask(self, question: str) -> str:
        """直接回答问题"""
        # 1. 识别实体
        entities = [e for e in self.entity_index if e.lower() in question.lower()]

        if not entities:
            top_entities = sorted(
                nx.degree_centrality(self.graph).items(),
                key=lambda x: -x[1]
            )[:10]
            return f"未在图谱中找到相关实体。\n\n主要实体: {', '.join([e[0] for e in top_entities])}"

        # 2. 检索上下文
        context = []
        for entity in entities:
            # 出边
            for neighbor in self.graph.neighbors(entity):
                rel = self.graph[entity][neighbor].get('relation', '相关')
                context.append(f"{entity} --[{rel}]--> {neighbor}")
            # 入边
            for pred in self.graph.predecessors(entity):
                rel = self.graph[pred][entity].get('relation', '相关')
                context.append(f"{pred} --[{rel}]--> {entity}")

        context_str = "\n".join(context[:20])

        # 3. LLM 生成回答
        prompt = f"""基于以下知识图谱信息回答问题。

图谱信息:
{context_str}

问题: {question}

请给出准确简洁的回答。"""

        try:
            response = self.client.chat.completions.create(
                model="glm-4-flash",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=500
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"检索到相关关系:\n{context_str}"


# 全局实例
_qa_system = None


def answer_question(question: str) -> str:
    """回答问题的入口函数"""
    global _qa_system
    if _qa_system is None:
        _qa_system = DirectGraphQA()
    return _qa_system.ask(question)


if __name__ == "__main__":
    # 测试
    print(answer_question("合单涉及哪些内容？"))
