"""
语义向量预计算脚本 (使用智谱AI Embedding API)
================================================
将知识图谱中的所有实体转换为 embedding 向量

运行方式: python generate_embeddings.py
"""

import json
import time
from pathlib import Path
from typing import List, Dict

import networkx as nx
from zhipuai import ZhipuAI


class ZhipuEmbeddingGenerator:
    """使用智谱AI API生成embedding"""

    def __init__(self, api_key: str = None):
        self.client = ZhipuAI(api_key=api_key or "9a246d0f16a0413791f0a8723aba5b65.uenChOyoHRWFqMfa")
        self.batch_size = 10  # 每次处理10个实体

    def encode_batch(self, texts: List[str]) -> List[List[float]]:
        """批量生成embedding"""
        try:
            response = self.client.embeddings.create(
                model="embedding-3",  # 智谱embedding模型
                input=texts
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            print(f"  ⚠️ API调用失败: {e}")
            # 返回零向量
            return [[0.0] * 1024 for _ in texts]


def main():
    print("\n" + "=" * 50)
    print("语义向量预计算 (智谱AI Embedding)")
    print("=" * 50)

    # 1. 加载知识图谱
    graph_path = Path("knowledge_graph.gml")
    if not graph_path.exists():
        print(f"❌ 图谱文件不存在: {graph_path}")
        return

    print(f"\n📂 加载图谱: {graph_path}")
    graph = nx.read_gml(graph_path)
    entities = list(graph.nodes())

    print(f"✓ 实体数量: {len(entities)}")
    print(f"  示例实体: {entities[:5]}")

    # 2. 初始化embedding生成器
    print(f"\n🤖 初始化智谱AI Embedding...")
    generator = ZhipuEmbeddingGenerator()
    print(f"✓ 模型: embedding-3")
    print(f"✓ 向量维度: 1024")

    # 3. 批量生成向量
    print(f"\n🔄 开始生成向量 (每批{generator.batch_size}个)...")

    embeddings = {}
    start_time = time.time()

    for i in range(0, len(entities), generator.batch_size):
        batch = entities[i:i + generator.batch_size]
        print(f"  批次 {i//generator.batch_size + 1}/{(len(entities)-1)//generator.batch_size + 1}: {batch}")

        # 生成这批的embedding
        batch_embeddings = generator.encode_batch(batch)

        # 保存结果
        for entity, embedding in zip(batch, batch_embeddings):
            embeddings[entity] = embedding

        # 避免API限流
        time.sleep(0.5)

    elapsed = time.time() - start_time

    # 4. 保存向量
    output_path = Path("entity_embeddings.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(embeddings, f, ensure_ascii=False, indent=2)

    print(f"\n✓ 向量已保存: {output_path}")
    print(f"  文件大小: {output_path.stat().st_size / 1024:.1f} KB")

    # 5. 统计信息
    vector_dim = len(list(embeddings.values())[0])
    print(f"\n📊 预计算完成！")
    print(f"  - 实体数量: {len(embeddings)}")
    print(f"  - 向量维度: {vector_dim}")
    print(f"  - 处理时间: {elapsed:.2f} 秒")

    # 6. 展示示例
    print(f"\n📝 向量示例:")
    for entity, vector in list(embeddings.items())[:3]:
        print(f"  {entity}:")
        print(f"    维度: {len(vector)}")
        print(f"    前3维: [{vector[0]:.6f}, {vector[1]:.6f}, {vector[2]:.6f}]")

    print("\n✓ 预计算完成！现在可以在问答系统中使用语义匹配了")


if __name__ == "__main__":
    main()
