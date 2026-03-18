"""
极简版 Graph-RAG 模拟
====================
将 QKV 理论和知识图谱串联起来的实战演示

核心思想：
- K (Key) = 实体节点
- Q (Query) = 问题中的实体
- V (Value) = 关系和内容
"""

import networkx as nx
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 设置中文字体（解决中文显示问题）
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'STHeiti']
plt.rcParams['axes.unicode_minus'] = False


# ============================================
# 第一步：构建知识图谱 (The Knowledge Graph)
# ============================================
def build_knowledge_graph():
    """
    构建关于"AI 芯片代工"的微型知识库

    模拟原始文档：
    - "苹果公司设计了 A19 芯片。"
    - "台积电利用 2nm 工艺代工了 A19 芯片。"
    """
    print("=" * 50)
    print("第一步：构建知识图谱")
    print("=" * 50)

    # 1. 创建有向图
    G = nx.DiGraph()

    # 2. 添加实体（节点）和关系（边）
    # 这里的实体就是我们的 Key (K)
    edges = [
        ("苹果公司", "A19芯片", "设计"),
        ("台积电", "A19芯片", "代工"),
        ("台积电", "2nm工艺", "拥有"),
        ("A19芯片", "2nm工艺", "采用"),
        # 额外添加一些边让图谱更丰富
        ("英伟达", "H100芯片", "设计"),
        ("台积电", "H100芯片", "代工"),
        ("H100芯片", "4nm工艺", "采用"),
    ]

    for source, target, relation in edges:
        G.add_edge(source, target, relation=relation)
        print(f"  添加三元组: ({source}) --[{relation}]--> ({target})")

    print(f"\n✓ 图谱构建完成！")
    print(f"  - 实体数量: {G.number_of_nodes()}")
    print(f"  - 关系数量: {G.number_of_edges()}")

    return G


# ============================================
# 第二步：模拟检索过程 (The QKV Search)
# ============================================
def graph_rag_query(query_entity, graph, max_depth=2):
    """
    Graph-RAG 查询函数

    Args:
        query_entity: 查询的实体 Q
        graph: 知识图谱
        max_depth: 搜索深度（1=直接关系，2=二度邻居）

    Returns:
        检索到的知识碎片列表
    """
    print("\n" + "=" * 50)
    print(f"第二步：Graph-RAG 检索")
    print("=" * 50)
    print(f"查询实体 (Q): {query_entity}")

    if query_entity not in graph:
        return ["❌ 知识库中未找到该实体"]

    results = []
    visited = set()

    # 一度邻居（直接关系）
    print(f"\n【一度邻居】直接关系：")
    for n in graph.neighbors(query_entity):
        rel = graph[query_entity][n]['relation']
        result = f"  {query_entity} --[{rel}]--> {n}"
        results.append(result)
        print(result)
        visited.add(n)

    # 二度邻居（深层推理）
    if max_depth >= 2:
        print(f"\n【二度邻居】延伸发现（这是弥补普通 RAG 碎片化的关键）：")
        for neighbor in list(graph.neighbors(query_entity)):
            for nn in graph.neighbors(neighbor):
                if nn != query_entity and nn not in visited:
                    deep_rel = graph[neighbor][nn]['relation']
                    result = f"  延伸: {neighbor} --[{deep_rel}]--> {nn}"
                    results.append(result)
                    print(result)
                    visited.add(nn)

    return results


# ============================================
# 第三步：可视化图谱
# ============================================
def visualize_graph(graph):
    """可视化知识图谱"""
    print("\n" + "=" * 50)
    print("第三步：可视化图谱")
    print("=" * 50)

    fig, ax = plt.subplots(figsize=(12, 8))

    # 使用 spring 布局
    pos = nx.spring_layout(graph, k=1.5, iterations=50, seed=42)

    # 绘制节点
    nx.draw_networkx_nodes(graph, pos,
                          node_color='lightblue',
                          node_size=3000,
                          alpha=0.9,
                          ax=ax)

    # 绘制边
    nx.draw_networkx_edges(graph, pos,
                          edge_color='gray',
                          arrows=True,
                          arrowsize=20,
                          width=2,
                          alpha=0.6,
                          ax=ax)

    # 绘制节点标签
    nx.draw_networkx_labels(graph, pos,
                           font_size=12,
                           font_weight='bold',
                           ax=ax)

    # 绘制边标签（关系）
    edge_labels = nx.get_edge_attributes(graph, 'relation')
    nx.draw_networkx_edge_labels(graph, pos,
                                 edge_labels,
                                 font_size=10,
                                 ax=ax)

    ax.set_title("Graph-RAG 知识图谱：AI 芯片代工", fontsize=16, fontweight='bold')
    ax.axis('off')

    plt.tight_layout()
    plt.savefig('graph_rag_knowledge_map.png', dpi=300, bbox_inches='tight')
    print("✓ 图谱已保存为 graph_rag_knowledge_map.png")
    plt.close()


# ============================================
# 第四步：逻辑推理挑战（最短路径）
# ============================================
def find_shortest_reasoning_path(graph, start, end):
    """
    计算两个实体之间的最短路径
    这在 Agent 中代表了逻辑推理链条
    """
    print("\n" + "=" * 50)
    print("第四步：逻辑推理（最短路径）")
    print("=" * 50)
    print(f"从 \"{start}\" 到 \"{end}\" 的推理路径：")

    try:
        path = nx.shortest_path(graph, start, end)
        print(f"  路径长度: {len(path)} 个节点")

        # 构建带关系的路径描述
        path_description = []
        for i in range(len(path) - 1):
            source, target = path[i], path[i + 1]
            rel = graph[source][target]['relation']
            path_description.append(f"{source} --[{rel}]-->")

        path_description.append(path[-1])
        print(f"  推理链: {' '.join(path_description)}")

        return path
    except nx.NetworkXNoPath:
        print(f"  ❌ 不存在从 \"{start}\" 到 \"{end}\" 的路径")
        return None


# ============================================
# 对比演示：普通 RAG vs Graph-RAG
# ============================================
def compare_rag_approaches(graph):
    """展示为什么 Graph-RAG 比普通 RAG 强"""
    print("\n" + "=" * 50)
    print("第五步：普通 RAG vs Graph-RAG 对比")
    print("=" * 50)

    print("\n【场景】用户问：'谁负责制造了苹果设计的芯片？'\n")

    print("普通 RAG 的局限：")
    print("  ┌─────────────────────────────────────┐")
    print("  │ Chunk 1: '苹果公司设计了 A19 芯片' │")
    print("  │ Chunk 2: '台积电利用 2nm 代工...'  │")
    print("  └─────────────────────────────────────┘")
    print("  ⚠️  如果向量检索只匹配到 Chunk 1，")
    print("      模型就不知道是谁代工的！\n")

    print("Graph-RAG 的优势：")
    print("  ┌─────────────────────────────────────┐")
    print("  │    苹果公司 --[设计]--> A19芯片      │")
    print("  │                            ↑         │")
    print("  │                         [代工]        │")
    print("  │                            │         │")
    print("  │                        台积电         │")
    print("  └─────────────────────────────────────┘")
    print("  ✓ 即使信息分散，图谱能顺着边把答案拼起来！")


# ============================================
# 主函数
# ============================================
def main():
    """运行完整的 Graph-RAG 演示"""
    print("\n" + "🚀" * 25)
    print("Graph-RAG 极简演示 - 从 QKV 到知识图谱")
    print("🚀" * 25 + "\n")

    # 第一步：构建图谱
    G = build_knowledge_graph()

    # 第二步：查询演示
    print("\n" + "─" * 50)
    print("【演示查询 1】从 '苹果公司' 出发")
    print("─" * 50)
    results = graph_rag_query("苹果公司", G, max_depth=2)

    print("\n" + "─" * 50)
    print("【演示查询 2】从 '台积电' 出发")
    print("─" * 50)
    results = graph_rag_query("台积电", G, max_depth=2)

    # 第三步：可视化
    visualize_graph(G)

    # 第四步：逻辑推理
    find_shortest_reasoning_path(G, "苹果公司", "2nm工艺")
    find_shortest_reasoning_path(G, "英伟达", "4nm工艺")

    # 第五步：对比分析
    compare_rag_approaches(G)

    # 额外挑战：图谱分析
    print("\n" + "=" * 50)
    print("图谱统计信息")
    print("=" * 50)

    # 找出最重要的节点（度中心性）
    centrality = nx.degree_centrality(G)
    print("\n实体重要性排序（度中心性）：")
    for node, score in sorted(centrality.items(), key=lambda x: x[1], reverse=True):
        print(f"  {node}: {score:.3f}")

    print("\n✓ 演示完成！查看生成的图片了解图谱结构。")


if __name__ == "__main__":
    main()
