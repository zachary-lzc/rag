# 语义实体匹配 - 实现文档

## 一、核心原理

### 1.1 什么是语义向量（Embedding）

将文本转换成数字向量，使语义相近的文本在向量空间中距离更近。

```
文本: "合单是什么"  → 向量: [0.23, -0.45, 0.67, ..., 0.12]  (768维)
文本: "怎么合并订单" → 向量: [0.25, -0.43, 0.65, ..., 0.11]  (768维)

相似度 = cos(向量1, 向量2) = 0.89  ← 很高！
```

### 1.2 余弦相似度

```python
相似度 = (A · B) / (|A| × |B|)
# 范围: [-1, 1]，越接近1越相似
```

## 二、两阶段架构

### 阶段1：离线预计算（只执行一次）

```
┌─────────────────────────────────────────────────────────┐
│  Step 1: 加载图谱实体                                    │
│  → 从 knowledge_graph.gml 读取 88 个实体                 │
├─────────────────────────────────────────────────────────┤
│  Step 2: 调用 Embedding API                             │
│                                                         │
│  for 实体 in ["合单", "分配物流商", "箱唛扫描", ...]:    │
│      向量 = embedding_model.encode(实体)                │
│      存入 embeddings[实体] = 向量                        │
├─────────────────────────────────────────────────────────┤
│  Step 3: 保存向量数据                                    │
│  → 保存到 entity_embeddings.json                        │
│                                                         │
│  {                                                      │
│    "合单": [0.23, -0.45, ...],                          │
│    "分配物流商": [0.12, 0.34, ...],                      │
│    ...                                                  │
│  }                                                      │
└─────────────────────────────────────────────────────────┘

结果: entity_embeddings.json (88个实体 × 768维向量)
```

### 阶段2：在线检索（每次问答）

```
┌─────────────────────────────────────────────────────────┐
│  用户问题: "怎么合并订单?"                                │
├─────────────────────────────────────────────────────────┤
│  Step 1: 问题向量化                                      │
│  question_vec = embedding_model.encode("怎么合并订单")  │
├─────────────────────────────────────────────────────────┤
│  Step 2: 与所有实体计算相似度                             │
│                                                         │
│  相似度结果:                                             │
│  - "合单": 0.89  ← 最高！                                │
│  - "分组合并货件": 0.75                                  │
│  - "已分配合单": 0.68                                    │
│  - "箱唛": 0.12                                          │
│  ...                                                   │
├─────────────────────────────────────────────────────────┤
│  Step 3: 选择 Top-K 实体                                 │
│  → 使用 ["合单", "分组合并货件", "已分配合单"] 进行图谱检索│
└─────────────────────────────────────────────────────────┘
```

## 三、关键代码结构

### 3.1 预计算脚本

```python
# generate_embeddings.py

import json
import networkx as nx
from sentence_transformers import SentenceTransformer

def main():
    # 1. 加载实体
    graph = nx.read_gml("knowledge_graph.gml")
    entities = list(graph.nodes())

    # 2. 加载 embedding 模型
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

    # 3. 生成向量
    embeddings = {}
    for entity in entities:
        vector = model.encode(entity)
        embeddings[entity] = vector.tolist()

    # 4. 保存
    with open("entity_embeddings.json", "w") as f:
        json.dump(embeddings, f)

    print(f"✓ 生成 {len(embeddings)} 个实体向量")
```

### 3.2 在线检索

```python
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class SemanticEntityMatcher:
    def __init__(self, embeddings_path="entity_embeddings.json"):
        # 加载模型
        self.model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

        # 加载预计算的向量
        with open(embeddings_path) as f:
            data = json.load(f)

        self.entities = list(data.keys())
        self.embeddings = np.array(list(data.values()))

    def match(self, question: str, top_k: int = 5) -> list:
        # 1. 问题向量化
        q_vec = self.model.encode([question])

        # 2. 计算相似度
        similarities = cosine_similarity(q_vec, self.embeddings)[0]

        # 3. Top-K 排序
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        return [
            (self.entities[i], similarities[i])
            for i in top_indices
        ]
```

## 四、模型选择

| 模型 | 语言 | 速度 | 准确度 | 推荐 |
|------|------|------|--------|------|
| paraphrase-multilingual-MiniLM-L12-v2 | 多语言 | 快 | 中 | ✅ 入门 |
| m3e-base | 中文优化 | 中 | 高 | ✅ 推荐 |
| bge-large-zh-v1.5 | 中文 | 慢 | 很高 | 高精度 |

## 五、实现步骤

1. 安装依赖: `uv add sentence-transformers numpy scikit-learn`
2. 运行预计算: `python generate_embeddings.py`
3. 修改问答系统使用语义匹配
4. 测试验证

## 六、效果对比

| 问题 | 字符串匹配 | 语义匹配 |
|------|-----------|----------|
| "怎么合并订单" | ❌ [] | ✅ ["合单": 0.89] |
| "扫描箱子" | ❌ [] | ✅ ["箱唛扫描": 0.82] |
| "选择物流" | ❌ [] | ✅ ["分配物流商": 0.76] |
