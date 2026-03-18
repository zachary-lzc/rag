"""
Graph-RAG 问答 Web 服务
本地图谱优先 + LLM语义组织
"""

import json
import uvicorn
from typing import List, Tuple
import networkx as nx
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from zhipuai import ZhipuAI
from pydantic import BaseModel


class QuestionRequest(BaseModel):
    question: str


class GraphQASystem:
    """知识图谱问答系统 - 以图谱为准，LLM负责组织语言"""

    def __init__(self):
        print("🔧 加载知识图谱...")
        self.graph = nx.read_gml("knowledge_graph.gml")

        with open("triples.json", 'r', encoding='utf-8') as f:
            data = json.load(f)
            self.triples = data["triples"]

        self.client = ZhipuAI(api_key="9a246d0f16a0413791f0a8723aba5b65.uenChOyoHRWFqMfa")
        self.entity_index = set(self.graph.nodes())

        # 预计算实体重要性
        self.centrality = nx.degree_centrality(self.graph)

        print(f"✓ 节点: {self.graph.number_of_nodes()}, 边: {self.graph.number_of_edges()}")

    def ask(self, question: str) -> dict:
        """
        问答主流程
        1. 语义分析：识别问题类型和意图
        2. 图谱检索：提取相关实体和关系
        3. 判断数据充分性
        4. LLM组织：基于图谱数据生成回答
        """

        # 第1步：实体识别（关键词匹配）
        matched_entities = self._extract_entities(question)

        # 第2步：意图分析
        intent, intent_type = self._analyze_intent(question)

        # 第3步：根据意图决定检索策略
        if intent_type == "global":
            # 全局性问题：使用核心实体
            entities = [e for e, _ in sorted(self.centrality.items(), key=lambda x: -x[1])[:20]]
            retrieval_mode = "comprehensive"
        elif matched_entities:
            # 有匹配实体：围绕这些实体检索
            entities = matched_entities
            retrieval_mode = "focused"
        else:
            # 无匹配实体：尝试语义相近的实体
            entities = self._find_similar_entities(question)
            retrieval_mode = "fallback" if entities else "llm_only"

        # 第4步：图谱检索
        graph_data = self._retrieve_from_graph(entities, intent)

        # 第5步：生成回答（以图谱为准）
        answer = self._generate_answer(question, graph_data, intent, retrieval_mode, entities)

        return {
            "answer": answer,
            "entities": entities[:10],
            "relations": graph_data["relations"][:15],
            "retrieval_mode": retrieval_mode,
            "graph_facts_count": len(graph_data["facts"])
        }

    def _extract_entities(self, question: str) -> List[str]:
        """从问题中提取图谱中存在的实体"""
        question_lower = question.lower()
        matched = []

        for entity in self.entity_index:
            if entity.lower() in question_lower:
                matched.append(entity)

        return matched

    def _analyze_intent(self, question: str) -> Tuple[str, str]:
        """分析问题意图"""
        q_lower = question.lower()

        # 全局性意图
        global_patterns = {
            "sop": "整理标准作业程序",
            "流程": "梳理业务流程",
            "整体": "概述整体情况",
            "全部": "汇总全部信息",
            "业务": "说明业务背景",
            "总结": "总结核心内容",
            "概览": "提供概览",
            "文档": "整理文档内容",
            "是什么": "定义说明",
        }

        for pattern, intent in global_patterns.items():
            if pattern in q_lower:
                return intent, "global"

        # 操作性意图
        action_patterns = {
            "如何": "操作方法",
            "怎么": "操作步骤",
            "如何操作": "操作流程",
            "步骤": "具体步骤",
        }

        for pattern, intent in action_patterns.items():
            if pattern in q_lower:
                return intent, "operational"

        # 信息查询意图
        return "查询相关信息", "query"

    def _find_similar_entities(self, question: str) -> List[str]:
        """当没有直接匹配时，找语义相近的实体（基于关键词）"""
        # 简单的关键词匹配扩展
        keywords = {
            "物流": ["物流商", "分配物流商", "确认物流商", "更改物流商"],
            "发货": ["待发货", "已发货", "FBA发货"],
            "单": ["合单", "已分配合单", "待分配合单", "面单"],
            "货": ["货件", "分组合并货件"],
            "扫描": ["箱唛扫描", "扫描"],
            "分组": ["已分组列表", "分组合并货件"],
        }

        found = []
        for kw, entities in keywords.items():
            if kw in question.lower():
                found.extend(entities)

        return list(set(found))[:10]

    def _retrieve_from_graph(self, entities: List[str], intent: str) -> dict:
        """从图谱中检索数据"""
        relations = []
        facts = []
        entity_details = {}

        for entity in entities:
            if entity not in self.graph:
                continue

            # 收集实体详情
            entity_details[entity] = {
                "neighbors": list(self.graph.neighbors(entity)),
                "predecessors": list(self.graph.predecessors(entity)),
                "centrality": self.centrality.get(entity, 0)
            }

            # 出边关系
            for neighbor in self.graph.neighbors(entity):
                rel = self.graph[entity][neighbor].get('relation', '相关')
                relations.append({
                    "from": entity,
                    "relation": rel,
                    "to": neighbor,
                    "type": "outgoing"
                })
                facts.append(f"{entity} {rel} {neighbor}")

            # 入边关系
            for pred in self.graph.predecessors(entity):
                rel = self.graph[pred][entity].get('relation', '相关')
                relations.append({
                    "from": pred,
                    "relation": rel,
                    "to": entity,
                    "type": "incoming"
                })
                facts.append(f"{pred} {rel} {entity}")

        return {
            "relations": relations,
            "facts": facts,
            "entity_details": entity_details
        }

    def _generate_answer(
        self,
        question: str,
        graph_data: dict,
        intent: str,
        mode: str,
        entities: List[str]
    ) -> str:
        """
        生成回答
        关键原则：以图谱数据为准，LLM只负责组织语言
        """

        facts = graph_data["facts"]
        relations = graph_data["relations"]

        # 如果图谱数据充足，使用图谱数据组织回答
        if len(facts) >= 3 or mode == "comprehensive":

            # 构造基于图谱数据的Prompt
            graph_context = self._format_graph_data(graph_data)

            if mode == "comprehensive":
                prompt = f"""你是业务文档助手。请严格按照下面的知识图谱数据整理回答，不要添加图谱中没有的信息。

【用户问题】{question}

【知识图谱数据】（这是唯一的数据来源，请严格基于此回答）：
{graph_context}

【回答要求】
1. 必须基于上述图谱数据，不要编造图谱中没有的内容
2. 将关系组织成连贯的说明
3. 保持结构清晰，便于理解
4. 如果图谱信息不足以回答某些细节，请明确说明"""
            else:
                prompt = f"""请严格按照下面的知识图谱数据回答问题。

【用户问题】{question}

【知识图谱数据】：
{graph_context}

【要求】严格基于上述数据回答，不要添加图谱中没有的信息。"""

            try:
                response = self.client.chat.completions.create(
                    model="glm-4-flash",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,  # 降低温度，减少创造性
                    max_tokens=2000
                )
                answer = response.choices[0].message.content

                # 添加数据来源说明
                return answer + "\n\n---\n📊 *以上回答基于知识图谱中的 " + str(len(facts)) + " 条关系数据*"

            except Exception as e:
                # 降级：直接返回图谱数据
                return self._format_fallback_answer(facts, relations, mode)

        elif mode == "llm_only":
            # 图谱中没有相关数据，使用LLM但说明来源
            return "⚠️ 知识图谱中没有找到相关的实体信息。\n\n图谱主要实体: " + \
                   ", ".join([e for e, _ in sorted(self.centrality.items(), key=lambda x: -x[1])[:10]])

        else:
            # 数据不足，返回原始图谱关系
            return self._format_fallback_answer(facts, relations, mode)

    def _format_graph_data(self, graph_data: dict) -> str:
        """格式化图谱数据供LLM使用"""
        lines = []
        lines.append("【实体间关系】")

        # 按实体分组显示关系
        entity_rels = {}
        for rel in graph_data["relations"]:
            src = rel["from"]
            if src not in entity_rels:
                entity_rels[src] = []
            entity_rels[src].append(f" - [{rel['relation']}] {rel['to']}")

        for entity, rels in sorted(entity_rels.items())[:20]:
            lines.append(f"\n{entity}:")
            lines.extend(rels[:5])

        return "\n".join(lines)

    def _format_fallback_answer(self, facts: List[str], relations: List[dict], mode: str) -> str:
        """格式化降级回答"""
        if not facts:
            return "知识图谱中没有找到相关信息。"

        lines = ["📊 根据知识图谱检索结果：\n"]

        if mode == "comprehensive":
            lines.append("【核心实体关系】")
            for rel in relations[:15]:
                lines.append(f"• {rel['from']} ——[{rel['relation']}]——> {rel['to']}")
        else:
            lines.append("【相关关系】")
            for fact in facts[:10]:
                lines.append(f"• {fact}")

        return "\n".join(lines)

    def get_stats(self) -> dict:
        """获取图谱统计"""
        top = sorted(self.centrality.items(), key=lambda x: -x[1])[:20]
        rel_counts = {}
        for u, v, data in self.graph.edges(data=True):
            rel = data.get('relation', '相关')
            rel_counts[rel] = rel_counts.get(rel, 0) + 1

        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "triples": len(self.triples),
            "top_entities": [{"name": n, "centrality": round(c, 3)} for n, c in top],
            "relations": sorted(rel_counts.items(), key=lambda x: -x[1])
        }


# ============== FastAPI 应用 ==============
app = FastAPI(title="Graph-RAG 问答")
qa_system = GraphQASystem()


# ============== HTML 模板 ==============
HTML = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Graph-RAG 问答</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            color: #eee;
        }
        .container {
            max-width: 1000px;
            margin: 0 auto;
            padding: 20px;
            height: 100vh;
            display: flex;
            flex-direction: column;
        }
        .header {
            text-align: center;
            padding: 20px 0;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            margin-bottom: 20px;
        }
        .header h1 {
            font-size: 28px;
            background: linear-gradient(90deg, #00d4ff, #7c3aed);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .header .stats {
            margin-top: 10px;
            font-size: 14px;
            color: #888;
        }
        .main-content {
            display: flex;
            flex: 1;
            gap: 20px;
            overflow: hidden;
        }
        .chat-section {
            flex: 2;
            display: flex;
            flex-direction: column;
            background: rgba(255,255,255,0.05);
            border-radius: 16px;
            border: 1px solid rgba(255,255,255,0.1);
            overflow: hidden;
        }
        .chat-messages {
            flex: 1;
            overflow-y: auto;
            padding: 20px;
            display: flex;
            flex-direction: column;
            gap: 16px;
        }
        .message {
            max-width: 85%;
            padding: 12px 18px;
            border-radius: 16px;
            line-height: 1.6;
            white-space: pre-wrap;
        }
        .message.user {
            align-self: flex-end;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-bottom-right-radius: 4px;
        }
        .message.assistant {
            align-self: flex-start;
            background: rgba(255,255,255,0.1);
            border: 1px solid rgba(255,255,255,0.1);
            border-bottom-left-radius: 4px;
        }
        .message .meta {
            font-size: 11px;
            opacity: 0.6;
            margin-top: 8px;
            padding-top: 8px;
            border-top: 1px solid rgba(255,255,255,0.1);
        }
        .message .mode-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 10px;
            font-size: 10px;
            margin-left: 8px;
        }
        .mode-badge.focused { background: #00d4ff; color: #000; }
        .mode-badge.comprehensive { background: #7c3aed; }
        .mode-badge.fallback { background: #ff6b6b; }
        .input-area {
            padding: 16px;
            background: rgba(0,0,0,0.2);
            border-top: 1px solid rgba(255,255,255,0.1);
            display: flex;
            gap: 12px;
        }
        .input-area input {
            flex: 1;
            padding: 14px 20px;
            border: none;
            border-radius: 25px;
            background: rgba(255,255,255,0.1);
            color: white;
            font-size: 15px;
            outline: none;
        }
        .input-area input:focus {
            background: rgba(255,255,255,0.15);
        }
        .input-area input::placeholder {
            color: #666;
        }
        .input-area button {
            padding: 14px 28px;
            border: none;
            border-radius: 25px;
            background: linear-gradient(135deg, #00d4ff 0%, #7c3aed 100%);
            color: white;
            font-size: 15px;
            font-weight: 600;
            cursor: pointer;
        }
        .input-area button:hover {
            transform: scale(1.05);
        }
        .input-area button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none;
        }
        .sidebar {
            flex: 1;
            background: rgba(255,255,255,0.05);
            border-radius: 16px;
            border: 1px solid rgba(255,255,255,0.1);
            padding: 20px;
            overflow-y: auto;
        }
        .sidebar h3 {
            font-size: 14px;
            color: #888;
            margin-bottom: 12px;
            text-transform: uppercase;
        }
        .entity-list {
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }
        .entity-tag {
            padding: 6px 12px;
            background: rgba(0, 212, 255, 0.1);
            border: 1px solid rgba(0, 212, 255, 0.3);
            border-radius: 20px;
            font-size: 12px;
            cursor: pointer;
        }
        .entity-tag:hover {
            background: rgba(0, 212, 255, 0.2);
        }
        .relation-item {
            padding: 8px;
            background: rgba(255,255,255,0.05);
            border-radius: 8px;
            margin-bottom: 6px;
            font-size: 12px;
        }
        .relation-item .rel {
            color: #00d4ff;
        }
        .suggestions {
            padding: 15px 20px;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
        }
        .suggestion-btn {
            padding: 8px 16px;
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 20px;
            font-size: 13px;
            cursor: pointer;
        }
        .suggestion-btn:hover {
            background: rgba(0, 212, 255, 0.1);
        }
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: rgba(255,255,255,0.05); }
        ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.2); border-radius: 3px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🧠 Graph-RAG 问答系统</h1>
            <div class="stats">
                知识图谱: <span id="nodeCount">-</span> 实体 | <span id="edgeCount">-</span> 关系
                | 本地图谱优先 + LLM语义组织
            </div>
        </div>

        <div class="main-content">
            <div class="chat-section">
                <div class="suggestions">
                    <span style="color: #888; font-size: 13px; padding: 8px 0;">试试问：</span>
                    <button class="suggestion-btn" onclick="window.askQuestion('请整理FBA发货合单的完整业务SOP')">整理业务SOP</button>
                    <button class="suggestion-btn" onclick="window.askQuestion('合单的流程是什么？')">合单流程</button>
                    <button class="suggestion-btn" onclick="window.askQuestion('箱唛扫描涉及什么？')">箱唛扫描</button>
                    <button class="suggestion-btn" onclick="window.askQuestion('分配物流商的操作步骤？')">分配物流商</button>
                </div>

                <div class="chat-messages" id="chatMessages">
                    <div class="message assistant">
                        <div class="content">👋 你好！我是基于知识图谱的问答助手。</div>
                        <div class="content">📊 我会优先从本地图谱检索数据，LLM只负责组织语言。</div>
                        <div class="content">可以问我关于 FBA 发货合单、物流分配、箱唛扫描等问题。</div>
                    </div>
                </div>

                <div class="input-area">
                    <input type="text" id="questionInput" placeholder="输入你的问题..." onkeypress="window.handleKeyPress(event)">
                    <button onclick="window.sendQuestion()" id="sendBtn">发送</button>
                </div>
            </div>

            <div class="sidebar">
                <h3>📊 相关实体</h3>
                <div class="entity-list" id="entityList">
                    <span style="color: #666; font-size: 12px;">提问后显示</span>
                </div>

                <h3 style="margin-top: 20px;">🔗 发现的关系</h3>
                <div id="relationList">
                    <span style="color: #666; font-size: 12px;">提问后显示</span>
                </div>

                <h3 style="margin-top: 20px;">🔍 检索模式</h3>
                <div id="modeInfo">
                    <span style="color: #666; font-size: 12px;">提问后显示</span>
                </div>
            </div>
        </div>
    </div>

    <script>
    window.isSending = false;

    window.sendQuestion = async function() {
        if (window.isSending) return;

        const input = document.getElementById('questionInput');
        const sendBtn = document.getElementById('sendBtn');
        const question = input.value.trim();

        if (!question) return;

        window.isSending = true;
        sendBtn.disabled = true;
        sendBtn.textContent = '发送中...';

        window.addMessage('user', question);
        input.value = '';

        const typingId = window.addTyping();

        try {
            const response = await fetch('/ask', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ question })
            });

            if (!response.ok) throw new Error('HTTP ' + response.status);

            const data = await response.json();

            window.removeTyping(typingId);
            window.addMessage('assistant', data.answer, data.entities, data.relations, data.retrieval_mode, data.graph_facts_count);

        } catch (error) {
            window.removeTyping(typingId);
            window.addMessage('assistant', '❌ 服务出错：' + error.message);
            console.error('Error:', error);
        } finally {
            window.isSending = false;
            sendBtn.disabled = false;
            sendBtn.textContent = '发送';
        }
    };

    window.addMessage = function(type, content, entities, relations, mode, factsCount) {
        const container = document.getElementById('chatMessages');
        const msgDiv = document.createElement('div');
        msgDiv.className = 'message ' + type;

        let html = '<div class="content">' + content + '</div>';

        if (type === 'assistant' && mode !== undefined) {
            const modeLabels = {
                'focused': '精准检索',
                'comprehensive': '全局检索',
                'fallback': '关联检索',
                'llm_only': 'AI回答'
            };
            const badgeClass = mode === 'focused' ? 'focused' : (mode === 'comprehensive' ? 'comprehensive' : 'fallback');
            html += '<div class="meta">📊 检索模式: ' + (modeLabels[mode] || mode) +
                    ' | 图谱数据: ' + factsCount + ' 条</div>';
        } else if (entities && entities.length > 0) {
            html += '<div class="meta">📌 识别实体: ' + entities.slice(0, 5).join(', ') + '</div>';
        }

        msgDiv.innerHTML = html;
        container.appendChild(msgDiv);
        container.scrollTop = container.scrollHeight;
    };

    window.addTyping = function() {
        const container = document.getElementById('chatMessages');
        const typingDiv = document.createElement('div');
        const id = 'typing-' + Date.now();
        typingDiv.id = id;
        typingDiv.className = 'message assistant typing';
        typingDiv.innerHTML = '<span style="display:inline-block;width:8px;height:8px;background:#666;border-radius:50%;animation:bounce 1.4s infinite"></span><span style="display:inline-block;width:8px;height:8px;background:#666;border-radius:50%;animation:bounce 1.4s infinite;animation-delay:0.2s"></span><span style="display:inline-block;width:8px;height:8px;background:#666;border-radius:50%;animation:bounce 1.4s infinite;animation-delay:0.4s"></span>';
        container.appendChild(typingDiv);
        container.scrollTop = container.scrollHeight;
        return id;
    };

    window.removeTyping = function(id) {
        const el = document.getElementById(id);
        if (el) el.remove();
    };

    window.updateSidebar = function(entities, relations, mode) {
        const entityList = document.getElementById('entityList');
        if (entities && entities.length > 0) {
            entityList.innerHTML = entities.slice(0, 10).map(function(e) {
                return '<span class="entity-tag" onclick="window.askQuestion(\'' + e + ' 是什么？\')">' + e + '</span>';
            }).join('');
        }

        const relationList = document.getElementById('relationList');
        if (relations && relations.length > 0) {
            relationList.innerHTML = relations.slice(0, 10).map(function(r) {
                return '<div class="relation-item">' + r.from + ' <span class="rel">[' + r.relation + ']</span> ' + r.to + '</div>';
            }).join('');
        }

        const modeInfo = document.getElementById('modeInfo');
        if (mode) {
            const modeDesc = {
                'focused': '🎯 精准模式：围绕匹配的实体检索',
                'comprehensive': '🌐 全局模式：检索核心业务实体',
                'fallback': '🔗 关联模式：基于关键词关联检索',
                'llm_only': '🤖 AI模式：图谱无相关数据'
            };
            modeInfo.innerHTML = '<span style="font-size:12px">' + (modeDesc[mode] || mode) + '</span>';
        }
    };

    // 保存原始 addMessage 后面覆盖
    const originalAddMessage = window.addMessage;
    window.addMessage = function(type, content, entities, relations, mode, factsCount) {
        originalAddMessage(type, content, entities, relations, mode, factsCount);
        if (type === 'assistant' && entities && relations) {
            window.updateSidebar(entities, relations, mode);
        }
    };

    window.askQuestion = function(q) {
        document.getElementById('questionInput').value = q;
        window.sendQuestion();
    };

    window.handleKeyPress = function(e) {
        if (e.key === 'Enter') window.sendQuestion();
    };

    window.loadStats = async function() {
        try {
            const response = await fetch('/stats');
            const data = await response.json();
            document.getElementById('nodeCount').textContent = data.nodes;
            document.getElementById('edgeCount').textContent = data.edges;
        } catch (error) {
            console.error('加载统计失败:', error);
        }
    };

    window.loadStats();
    </script>
</body>
</html>'''


@app.get("/", response_class=HTMLResponse)
async def root():
    return HTMLResponse(content=HTML)


@app.post("/ask")
async def ask(request: QuestionRequest):
    result = qa_system.ask(request.question)
    return JSONResponse(content=result)


@app.get("/stats")
async def stats():
    return qa_system.get_stats()


if __name__ == "__main__":
    print("\n" + "🚀" * 25)
    print("Graph-RAG 问答系统")
    print("模式: 本地图谱优先 + LLM语义组织")
    print("🚀" * 25)
    print("\n服务地址: http://localhost:20260\n")

    uvicorn.run(app, host="0.0.0.0", port=20260)
