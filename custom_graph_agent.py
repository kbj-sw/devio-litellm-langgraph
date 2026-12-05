from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode


@tool
def search_product(query: str) -> str:
    """商品を検索します。"""
    products = {
        "ノートPC": "商品A: 15.6インチ、メモリ16GB、SSD 512GB — ¥120,000",
        "キーボード": "商品B: メカニカル、日本語配列、Cherry MX赤軸 — ¥15,000",
        "モニター": "商品C: 27インチ、4K、IPS液晶 — ¥45,000",
    }
    for key, value in products.items():
        if key in query:
            return value
    return f"'{query}'に一致する商品は見つかりませんでした"


@tool
def check_stock(product_name: str) -> str:
    """商品の在庫状況を確認します。"""
    stock = {
        "商品A": "在庫あり（残り3台）",
        "商品B": "在庫あり（残り12個）",
        "商品C": "在庫なし（入荷予定: 1週間後）",
    }
    for key, value in stock.items():
        if key in product_name:
            return value
    return "在庫情報が見つかりません"


# ツールとLLMの設定
tools = [search_product, check_stock]
llm = ChatLiteLLM(model="openai/gpt-5.5").bind_tools(tools)

SYSTEM_PROMPT = (
    "あなたは商品検索アシスタントです。"
    "ユーザーの質問に対して、必ずツールを使って情報を取得してから回答してください。"
    "推測で回答せず、ツールの結果に基づいて回答してください。"
)


# エージェントノード: LLMを呼び出してレスポンスを返す
def agent_node(state: MessagesState):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


# 条件分岐: ツール呼び出しがあるかどうかで次のノードを決定
def should_continue(state: MessagesState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return END


# StateGraphを手動で構築
graph = StateGraph(MessagesState)

# ノードを追加
graph.add_node("agent", agent_node)
graph.add_node("tools", ToolNode(tools))

# エッジを定義
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "agent")

# グラフをコンパイル
app = graph.compile()

# 実行
result = app.invoke(
    {"messages": [{"role": "user", "content": "ノートPCを探しています。在庫はありますか？"}]}
)

print("=== エージェントの実行結果 ===")
for msg in result["messages"]:
    role = msg.type
    content = getattr(msg, "content", "")
    if content:
        print(f"\n[{role}] {content}")
