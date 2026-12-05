from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM


@tool
def search_docs(query: str) -> str:
    """社内ドキュメントを検索します。"""
    docs = {
        "有給休暇": "有給休暇は入社6ヶ月後に10日付与されます。申請は3営業日前までに上長承認が必要です。",
        "リモートワーク": "リモートワークは週3日まで可能です。事前申請は不要ですが、勤怠システムへの記録が必要です。",
        "経費精算": "経費精算は月末締め、翌月15日払いです。領収書の原本またはスキャンデータの提出が必要です。",
    }
    for key, value in docs.items():
        if key in query:
            return value
    return f"'{query}'に関するドキュメントは見つかりませんでした"


# LiteLLMの強み: モデル名を変えるだけで同じエージェントを異なるプロバイダーで実行
models = [
    "openai/gpt-5.5",
    "anthropic/claude-sonnet-4-6",
    "gemini/gemini-2.5-flash",
]

query = "リモートワークのルールを教えてください"

for model_name in models:
    print(f"\n{'='*60}")
    print(f"モデル: {model_name}")
    print(f"{'='*60}")

    llm = ChatLiteLLM(model=model_name)
    agent = create_agent(llm, tools=[search_docs])

    result = agent.invoke({"messages": [{"role": "user", "content": query}]})

    # 最終回答を表示
    final_message = result["messages"][-1]
    print(final_message.content[:300])
