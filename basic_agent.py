from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_litellm import ChatLiteLLM


@tool
def get_weather(city: str) -> str:
    """指定された都市の現在の天気を取得します。"""
    weather_data = {
        "東京": "晴れ、気温25°C、湿度60%",
        "大阪": "曇り、気温23°C、湿度70%",
        "札幌": "雪、気温-2°C、湿度80%",
        "福岡": "晴れ、気温22°C、湿度55%",
    }
    return weather_data.get(city, f"{city}の天気データは見つかりませんでした")


@tool
def calculate(expression: str) -> str:
    """数式を計算します。四則演算に対応しています。"""
    allowed_chars = set("0123456789+-*/.() ")
    if not all(c in allowed_chars for c in expression):
        return "エラー: 許可されていない文字が含まれています"
    try:
        result = eval(expression)  # noqa: S307
        return str(result)
    except Exception as e:
        return f"計算エラー: {e}"


# LiteLLMでモデルを指定 — モデル名を変えるだけでプロバイダーを切り替え可能
llm = ChatLiteLLM(model="openai/gpt-5.5")

# create_agentでReActエージェントを構築
agent = create_agent(llm, tools=[get_weather, calculate])

# 実行
result = agent.invoke(
    {"messages": [{"role": "user", "content": "東京と大阪の天気を調べて、気温の差を計算してください"}]}
)

for msg in result["messages"]:
    print(f"[{msg.type}] {msg.content}")
