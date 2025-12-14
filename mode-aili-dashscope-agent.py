from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_community.chat_models.tongyi import ChatTongyi
from tools.tools import search_database,calc,get_weather
from langgraph.checkpoint.memory import InMemorySaver  
from langchain.agents.middleware import SummarizationMiddleware
from dotenv import load_dotenv
import os

# 加载 .env 文件
load_dotenv()

# 初始化 ChatTongyi 模型
llm = ChatTongyi(
    model="qwen-flash",
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
    temperature=0.7,
    top_p=0.8,
)

# 创建工具列表
tools = [search_database,calc,get_weather]

#创建短期记忆
checkpointer=InMemorySaver()

# 系统提示词
system_prompt = "你是一个天气助手，能够使用工具回答用户的天气相关问题，并始终用中文回复。"

# 提示词模板：根据用户输入与目标语言格式化查询
prompt_template = PromptTemplate.from_template(
    "用户问题：{text}\n"
    "请使用 {language} 给出专业、结构化的回答。"
)

# 基于 create_agent 生成 LangChain Agent 图
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    checkpointer=checkpointer,
    middleware=[
        SummarizationMiddleware(model=llm,trigger=("tokens", 4000),keep=("message",20)),
    ],
    debug=True,
)


def run_agent(query: str, language: str = "chinese"):
    """运行 Agent 并返回结果"""
    formatted_query = prompt_template.format(text=query, language=language)
    try:
        result = agent.invoke(
            {"messages": [HumanMessage(content=formatted_query)]},
            {"configurable": {"thread_id": "1"}},  
        )
        messages = result.get("messages", [])
        for message in reversed(messages):
            if getattr(message, "type", "") == "ai":
                print(f"tool_calls length: {len(message.tool_calls)}")
                return message.content
        return "未能获取到助手回复，请重试。"
    except Exception as e:
        return f"执行过程中出现错误: {str(e)}"


# 示例使用
if __name__ == "__main__":
    print("天气助手已启动，输入 'exit' 退出")
    while True:
        try:
            user_input = input("\n请输入您的问题: ").strip()
            if user_input.lower() == 'exit':
                print("感谢使用，再见！")
                break
            if not user_input:
                continue
            language = input("请选择输出语言（chinese/english，直接回车默认 chinese）: ").strip().lower()
            if language not in {"english", "chinese"}:
                language = "chinese"
            print("\n正在处理...")
            response = run_agent(user_input, language=language)
            print(f"\n助手: {response}")
        except KeyboardInterrupt:
            print("\n操作已取消")
            break
        except Exception as e:
            print(f"\n发生错误: {str(e)}")