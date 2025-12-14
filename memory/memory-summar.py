from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_community.chat_models.tongyi import ChatTongyi
from langgraph.checkpoint.memory import InMemorySaver  
from langchain.agents.middleware import SummarizationMiddleware
from langchain_core.runnables import RunnableConfig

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
    system_prompt=system_prompt,
    checkpointer=checkpointer,
    middleware=[
        SummarizationMiddleware(model=llm,trigger=("tokens", 4000),keep=("messages",20)),
    ],
    debug=True,
)


config: RunnableConfig = {"configurable": {"thread_id": "1"}}
agent.invoke({"messages": "hi, my name is bob"}, config)
agent.invoke({"messages": "write a short poem about cats"}, config)
agent.invoke({"messages": "now do the same but for dogs"}, config)
final_response = agent.invoke({"messages": "what's my name?"}, config)

final_response["messages"][-1].pretty_print()