from openai import OpenAI
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from tools.tools import search_database


import os

# 加载 .env 文件
load_dotenv()

client = OpenAI(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
#用户提问转化成英文、中文，将用户提示词变成英文、中文
messages2 = [
    {"role": "system", "content": "你是一个天气管家，以专业得话术回答用户提出的天气问题"},
    {"role": "user", "content": "今天天气怎么样？"}
    ]

# 创建系统消息和用户消息模板
system_template = "你是一个天气管家，以专业得话术回答用户提出的天气问题，根据用户输入，输出需转化成{language}"
user_template = "{text}"

# 创建聊天提示词模板
chat_prompt = ChatPromptTemplate.from_messages([
    ("system", system_template),
    ("human", user_template)
])

# 格式化消息，由于dashscope不兼容ChatPromptTemplate的human字段，所以这里要做转化
formatted_messages = [
    {
        "role": "assistant" if msg.type == "ai" else 
                "system" if msg.type == "system" else "user",
        "content": msg.content
    }
    for msg in chat_prompt.format_messages(
        text="今天北京的天气怎么样？",
        language="中文"
    )
]
completion = client.chat.completions.create(
    model="qwen-flash",  # 您可以按需更换为其它深度思考模型
    messages=formatted_messages,
    tools=[search_database],
    extra_body={"enable_thinking": True},
    stream=True
)
is_answering = False  # 是否进入回复阶段
print("\n" + "=" * 20 + "思考过程" + "=" * 20)
for chunk in completion:
    delta = chunk.choices[0].delta
    if hasattr(delta, "reasoning_content") and delta.reasoning_content is not None:
        if not is_answering:
            print(delta.reasoning_content, end="", flush=True)
    if hasattr(delta, "content") and delta.content:
        if not is_answering:
            print("\n" + "=" * 20 + "完整回复" + "=" * 20)
            is_answering = True
        print(delta.content, end="", flush=True)