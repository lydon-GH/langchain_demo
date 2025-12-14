from langchain.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    FewShotChatMessagePromptTemplate
)

# Few-shot 示例
examples = [
    {"input": "你好", "output": "Hello", "language": "English"},
    {"input": "谢谢", "output": "Thank you", "language": "English"},
    {"input": "Hello", "output": "你好", "language": "Chinese"}
]

# 创建示例格式
example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}")
])

# 创建 Few-shot 提示词
few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples
)

# 创建完整提示词
final_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个专业的翻译助手，请将输入翻译成目标语言。"),
    few_shot_prompt,
    ("human", "请将 '{text}' 翻译成 {language}")
])

# 格式化提示词
formatted_messages = final_prompt.format_messages(
    text="再见",
    language="English"
)

# 使用模型
chat = ChatDashScope(model_name="qwen-plus")
response = chat.invoke(formatted_messages)
print(response.content)  # 输出: Goodbye