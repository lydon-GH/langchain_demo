"""最简 LangChain + DashScope 对话示例。"""

import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import DashScope


def build_chain(api_key: str) -> Any:
    """构建 LangChain 可运行链。"""
    model = DashScope(
        model_name="qwen-plus",
        dashscope_api_key=api_key,
        temperature=0.3,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是一位专业的中文 AI 助手，回答要准确、友好并给出必要细节。",
            ),
            ("human", "{question}"),
        ]
    )

    return prompt | model | StrOutputParser()


def main() -> None:
    load_dotenv()
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "未找到 DashScope API Key，请在环境变量或 .env 文件中设置 DASHSCOPE_API_KEY"
        )

    chain = build_chain(api_key)
    question = "请简述 DashScope 与 LangChain 集成的典型使用场景。"
    answer = chain.invoke({"question": question})

    print("提问:")
    print(question)
    print("\n模型回答:")
    print(answer)


if __name__ == "__main__":
    main()
