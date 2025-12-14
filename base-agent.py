from dotenv import load_dotenv
import os
import dashscope
from dashscope import Generation
from langchain.agents import create_agent


# 加载环境变量
load_dotenv()

# 设置 DashScope API Key
dashscope.api_key = os.getenv("DASHSCOPE_API_KEY")

# 1. 简单问答
def simple_qa(question):
    messages = [
        {"role": "system", "content": "你是一个有用的助手，用中文回答所有问题。"},
        {"role": "user", "content": question}
    ]
    
    response = Generation.call(
        model="qwen-plus",
        messages=messages,
        result_format='message',
        temperature=0.7
    )
    
    return response.output.choices[0].message.content

# 2. 带记忆的对话
class Conversation:
    def __init__(self):
        self.memory = []
        
    def predict(self, input_text):
        # 添加用户输入到记忆
        self.memory.append({"role": "user", "content": input_text})
        
        # 准备完整的对话历史
        messages = [{"role": "system", "content": "你是一个有用的助手，用中文回答所有问题。"}]
        messages.extend(self.memory)
        
        # 调用模型
        response = Generation.call(
            model="qwen-plus",
            messages=messages,
            result_format='message',
            temperature=0.7
        )
        
        # 获取助手的回复
        assistant_reply = response.output.choices[0].message.content
        
        # 添加助手回复到记忆
        self.memory.append({"role": "assistant", "content": assistant_reply})
        
        return assistant_reply

# 主程序
def main():
    # 1. 简单问答
    print("=== 简单问答 ===")
    response = simple_qa("LangChain 是什么？")
    print(response)
    
    # 2. 带记忆的对话
    print("\n=== 带记忆的对话 ===")
    conv = Conversation()
    
    print("用户: 你好，我是小明")
    response = conv.predict("你好，我是小明")
    print("AI:", response)
    
    print("\n用户: 你还记得我是谁吗？")
    response = conv.predict("你还记得我是谁吗？")
    print("AI:", response)

if __name__ == "__main__":
    main()