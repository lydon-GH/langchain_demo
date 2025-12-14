# DashScope + LangChain 示例

本示例展示如何通过 [LangChain](https://python.langchain.com/) 调用阿里云 DashScope 大模型，并构建一个最简的对话链。

## 目录结构

```
dashscope_langchain_demo/
├── main.py                # 运行示例脚本
├── requirements.txt       # 依赖列表
├── README.md              # 项目说明
└── .env.example           # 环境变量示例
```

## 环境准备

1. **安装依赖**
   ```bash
   pip install -r requirements.txt
   ```

2. **配置环境变量**
   将 DashScope API Key 写入 `.env` 或系统环境变量中：
   ```dotenv
   DASHSCOPE_API_KEY=你的dashscope_api_key
   ```

## 运行示例

```bash
python main.py
```

脚本会向 DashScope 提问并打印模型回答。
