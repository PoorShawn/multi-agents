import dashscope 

text_content = '我不想嫁给李茶'
messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant.",
    },
    {
        "role": "user",
        "content": f"What is the emotion(positive, neutral or negtive) of this text: '{text_content}'?",
    },
]

response = dashscope.Generation.call(
    api_key = 'sk-87105e41b8544f70abab6ee4ba5cb934',
    model="qwen-plus",
    messages=messages,
    result_format="message"
)
print(response)




# import os
# from openai import OpenAI

# client = OpenAI(
#     api_key="sk-87105e41b8544f70abab6ee4ba5cb934",
#     base_url="https://api.dashscope.aliyuncs.com/compatible-mode/v1"
# )

# text_content = '我不想嫁给李茶'
# messages = [
#     {
#         "role": "system",
#         "content": [{"text": "You are a helpful assistant."}],
#     },
#     {
#         "role": "user",
#         "content": f"What is the emotion(positive, neutral or negtive) of this text: '{text_content}'?",
#     },
# ]

# response = client.chat.completions.create(model="qwen-plus", messages=messages)

# print(response)