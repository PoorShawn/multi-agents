from openai import OpenAI

client = OpenAI(
    api_key="sk-1d5fabeda34f42e1975cc1f9308ad145",
    base_url="https://api.deepseek.com"
)

resonse = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {
            "role": "system",
            "content": "You are a helpful assistant.",
        },
        {
            "role": "user",
            "content": "Hello, how are you?",
        },
    ]
)

print(resonse.choices[0].message.content)