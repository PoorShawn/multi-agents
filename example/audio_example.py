import dashscope

dashscope.api_key = 'sk-87105e41b8544f70abab6ee4ba5cb934'

from dashscope import MultiModalConversation

audio_file_path = 'data/audio/video_0001/0001.wav'
messages = [
    {
        "role": "system",
        "content": [{"text": "You are a helpful assistant."}],
    },
    {
        "role": "user",
        "content": [{"audio": audio_file_path}, {"text": "What is the content and emotion(positive, neutral or negtive) of this audio?"}],
    },
]

response = MultiModalConversation.call(model="qwen-audio-turbo-latest", messages=messages)
print(response)