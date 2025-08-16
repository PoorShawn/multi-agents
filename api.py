import os
from dotenv import load_dotenv

load_dotenv('.env')

print(os.getenv('DASH_SCOPE_API_KEY'))
print(os.getenv('DEEP_SEEK_API_KEY'))