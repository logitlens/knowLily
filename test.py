
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY")
)

try:
    response = client.chat.completions.create(
        model=os.getenv("OPENROUTER_MODEL"),
        messages=[
            {
                "role": "user",
                "content": "Say hello in one sentence."
            }
        ]
    )

    print("API key is working successfully!")
    print("Model:", response.model)
    print(response.choices[0].message.content)

except Exception as e:
    print("Error:", e)
