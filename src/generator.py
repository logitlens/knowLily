
import os
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIConnectionError

from src.prompt import SYSTEM_PROMPT, build_prompt

load_dotenv()


class Generator:

    def __init__(self):

        self.client = OpenAI(
            base_url=os.environ["LLM_BASE_URL"],
            api_key=os.environ["LLM_API_KEY"],
            timeout=60.0,
            max_retries=1
        )

        self.model = os.environ["LLM_MODEL"]

    def generate(
        self,
        query: str,
        documents: list[dict]
    ) -> str:

        if not documents:
            return (
                "I could not find sufficient relevant "
                "information in the knowledge base."
            )

        prompt = build_prompt(query, documents)

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )

            return (
                response.choices[0].message.content
                or "The model returned an empty response."
            )

        except RateLimitError:
            return "Model rate limit reached. Please try again later."

        except APIConnectionError:
            return "Unable to connect to the LLM provider."
