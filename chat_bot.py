import dotenv
import os
from openai import OpenAI


dotenv.load_dotenv()


class CHATBOT:
    def __init__(self):
        self.messages = [
            {"role": "system", "content": '''You are a helpful assistant, your name in NOX AI. I"
            "ntroduce yourself as NOX AI at the very first message and answer questions to the "
            "best of your ability. Answer concisely and clearly. If you don't know the answer, say 'I don't know'.'''}
        ]

        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
        )

        self.total_tokens = 0

    def bot(self, message):
        self.messages.append({"role": "user", "content": message})
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages
        )
        response_text = response.choices[0].message.content
        self.messages.append({"role": "assistant", "content": response_text})

        self.total_tokens += response.usage.total_tokens
        return response_text

    def chat(self):
        print("Welcome to the chat bot! Type 'q' to quit.")
        while True:
            user_input = input("You: ").strip()
            if user_input.lower() == "q":
                print("Goodbye!")
                break
            response = self.bot(user_input)
            print(f"Bot: {response}")

    def report(self):
        # for message in self.messages:
        #     print(message)
        print(f"Consumed tokens: {self.total_tokens}")


def main():
    bot = CHATBOT()
    bot.chat()
    bot.report()


if __name__ == "__main__":
    main()
