import time

import dotenv
import os
from openai import OpenAI
import tiktoken
from transformers import AutoTokenizer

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
        self.input_tokens = 0
        self.output_tokens = 0
        self.iteration = 0

    # Sliding window to keep the last few messages in the conversation history
    # def trim_messages(self, max_number=4):
    #     if (len(self.messages) < max_number):
    #         return

    #     system_message = [m for m in self.messages if m["role"] == "system"]
    #     other_messages = [m for m in self.messages if m["role"] != "system"]

    #     trimmed_messages = other_messages[-max_number:]

    #     self.messages = [*system_message, *trimmed_messages]

    # Summarize the first five messages in the conversation history every 5 iterations
    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return

        system_message = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]

        early_messages = other_messages[:5]
        last_messages = other_messages[5:]

        summarize_response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=[
                *early_messages,
                {"role": "user", "content": "Please summarize the above conversation in a concise manner keeping facts intact. Do not add any new information."}
            ]
        )

        summarized_message = {
            "role": "system",
            "content": f'''Summary of five early messages: {summarize_response.choices[0].message.content}'''
        }

        self.messages = [*system_message, summarized_message, *last_messages]

        print(f"Summarized messages: {summarized_message['content']}")

        print("Summarization is successful.")

    def bot(self, message):
        self.messages.append({"role": "user", "content": message})
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-20b',
            messages=self.messages,
            stream=True
        )

        # Applying streaming response handling
        response_text = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    response_text += delta
                    print(delta, end="", flush=True)
                    time.sleep(0.05)  # Simulate streaming delay

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens
        print()  # Move to the next line after streaming is done

        self.messages.append(
            {"role": "assistant",
             "content": response_text}
        )

        # response_text = response.choices[0].message.content
        # self.messages.append({"role": "assistant", "content": response_text})

        # self.total_tokens += response.usage.total_tokens
        # self.input_tokens += response.usage.prompt_tokens
        # self.output_tokens += response.usage.completion_tokens

        # self.trim_messages()
        self.summarize_messages()
        return response_text

    def chat(self):

        # Initialize tiktoken encoding
        # encoding = tiktoken.get_encoding("cl100k_base")

        # Initialize the tokenizer for LLaMA 3.1-8B model
        encoding = AutoTokenizer.from_pretrained('meta-llama/Llama-3.1-8B')

        print("Welcome to the chat bot! Type 'q' to quit.")
        while True:
            self.iteration += 1
            user_input = input("You: ").strip()
            if user_input.lower() == "q":
                print("Goodbye!")
                break
            # Display input token count
            print(f"Input tokens: {len(encoding.encode(user_input))}")

            if len(encoding.encode(user_input)) > 200:
                print(
                    "Input exceeds the maximum token limit of 200. Please shorten your message.")
                continue

            if self.total_tokens > 5000:
                print(
                    "Total tokens exceeded the maximum limit of 5000. Please start a new conversation.")
                break

            self.bot(user_input)
            # response = self.bot(user_input)
            # print(f"Bot: {response}")

    def report(self):
        for message in self.messages:
            print(message)
        print(f"Consumed tokens: {self.total_tokens}")
        print(f"Input tokens: {self.input_tokens}")
        print(f"Output tokens: {self.output_tokens}")

        # for example:Cost of tokens: $0.04 per 1M input tokens, $0.08 per 1M output tokens
        print(
            f"Cost of tokens: ${(self.input_tokens * 0.04 + self.output_tokens * 0.08)/1_000_000:.6f}")


def main():
    bot = CHATBOT()
    bot.chat()
    bot.report()


if __name__ == "__main__":
    main()
