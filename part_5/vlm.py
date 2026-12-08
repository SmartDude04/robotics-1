import os
from typing import overload

from ollama import Message, Client
from dotenv import load_dotenv

class Vlm:
    def __init__(self):
        load_dotenv()
        self.client = Client(
            host='http://svr2.cscms.rpi.edu',
            auth=(os.getenv("OLLAMA_USER"), os.getenv("OLLAMA_PASSWORD")),
            timeout=300.0
        )
        
        self.messages: list[Message] = [
            Message(role="system", content=" ".join(open("part_5/system-prompt.txt").readlines())),
        ]

    def chat(self, message: Message | list[Message]) -> Message:
        if type(message) is Message:
            self.messages.append(message)
        elif type(message) is list[Message]:
            self.messages.extend(message)
        res = self.client.chat(model="qwen4:35b-a3b-q4_K_M", messages=self.messages, think=True, format="json")

        return res.message
