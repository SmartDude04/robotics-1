import base64
import os

import cv2.typing
from dotenv import load_dotenv
from ollama import Message, Client, Image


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
        self.messages.append(res.message)
        return res.message
    
def construct_image(image: cv2.typing.MatLike) -> Image:
    success, encoded_image = cv2.imencode(".png", image)
    if not success:
        raise ValueError("Failed to encode image to construct message")
    
    return Image(value=base64.b64encode(encoded_image).decode("utf-8"))

def construct_message(prompt: str, image: cv2.typing.MatLike | None = None, role: str = "tool") -> Message:
    if image is not None:    
        return Message(role=role, content=prompt, images=[construct_image(image)])
    else:
        return Message(role=role, content=prompt)
        