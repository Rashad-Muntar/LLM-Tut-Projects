import os
from dotenv import load_dotenv
from openai import OpenAI
import gradio as gr
from tools import tools, handle_tool_call

load_dotenv(override=True)
client = OpenAI(api_key=os.getenv('GOOGLE_API_KEY'), base_url="https://api.openai.com/v1")

google_api_key = os.getenv('GOOGLE_API_KEY')

if google_api_key is None:
    raise ValueError("GOOGLE_API_KEY is not set in the environment variables.") 

MODEL = "gemini-2.5-flasH"

system_message = """
You are a helpful assistant for an Airline called FlightAI.
Give short, courteous answers, no more than 1 sentence.
Always be accurate. If you don't know the answer, say so.
"""

def chat(message, history):
    history = [{"role": h['role'], "content": h['content']} for h in history]
    messages = [{"role": "system", "content": system_message}] + history + [{"role": "user", "content": message}]
    response = client.chat.completions.create(model=MODEL, messages=messages, tools=tools)
    
    while response.choices[0].finish_reason == "tool_calls":
        message =  response.choices[0].message
        response = handle_tool_call(message)
        message.append(message)
        message.append(response)
        response = client.chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content

gr.ChatInterface(fn=chat, type="messages").launch(share=True)


