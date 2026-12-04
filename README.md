## Development and Deployment of a 'Chat with LLM' Application Using the Gradio Blocks Framework

### AIM:
To design and deploy a "Chat with LLM" application by leveraging the Gradio Blocks UI framework to create an interactive interface for seamless user interaction with a large language model.

### PROBLEM STATEMENT:
Interacting with Large Language Models (LLMs) through command-line interfaces or raw Python scripts is unintuitive for end users and lacks built-in state management for multi-turn conversations. Furthermore, relying on external proprietary APIs introduces authentication overhead and rate-limit constraints. There is a need to design a responsive, web-based conversational interface that maintains session history, supports real-time text generation using an open-source LLM (Qwen/Qwen2.5-1.5B-Instruct), and can be deployed effortlessly as an accessible web application.

### DESIGN STEPS:

#### STEP 1: Environment Setup & Model Initialization
Configure a GPU-accelerated runtime (Google Colab T4 GPU) and install the required Python libraries (gradio, transformers, accelerate, and torch). Load the pre-trained open-source large language model (Qwen/Qwen2.5-1.5B-Instruct) using the Hugging Face transformers text-generation pipeline with float16 precision for fast inference.

#### STEP 2: Backend Chat Logic & State Management
Define a Python callback function (chat_with_llm) that accepts the user's current prompt and the ongoing chat_history list. Append the new user message to the history, prepend a system instruction for context, pass the structured conversation array to the LLM pipeline to generate a response, and append the assistant's reply back to chat_history to preserve multi-turn conversational memory.

#### STEP 3: UI Construction with Gradio Blocks & Deployment
Construct a custom web layout inside a gr.Blocks() context manager comprising a gr.Markdown header, a gr.Chatbot display window, a gr.Row containing a gr.Textbox input field and a gr.Button ("Send"), and a gr.ClearButton to reset the conversation. Bind both the .submit() event (Enter key) and .click() event (Send button) to the backend function, and deploy the application using demo.launch(share=True) to generate both an inline interface and a public shareable URL.

### PROGRAM:
```
!pip install -q gradio transformers accelerate torch

import torch
import gradio as gr
from transformers import pipeline

# Load lightweight, fast, free LLM directly into Colab
model_id = "Qwen/Qwen2.5-1.5B-Instruct"

pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype=torch.float16,
    device_map="auto"
)

print("Model loaded successfully! No API key needed.")

def chat_with_llm(user_message, chat_history):
    if not user_message.strip():
        return "", chat_history

    # User message-ah chat history-la add panrom
    chat_history.append({"role": "user", "content": user_message})

    # System prompt + chat history-ah model-ku anuppurom
    messages = [{"role": "system", "content": "You are a helpful and concise AI assistant."}] + chat_history

    # Generate response from local model
    outputs = pipe(
        messages,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7
    )

    # Extract bot reply
    bot_reply = outputs[0]["generated_text"][-1]["content"]

    # Bot reply-ah history-la add panrom
    chat_history.append({"role": "assistant", "content": bot_reply})

    return "", chat_history

with gr.Blocks() as demo:
    gr.Markdown("# 🤖 Chat with LLM (No API Key - Hugging Face + Gradio)")
    gr.Markdown("Running **Qwen 2.5 (1.5B)** directly on Google Colab GPU.")

    # Gradio 6.0-la type="messages" thevai illa
    chatbot = gr.Chatbot(height=400, label="LLM Chat")

    with gr.Row():
        msg_box = gr.Textbox(
            placeholder="Ask me anything...",
            show_label=False,
            scale=4,
            container=False
        )
        submit_btn = gr.Button("Send", variant="primary", scale=1)

    clear_btn = gr.ClearButton([msg_box, chatbot], value="Clear Chat")

    # Enter press & Send button click events
    msg_box.submit(chat_with_llm, [msg_box, chatbot], [msg_box, chatbot])
    submit_btn.click(chat_with_llm, [msg_box, chatbot], [msg_box, chatbot])

# Gradio 6.0-la theme-ah launch()-kulla thaan kudukkanum
demo.launch(theme=gr.themes.Soft(), share=True, debug=True)
```
### OUTPUT:
<img width="1600" height="745" alt="WhatsApp Image 2026-12-03 at 7 27 37 PM" src="https://github.com/user-attachments/assets/2275abbd-24be-41d0-86c7-aa7e67dee270" />
<img width="1600" height="807" alt="WhatsApp Image 2026-12-03 at 7 27 40 PM" src="https://github.com/user-attachments/assets/95c7af28-9efe-441c-9b10-2ba94ac62f8e" />

### RESULT:
Thus, a "Chat with LLM" interactive web application was successfully designed, implemented, and deployed using the Gradio Blocks UI framework integrated with the Qwen/Qwen2.5-1.5B-Instruct large language model, enabling seamless multi-turn user interaction.
