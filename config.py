import os
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# Carrega as variáveis do .env
load_dotenv()

def init_settings():
    """
    Configure global settings for LlamaIndex to ensure economy and efficiency.
    """
    
    llm = OpenAI(
        model="gpt-4o-mini",
        temperature=0.1, 
        max_tokens= 2000
    )

    
    embed_model = OpenAIEmbedding(
        model="text-embedding-3-small"
    )


    Settings.llm = llm
    Settings.embed_model = embed_model
    
    print("Configuration Loaded")
    
    return llm, embed_model