from llama_index.core.node_parser import (
    TokenTextSplitter,
    SentenceSplitter,
    SemanticSplitterNodeParser
)
from config import init_settings

_, embed_model = init_settings()

def get_chunker(strategy_name: str):
    
    if strategy_name == "fixed":
        
        return TokenTextSplitter(
            chunk_size=512, 
            chunk_overlap=50
        )

    elif strategy_name == "recursive":
        return SentenceSplitter(
            chunk_size=512, 
            chunk_overlap=50
        )

    elif strategy_name == "semantic":
        return SemanticSplitterNodeParser(
            buffer_size=1, 
            breakpoint_percentile_threshold=85, # Lower = Smaller chunks
            embed_model=embed_model
        )
    
    else:
        raise ValueError(f"Unknown strategy: {strategy_name}")