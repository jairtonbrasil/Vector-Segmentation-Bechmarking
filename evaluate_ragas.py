import pandas as pd
import qdrant_client
from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.qdrant import QdrantVectorStore
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
import os
import sys
import asyncio

from config import init_settings

from dotenv import load_dotenv
load_dotenv()


# Model Config
ragas_llm, ragas_embeddings = init_settings()

def load_questions(csv_path="questions.csv"):
    if not os.path.exists(csv_path):
        print(f"❌ Error: '{csv_path}' not find.")
        sys.exit(1)
    df = pd.read_csv(csv_path)
    return df["question"].tolist()

def get_rag_responses(strategy_name, questions):
    """
    Query the RAG and return lists of questions, answers and contexts.
    """
    print(f"Strategy: {strategy_name.upper()}...")
    
    # Qdrant
    client = qdrant_client.QdrantClient(url="http://localhost:6333")
    collection_name = f"rag_{strategy_name}_raw"
    
    try:
        vector_store = QdrantVectorStore(client=client, collection_name=collection_name)
        index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
        query_engine = index.as_query_engine(similarity_top_k=10)
    except Exception as e:
        print(f"Error loading collection '{collection_name}': {e}")
        return [], [], []

    answers = []
    contexts = []

    for q in questions:
        response = query_engine.query(q)
        answers.append(response.response)
        retrieved_texts = [node.node.get_content() for node in response.source_nodes]
        contexts.append(retrieved_texts)
        print(".", end="", flush=True)
    
    print(" ✅")
    return questions, answers, contexts

def main():
    questions = load_questions()
    strategies = ["fixed", "recursive", "semantic"]
    
    all_results = []

    for strategy in strategies:
        qs, ans, ctxs = get_rag_responses(strategy, questions)
        
        if not qs: continue
        data_dict = {
            "question": qs,
            "answer": ans,
            "contexts": ctxs
        }
        dataset = Dataset.from_dict(data_dict)

        print(f"📝 Evaluating {strategy} with Ragas...")
        
        metrics = [faithfulness, answer_relevancy]
        
        results = evaluate(
            dataset=dataset,
            metrics=metrics,
            llm=ragas_llm,
            embeddings=ragas_embeddings
        )

        df_res = results.to_pandas()
        df_res["strategy"] = strategy
        all_results.append(df_res)
        
    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)
        final_df.to_csv("ragas_full_report.csv", index=False)
        print("\nEvaluation Complete!")
        print("Results saved to 'ragas_full_report.csv'")
        
        # Show results
        print("\n--- Mean by Strategy ---")
        print(final_df.groupby("strategy")[["faithfulness", "answer_relevancy"]].mean())

if __name__ == "__main__":
    main()