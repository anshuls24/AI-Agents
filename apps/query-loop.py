"""
Generate and execute multiple randomized queries against documents, saving results to CSV.
"""
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
import random
import csv

# Load documents and build the vector index
documents = SimpleDirectoryReader("data").load_data()
index = VectorStoreIndex.from_documents(documents)

# Create query engine
query_engine = index.as_query_engine()

base_queries = [
    "Give me the name and job title.",
    "Extract the job history in JSON format.",
    "What is the individual's current position?",
    "Where is this person located?",
    "Summarize the person's career path.",
    "List all companies they have worked for.",
    "Provide an overview of their skills and expertise.",
]

csv_file = "query_responses.csv"

with open(csv_file, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Query Number", "Query", "Response"])

    for i in range(20):
        query = random.choice(base_queries)
        variation = random.choice(["", " Please return it in JSON.", " Extract it as a list.", " Focus on recent jobs."])
        full_query = query + variation
        
        response = query_engine.query(full_query)
        writer.writerow([i + 1, full_query, str(response)])

        print(f"Query {i+1}: {full_query}")
        print(response)
        print("-" * 40)

print(f"Results saved to {csv_file}")