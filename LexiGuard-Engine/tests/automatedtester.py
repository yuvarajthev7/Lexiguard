import pandas as pd
import time
from tqdm import tqdm
import sys
import os

# This tells Python to look in the parent directory so it can find 'src'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import your core pipeline function
from src.generate_risk import run_lexiguard_pipeline

def run_automated_tests(input_csv="tests/test_queries.csv", output_csv="tests/test_results.csv"):
    print("🚀 Starting Automated Legal Audit Tests...")

    df = pd.read_csv(input_csv)
    results = []

    for index, row in tqdm(df.iterrows(), total=df.shape[0], desc="Running Queries"):
        query = row['Query']
        expected_category = row['Category']

        start_time = time.time()

        try:
            # Send the query to your LexiGuard engine
            response, nli_confidence, verdict, top_source = run_lexiguard_pipeline(query)

        except Exception as e:
            response = f"ERROR: {str(e)}"
            nli_confidence = 0.0
            verdict = "Error"
            top_source = "None"

        end_time = time.time()
        latency = round(end_time - start_time, 2)

        # Save the telemetry
        results.append({
            "Query": query,
            "Category": expected_category,
            "Generated_Response": response,
            "Verdict": verdict,
            "NLI_Confidence_%": nli_confidence,
            "Top_Source_Cited": top_source,
            "Latency_Seconds": latency
        })

    # Export the final data
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_csv, index=False)
    print(f"\n✅ Testing Complete! Results saved to {output_csv}")
    print(f"Average Latency: {results_df['Latency_Seconds'].mean():.2f} seconds")

if __name__ == "__main__":
    run_automated_tests()
