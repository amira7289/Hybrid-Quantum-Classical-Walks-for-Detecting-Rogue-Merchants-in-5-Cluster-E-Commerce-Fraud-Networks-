import os
import subprocess
import sys
import time

def run_ecommerce_pipeline():
    datasets = [
        (r"C:\Users\HP\Downloads\archive\Fraudulent_E-Commerce_Transaction_Data_2.csv", "ecommerce_data_2", "ecommerce_results_2"),
        (r"C:\Users\HP\Downloads\archive\Fraudulent_E-Commerce_Transaction_Data.csv", "ecommerce_data_1", "ecommerce_results_1"),
    ]
    
    for csv_path, data_dir, results_dir in datasets:
        print("="*80)
        print(f"PIPELINE START: {os.path.basename(csv_path)}")
        print("="*80)
        
        # Check if CSV exists
        if not os.path.exists(csv_path):
            print(f"Error: CSV file not found: {csv_path}")
            continue
            
        # Step 1: Process data
        print(f"\n[1/2] Processing raw CSV into graph network...")
        try:
            subprocess.run([sys.executable, 'process_ecommerce.py', '--input', csv_path, '--output', data_dir], check=True)
            print(f"Data processing complete! Saved to {data_dir}/")
        except subprocess.CalledProcessError as e:
            print(f"Error during data processing: {e}")
            continue
            
        time.sleep(2)
        
        # Step 2: Run quantum fraud detection
        print(f"\n[2/2] Running quantum fraud detection analysis...")
        try:
            subprocess.run([sys.executable, 'quantum_fraud_detection.py', data_dir, results_dir], check=True)
            print(f"Quantum analysis complete! Results saved to {results_dir}/")
        except subprocess.CalledProcessError as e:
            print(f"Error during quantum analysis: {e}")
            continue
            
        print(f"\nPIPELINE SUCCESS FOR {os.path.basename(csv_path)}!")
        print("="*80)
        print("\n\n")

if __name__ == "__main__":
    run_ecommerce_pipeline()
