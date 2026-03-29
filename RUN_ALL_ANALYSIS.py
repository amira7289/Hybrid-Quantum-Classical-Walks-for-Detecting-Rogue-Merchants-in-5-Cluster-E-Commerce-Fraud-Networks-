"""
QUICK REFERENCE: Run This to See Everything
"""

import subprocess
import os
import sys

print("""
╔═══════════════════════════════════════════════════════════════════════════╗
║                   MARITIME GRAPH ANALYSIS - QUICK START                   ║
║                   Classical vs Quantum Walk Comparison                    ║
╚═══════════════════════════════════════════════════════════════════════════╝

This script will run the complete analysis pipeline and show you:
  1. How well each method clusters ports by category
  2. What anomalous ports each method detects
  3. Which ports are most important in the network
  4. Predicted shipment times between major hubs
  5. Visual comparisons of all methods

Press ENTER to continue or Ctrl+C to cancel...
""")

input()

repo_root = os.path.dirname(__file__)

# Check if walk files exist (any classical and any quantum)
repo_files = os.listdir(repo_root)
walks_exist = (
    any(f.startswith('2ndRW_walks') for f in repo_files) and
    any(f.startswith('Qwalks_') for f in repo_files)
)

if not walks_exist:
    print("\n⚠️  Walk files not found. Generating them first...")
    print("\n" + "="*80)
    print(" STEP 1: Generating Classical Random Walks (Node2Vec)")
    print("="*80)
    
    try:
        subprocess.run([sys.executable, 'main.py'], check=True, cwd=repo_root)
    except Exception as e:
        print(f"\n❌ Error running main.py: {e}")
        print("Please run manually: python main.py")
        sys.exit(1)
    
    print("\n" + "="*80)
    print(" STEP 2: Generating Quantum Walks")
    print("="*80)
    
    try:
        subprocess.run([sys.executable, 'clustered_quantum.py'], check=True, cwd=repo_root)
    except Exception as e:
        print(f"\n❌ Error running clustered_quantum.py: {e}")
        print("Please run manually: python clustered_quantum.py")
        sys.exit(1)

print("\n" + "="*80)
print(" STEP 3: Comprehensive Method Comparison")
print("="*80)

try:
    subprocess.run([sys.executable, 'compare_graph_methods.py'], check=True, cwd=repo_root)
except Exception as e:
    print(f"\n❌ Error: {e}")
    sys.exit(1)

print("\n" + "="*80)
print(" STEP 4: Production System Demonstration")
print("="*80)

try:
    subprocess.run([sys.executable, 'maritime_prediction_system.py'], check=True, cwd=repo_root)
except Exception as e:
    print(f"\n❌ Error: {e}")
    sys.exit(1)

print("\n" + "="*80)
print(" ✅ ANALYSIS COMPLETE!")
print("="*80)

# Show results location
output_dir = os.path.join(repo_root, 'maritime_analysis')
if os.path.exists(output_dir):
    print(f"\n📂 Results saved to: {output_dir}")
    print("\n📊 Visualization files:")
    for file in sorted(os.listdir(output_dir)):
        if file.endswith('.png'):
            print(f"   • {file}")
    
    print("\n📄 Data files:")
    for file in sorted(os.listdir(output_dir)):
        if file.endswith('.csv'):
            print(f"   • {file}")
    
    print("\n" + "="*80)
    print(" 🎯 NEXT STEPS:")
    print("="*80)
    print("  1. Open the PNG files to view visualizations")
    print("  2. Open CSV files in Excel/Tableau for detailed analysis")
    print("  3. Review HOW_TO_COMPARE.md for interpretation guide")
    print("  4. Check MARITIME_ANALYSIS_GUIDE.md for business applications")
    print("="*80)
else:
    print("\n⚠️  Output directory not created. Check for errors above.")

print("""

╔═══════════════════════════════════════════════════════════════════════════╗
║                              KEY FINDINGS                                 ║
╚═══════════════════════════════════════════════════════════════════════════╝

Check the following files for insights:

🔍 ANOMALY DETECTION:
   → maritime_analysis/3_anomaly_network_visualization.png
   → maritime_analysis/anomaly_report.csv

📊 METHOD COMPARISON:
   → maritime_analysis/1_embedding_quality_comparison.png
   → maritime_analysis/2_embedding_space_visualization.png

🚢 PORT ANALYSIS:
   → maritime_analysis/4_port_importance_rankings.png
   → maritime_analysis/comprehensive_port_analysis.csv

⏱️ SHIPMENT PREDICTIONS:
   → maritime_analysis/shipment_predictions.csv

═══════════════════════════════════════════════════════════════════════════
""")
