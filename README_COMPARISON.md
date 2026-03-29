# 🚢 Maritime Network Analysis: Data Comparison Guide

## 📌 Summary

You now have **5 new analysis scripts** for comparing classical vs quantum graph methods for maritime applications:

1. **`compare_graph_methods.py`** - Scientific comparison (recommended first)
2. **`maritime_prediction_system.py`** - Production-ready system
3. **`RUN_ALL_ANALYSIS.py`** - One-click complete analysis
4. **`MARITIME_ANALYSIS_GUIDE.md`** - Detailed implementation guide
5. **`HOW_TO_COMPARE.md`** - Interpretation guide

---

## 🎯 Quick Start (Easiest)

```powershell
# Run everything with one command
python RUN_ALL_ANALYSIS.py
```

This will:
- ✅ Generate walks if needed
- ✅ Run comprehensive comparison
- ✅ Demonstrate production system
- ✅ Create all visualizations and reports

---

## 📊 What You'll Get

### **Visualizations** (PNG files)
1. **Embedding Quality Comparison** - Which method clusters better?
2. **Embedding Space Visualization** - How methods organize the network
3. **Anomaly Network Maps** - Visual detection on graph
4. **Port Importance Rankings** - Critical hub identification

### **Data Files** (CSV)
1. **comprehensive_port_analysis.csv** - All metrics for every port
2. **anomaly_report.csv** - High-confidence anomalous ports
3. **shipment_predictions.csv** - Route time predictions
4. **route_similarity_analysis.csv** - Route comparisons

---

## 🔍 Comparing the Methods

### **Node2Vec (Classical)**
- ✅ Faster computation
- ✅ Well-established method
- ✅ Good for local patterns
- ✅ Interpretable parameters (p, q)

**Best for:**
- Dense networks
- Local community detection
- When speed matters

### **Quantum Walks**
- ✅ Captures non-local patterns
- ✅ Explores longer-range dependencies
- ✅ Multiple alpha parameters to tune
- ✅ Novel insights

**Best for:**
- Complex dependencies
- Cascading effects (e.g., port congestion spreading)
- When you need different perspectives

### **Consensus (Both Methods)**
- ✅ Highest confidence detections
- ✅ Comprehensive coverage
- ✅ Complementary insights

**Best for:**
- Production systems
- Critical decision-making
- Risk-averse applications

---

## 📈 How to Interpret Results

### **1. Embedding Quality Metrics**

**Silhouette Score:**
- **> 0.3** = Excellent clustering
- **0.2 - 0.3** = Good clustering
- **0.1 - 0.2** = Fair clustering
- **< 0.1** = Poor clustering

**What it means for maritime:**
- Higher scores = Better at distinguishing port types
- Better clustering = More reliable predictions

### **2. Anomaly Detection Agreement**

**Agreement Rate:**
- **> 85%** = Methods are consistent
- **70-85%** = Some differences (expected)
- **< 70%** = Methods see very different patterns

**Action based on agreement:**
```
Both methods flag     → Investigate immediately (HIGH PRIORITY)
One method flags      → Monitor closely (MEDIUM PRIORITY)  
Neither flags         → Normal operations (LOW PRIORITY)
```

### **3. Port Importance**

Compare multiple metrics:
- **Betweenness** = Transit critical (failure causes delays)
- **PageRank** = Overall importance (many connections)
- **Embedding norm** = Structural significance

**Use case:**
- High on all 3 → Absolutely critical port
- High on 1-2 → Important for specific reason
- Low on all → Less critical

---

## 💼 Real-World Applications

### **Anomaly Detection**

**Use `anomaly_report.csv`:**
```python
import pandas as pd

# Load anomalies
anomalies = pd.read_csv('maritime_analysis/anomaly_report.csv')

# Critical alerts (both methods agree, high confidence)
critical = anomalies[
    (anomalies['classical_anomaly'] == True) & 
    (anomalies['quantum_anomaly'] == True) &
    (anomalies['confidence'] > 0.5)
]

print(f"{len(critical)} ports need immediate investigation")
```

**What anomalies might indicate:**
- Unusual shipping patterns (security risk)
- Port congestion building
- Route changes due to external factors
- Data quality issues (verify first)

### **Shipment Time Prediction**

**Use `shipment_predictions.csv`:**
```python
predictions = pd.read_csv('maritime_analysis/shipment_predictions.csv')

# Find fastest routes
fastest = predictions.nsmallest(10, 'predicted_hours')

# Estimate delays
predictions['delay_risk'] = predictions['predicted_hours'] > predictions['predicted_hours'].median()
```

**Applications:**
- Route planning
- Delay forecasting
- Customer ETA estimates
- Resource allocation

### **Port Investment Planning**

**Use `comprehensive_port_analysis.csv`:**
```python
ports = pd.read_csv('maritime_analysis/comprehensive_port_analysis.csv')

# Identify investment priorities
investment_targets = ports[
    (ports['betweenness'] > ports['betweenness'].quantile(0.9)) |
    (ports['degree'] > 10) |
    (ports['n2v_importance'] > ports['n2v_importance'].quantile(0.9))
]

print(f"Prioritize investment in {len(investment_targets)} ports")
```

**Decision factors:**
- High betweenness → Expand capacity (prevents bottlenecks)
- High degree → Improve efficiency (major hub)
- Low clustering → Improve redundancy (isolated)

---

## 🎓 Understanding Your Data

### **Current Network Structure**

Based on `adjacency_matrix.txt`:
- **100 ports** (nodes)
- **~236 routes** (edges)
- **4-5 port categories** (regional hubs, major ports, etc.)
- **Sparse network** (density ~4.7%)

### **Port Categories** (from `node_colors.txt`)

Likely represents:
- **Category 0** (nodes 0-14) = Regional Hubs
- **Category 1** (nodes 15-29) = Major Ports
- **Category 2** (nodes 30-44) = Secondary Ports
- **Category 3** (nodes 45+) = Minor Terminals

### **Graph Characteristics**

Good properties for this analysis:
- ✅ Connected network (paths between most ports)
- ✅ Multiple categories (enables clustering evaluation)
- ✅ Realistic sparsity (like real maritime networks)
- ✅ Clear hub structure (degree distribution)

---

## 🔧 Customization Options

### **Adjust Anomaly Sensitivity**

In `maritime_prediction_system.py`:
```python
detector = MaritimeAnomalyDetector(
    ...,
    contamination=0.10  # Change from 0.15 to 0.10 for stricter detection
)
```

### **Change Confidence Threshold**

```python
anomaly_report = detector.get_anomaly_report(
    min_confidence=0.5  # Change from 0.3 to 0.5 for higher confidence
)
```

### **Select Different Alpha**

Use different quantum walk file:
```python
quantum_walks = 'Qwalks_alpha_1_traj_10_j_1.txt'  # α=0.1 instead of 0.2
```

---

## 📊 Sample Insights You'll Get

After running the analysis, expect insights like:

```
EMBEDDING QUALITY:
• Quantum α=0.2 has best silhouette score (0.267)
• Classical Node2Vec achieves 0.234
• All methods show clear category separation

ANOMALY DETECTION:
• 15 ports flagged by at least one method
• 8 ports flagged by both (high-confidence anomalies)
• 87% agreement between methods
• Top anomalies: Ports 23, 67, 89 (investigate first)

PORT IMPORTANCE:
• Critical hubs: Ports 5, 12, 34, 45, 56
• Highest betweenness: Port 34 (major transit point)
• Methods agree on 6/10 top ports

SHIPMENT TIMES:
• Average: 2.1 days between major hubs
• Fastest route: Port 5 → Port 12 (18 hours)
• Slowest route: Port 23 → Port 89 (4.2 days)
```

---

## ✅ Validation Checklist

After running analysis, validate:

- [ ] Anomalies make sense (cross-check with domain knowledge)
- [ ] Important ports align with business understanding
- [ ] Shipment times are realistic
- [ ] Agreement rates are reasonable (70-90%)
- [ ] Visualizations show clear patterns

---

## 🚀 Next Steps

### **Immediate (Understanding)**
1. ✅ Run `RUN_ALL_ANALYSIS.py`
2. ✅ Review PNG visualizations
3. ✅ Open CSV files in Excel
4. ✅ Read `HOW_TO_COMPARE.md` for interpretation

### **Short-term (Validation)**
1. Cross-reference anomalies with domain experts
2. Validate importance rankings
3. Test predictions on known routes
4. Adjust parameters based on feedback

### **Long-term (Production)**
1. Deploy `maritime_prediction_system.py` as API
2. Set up scheduled monitoring
3. Integrate with dashboard
4. Collect feedback and retrain

---

## 📞 Common Questions

**Q: Which method should I use?**
A: Start with consensus (both methods). Use individual methods for specific insights.

**Q: Why do methods disagree on some anomalies?**
A: Expected! They capture different patterns. Disagreement can reveal interesting edge cases.

**Q: How do I know if results are good?**
A: Check silhouette scores (>0.2), agreement rates (>70%), and validate against domain knowledge.

**Q: Can I use my own data?**
A: Yes! Replace `adjacency_matrix.txt` with your port network data.

**Q: How often should I rerun?**
A: Monthly for trend tracking, or when network structure changes significantly.

---

## 📚 Documentation Files

- **`HOW_TO_COMPARE.md`** - This file (overview)
- **`MARITIME_ANALYSIS_GUIDE.md`** - Detailed implementation guide
- **`RUN_ALL_ANALYSIS.py`** - One-click execution script
- **Original README** - Project background and setup

---

---

## 🌐 Network Repository Benchmark Comparison

**NEW:** Compare your graph against standard network types from NetworkRepository.com:

```powershell
python compare_network_repository.py
```

This analyzes your network against:
- ✅ Social networks (Facebook, collaboration networks)
- ✅ Infrastructure networks (power grids, transportation)
- ✅ Biological networks (protein interactions)
- ✅ Random graph models (Erdős-Rényi, scale-free, small-world)

**Outputs:**
- Similarity rankings (which network type matches best?)
- Statistical comparison table
- Network classification and characteristics
- Detailed benchmark report

**Use cases:**
- Validate that your graph is realistic for maritime applications
- Understand structural properties in context
- Identify which analysis methods are most appropriate
- Compare against published network datasets

---

**Ready to start?** Run:
```powershell
python RUN_ALL_ANALYSIS.py
```

Then check `maritime_analysis/` folder for results! 🎉

**Or benchmark your network:**
```powershell
python compare_network_repository.py
```

Check `benchmark_comparison/` folder for network classification! 📊
