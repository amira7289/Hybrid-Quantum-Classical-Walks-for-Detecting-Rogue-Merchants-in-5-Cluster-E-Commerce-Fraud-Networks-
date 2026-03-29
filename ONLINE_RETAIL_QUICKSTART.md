# 🚀 Quick Start: Online Retail II Fraud Detection

## Overview
This guide shows you how to run fraud detection on the **Online Retail II dataset** using hybrid quantum-classical walks.

---

## 📋 Prerequisites

1. **Install Dependencies**:
```powershell
pip install -r requirements.txt
```

Required packages:
- pandas, numpy (data processing)
- networkx (graph analysis)
- gensim (Word2Vec embeddings)
- scikit-learn (machine learning)
- matplotlib, seaborn (visualization)
- openpyxl (Excel file reading)

---

## 🎯 Running the Analysis

### **Option 1: One-Click Complete Pipeline** (Recommended)

Run everything with a single command:

```powershell
python run_online_retail_analysis.py
```

This will:
1. ✅ Process the Online Retail II dataset
2. ✅ Build customer network (100 top spenders)
3. ✅ Generate classical random walks
4. ✅ Generate quantum walks (optional, can skip if slow)
5. ✅ Detect fraudulent customers
6. ✅ Create visualizations and reports

**Expected time**: 2-10 minutes (without quantum walks)

---

### **Option 2: Step-by-Step Execution**

#### **Step 1: Process the Dataset**
```powershell
python process_online_retail.py
```

**Outputs**:
- `online_retail_processed/adjacency_matrix.txt` (100×100 network)
- `online_retail_processed/customer_info.csv` (customer metrics)
- `online_retail_processed/edges.txt` (network connections)
- `online_retail_processed/network_overview.png` (visualization)

#### **Step 2: Generate Classical Walks**
```powershell
python main.py --input online_retail_processed/edges.txt --output online_retail_processed/classical_walks.txt
```

#### **Step 3: Generate Quantum Walks** (Optional)
```powershell
python generate_online_retail_qwalks.py
```
⚠️ This can take 5-30 minutes depending on your system.

#### **Step 4: Run Fraud Detection**
```powershell
python analyze_online_retail_fraud.py
```

**Outputs**:
- `online_retail_processed/fraud_detection_report.csv` ⭐
- `online_retail_processed/fraud_analysis_results.png` ⭐

---

## 📊 Understanding the Results

### **Fraud Detection Report (CSV)**

Open `online_retail_processed/fraud_detection_report.csv` to see:

| Column | Description |
|--------|-------------|
| `OriginalCustomerID` | Real customer ID from dataset |
| `MappedID` | Graph node ID (0-99) |
| `Community` | Business cluster (0-4) |
| `RiskScore` | **Overall fraud risk (0-1, higher = riskier)** ⭐ |
| `Anomaly_Classical` | Flagged by classical method |
| `Anomaly_Distance` | Flagged by distance-based method |
| `Anomaly_Degree` | Unusual network connections |
| `Anomaly_Consensus` | **Flagged by MULTIPLE methods (high confidence)** ⭐ |
| `TotalSpent` | Total spending amount |
| `OrderCount` | Number of orders |
| `SpendingVolatility` | How erratic spending is |
| `NetworkDegree` | Number of connections |

### **Risk Score Interpretation**

- **0.7 - 1.0**: 🔴 **Critical Risk** - Immediate investigation
- **0.5 - 0.7**: 🟠 **High Risk** - Enhanced monitoring
- **0.3 - 0.5**: 🟡 **Medium Risk** - Watch list
- **0.0 - 0.3**: 🟢 **Low Risk** - Normal behavior

### **Consensus Anomalies** ⭐

Customers with `Anomaly_Consensus = True` are flagged by **BOTH**:
- Classical walk analysis (local behavior)
- Distance-based analysis (global patterns)

→ **Highest confidence fraud indicators!**

---

## 📈 Visualization Guide

Open `online_retail_processed/fraud_analysis_results.png`:

### **Panel 1: t-SNE Embedding (Top Left)**
- **Blue dots**: Normal customers
- **Red dots**: High-risk anomalies
- **Pattern**: Red dots should be scattered or form small isolated clusters

### **Panel 2: Risk Score Distribution (Top Right)**
- Shows how many customers at each risk level
- Red line = 90th percentile (top 10% riskiest)

### **Panel 3: Spending vs Risk (Middle Left)**
- X-axis: How much customer spent
- Y-axis: Risk score
- Colors: Different communities
- **Look for**: High spenders with high risk (potential fraud)

### **Panel 4: Network Activity vs Risk (Middle Center)**
- X-axis: Number of connections
- Y-axis: Risk score
- **Look for**: Very isolated (degree < 5) or over-connected (degree > 30) customers

### **Panel 5: Spending Volatility vs Risk (Middle Right)**
- X-axis: How erratic spending is
- Y-axis: Risk score
- **Look for**: High volatility + high risk = erratic fraudster

### **Panel 6: Risk by Community (Bottom Left)**
- Shows which communities have highest average risk
- **Look for**: Communities with unusually high risk scores

### **Panel 7: Detection Methods Comparison (Bottom Center)**
- Compares how many anomalies each method found
- **Consensus** = customers flagged by multiple methods

### **Panel 8: Top 10 Riskiest Customers (Bottom Right)**
- Bar chart of highest risk scores
- Customer IDs shown on Y-axis

---

## 🚨 Identifying Fraud Types

### **1. Counterfeit/Scam Sellers**
**Indicators**:
- ✅ Anomaly_Consensus = True
- ✅ High SpendingVolatility
- ✅ Low ProductDiversity
- ✅ Isolated network position (low degree)

**Action**: Suspend immediately, investigate transaction history

### **2. Money Laundering**
**Indicators**:
- ✅ Very high TotalSpent
- ✅ High OrderCount with low diversity
- ✅ Connections to multiple communities
- ✅ High NetworkDegree

**Action**: Report to authorities, freeze account

### **3. Account Takeover**
**Indicators**:
- ✅ Sudden spike in RiskScore (if you have historical data)
- ✅ Unusual community membership
- ✅ SpendingVolatility spike

**Action**: Verify identity, reset credentials

### **4. Bulk Buyer Fraud**
**Indicators**:
- ✅ Extremely high Quantity
- ✅ Low ProductDiversity (buying same item repeatedly)
- ✅ High RiskScore

**Action**: Verify business legitimacy, check for reselling scams

---

## 🔍 Sample Analysis Workflow

### **Example 1: Finding Top 10 Suspicious Customers**

```powershell
# In Python or Excel, sort fraud_detection_report.csv by RiskScore descending
# Look at top 10 rows
```

**Questions to ask**:
1. What's their spending pattern? (TotalSpent, OrderCount)
2. Are they isolated? (NetworkDegree < 5)
3. Which community do they belong to?
4. Is Anomaly_Consensus True? (Highest priority!)

### **Example 2: Finding Consensus Anomalies**

```powershell
# Filter fraud_detection_report.csv where Anomaly_Consensus = True
```

These are your **highest confidence fraud cases**.

### **Example 3: Community-Specific Analysis**

```powershell
# Group by Community, calculate average RiskScore
# Find communities with unusually high fraud rates
```

Helps identify which product categories are most vulnerable.

---

## 📝 Next Steps After Detection

### **High-Risk Customers (Consensus Anomalies)**:
1. ✅ Suspend account immediately
2. ✅ Review all past transactions
3. ✅ Contact customer for verification
4. ✅ Report to fraud team

### **Medium-Risk Customers**:
1. ✅ Add to watchlist
2. ✅ Require additional verification for future orders
3. ✅ Monitor for 30 days
4. ✅ Re-run analysis monthly

### **Low-Risk Customers**:
1. ✅ No action needed
2. ✅ Continue normal monitoring

---

## 🛠️ Customization Options

### **Adjust Network Size**

In `process_online_retail.py`, line ~90:
```python
# Change this number to analyze more/fewer customers
top_customers = customer_metrics.nlargest(100, 'TotalSpent')['CustomerID'].tolist()
```

### **Adjust Contamination Rate**

In `analyze_online_retail_fraud.py`, line ~75:
```python
# Change 0.1 to adjust expected fraud percentage (0.05 = 5%, 0.2 = 20%)
iso_forest = IsolationForest(contamination=0.1, random_state=42)
```

### **Adjust Similarity Threshold**

In `process_online_retail.py`, line ~130:
```python
# Lower threshold = more connections (0.01-0.1 recommended)
if similarity >= 0.05:
```

---

## ❓ Troubleshooting

### **Error: "online_retail_II.xlsx not found"**
- Ensure the Excel file is in the correct location:
  `online_retail_II.xlsx/online_retail_II.xlsx`

### **Error: "openpyxl not installed"**
```powershell
pip install openpyxl
```

### **Quantum walk generation taking too long**
- Skip it! Press 'n' when prompted
- Classical walks alone are sufficient for fraud detection

### **Not enough connections in network**
- Lower the similarity threshold in `process_online_retail.py`
- Increase the number of customers analyzed (>100)

### **Memory error**
- Reduce network size (use top 50 customers instead of 100)
- Close other applications

---

## 📚 Understanding the Dataset

**Online Retail II** contains real e-commerce transactions from a UK-based online retailer (2009-2011).

**Columns**:
- `Invoice`: Transaction ID
- `StockCode`: Product code
- `Description`: Product name
- `Quantity`: Number of items
- `InvoiceDate`: Transaction date
- `Price`: Unit price
- `Customer ID`: Unique customer ID
- `Country`: Customer country

**Network Construction**:
- **Nodes** = Customers (top 100 by spending)
- **Edges** = Shared product purchases (Jaccard similarity ≥ 0.05)
- **Communities** = Detected via Louvain algorithm

---

## 🎯 Summary

**What You Get**:
✅ Processed 100-customer network from real e-commerce data
✅ Fraud risk scores for each customer
✅ Visual analysis of spending patterns and anomalies
✅ Consensus-based high-confidence fraud detection

**Key Files**:
- 📊 `fraud_detection_report.csv` - Detailed results
- 📈 `fraud_analysis_results.png` - Visualizations
- 👥 `customer_info.csv` - Customer profiles

**Next Action**:
Run the analysis and review the top 10 suspicious customers in the fraud report!

```powershell
python run_online_retail_analysis.py
```

---

## 📧 Need Help?

- Check generated files in `online_retail_processed/` folder
- Review this guide for interpretation
- See `ECOMMERCE_FRAUD_DETECTION.md` for detailed methodology
