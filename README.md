# 🛒 E-Commerce Customer Segmentation using Unsupervised Learning

Segmenting the customers of a UK online retailer into actionable groups using **RFM analysis** (Recency, Frequency, Monetary value) and **clustering algorithms** (K-Means, DBSCAN and Agglomerative/Hierarchical).

| | |
|---|---|
| **Domain** | Retail / E-Commerce Analytics |
| **Task** | Customer Segmentation (Clustering) |
| **Learning type** | Unsupervised Machine Learning |
| **Final model** | K-Means with k = 4 |
| **Notebook** | `ecommerce_customer_segmentation_documented.ipynb` |

---

## 📌 Problem Statement

Online retailers serve customers whose buying habits differ widely. Treating them all the same leads to generic marketing, poor retention and missed revenue.

This project groups customers by **how recently, how often and how much they buy**. The data has no labels, so clustering is used to discover natural groups.

> **Business question:** Which types of customers does the business have, and how should each group be targeted?

---

## 📂 Dataset

- **Source:** [Kaggle: `carrie1/ecommerce-data`](https://www.kaggle.com/datasets/carrie1/ecommerce-data) (Online Retail transactions)
- **Period:** 01/12/2010 to 09/12/2011
- **Size:** 541,909 rows × 8 columns
- **Note:** a UK-based, non-store online retailer; many customers are wholesalers.

| Column | Description |
|---|---|
| `InvoiceNo` | Invoice number (prefix `C` marks a cancellation) |
| `StockCode` | Product code |
| `Description` | Product name |
| `Quantity` | Units per transaction line |
| `InvoiceDate` | Date and time of the transaction |
| `UnitPrice` | Price per unit (£) |
| `CustomerID` | Unique customer identifier |
| `Country` | Customer's country |

---

## 🔄 Workflow

1. **Data cleaning:** removed rows with missing `CustomerID`, duplicates, cancelled invoices and invalid quantities or prices; fixed data types.
2. **Feature engineering:** built one row per customer with Recency, Frequency and Monetary value (RFM).
3. **Exploratory data analysis:** distributions, outliers, skewness, correlations and revenue by country.
4. **Preprocessing:** `log1p` transformation to reduce skewness, then `StandardScaler`.
5. **Choosing k:** Elbow method and Silhouette score for k = 2 to 10.
6. **Modelling:** K-Means, DBSCAN and Agglomerative (Ward) clustering.
7. **Comparison and selection:** algorithms compared on cluster quality, coverage and business usability.
8. **Profiling:** each segment described and linked to a marketing action.

### Data cleaning summary

| Step | Rows remaining |
|---|---|
| Original dataset | 541,909 |
| After removing missing `CustomerID` | 406,829 |
| After removing duplicates | 401,604 |
| After removing cancelled and invalid records | 392,692 |

The cleaned data covers **4,338 customers**.

---

## 🤖 Algorithm Comparison

| Criterion | K-Means (k = 4) | Agglomerative, Ward (k = 5) | DBSCAN (eps = 0.5) |
|---|---|---|---|
| Clusters found | 4 | 5 | 2 (plus 62 noise points) |
| Customers assigned a segment | 100% | 100% | 98.6% |
| Silhouette score | **0.3375** | 0.2809 (sampled) | 0.293 (noise excluded) |
| Silhouette at k = 4 | **0.3375** | 0.2736 (sampled) | not applicable |
| Actionable for marketing | **Yes** | Partly | No, only two broad groups |
| Can score new customers | **Yes** | No | No |

### ✅ Selected model: K-Means (k = 4)

- Highest silhouette score at every comparable number of clusters.
- Assigns every customer to a segment.
- Produces four clearly different RFM profiles that map directly to marketing actions.
- New customers can be assigned with `kmeans.predict()`, and it scales to large customer bases.

DBSCAN is not suitable for segmentation on this data (the RFM data forms one continuous cloud), but it is useful for flagging the 62 unusual customers. `k = 2` scores higher (0.4328) but only separates active from inactive customers, which is too coarse for targeted marketing.

---

## 📊 Customer Segments

| Segment | Avg. Recency | Avg. Frequency | Avg. Monetary | Customers | Revenue share | Suggested action |
|---|---|---|---|---|---|---|
| **Champions** | 12 days | 13.8 orders | £8,088 | 713 (16.4%) | 64.9% | Reward and retain: VIP perks, early access, account management |
| **At-Risk Regulars** | 72 days | 4.1 orders | £1,802 | 1,166 (26.9%) | 23.6% | Re-engage before they lapse with personalised offers |
| **Recent Low-Spenders** | 18 days | 2.2 orders | £557 | 837 (19.3%) | 5.3% | Nurture: onboarding, cross-sell, second-order incentives |
| **Lost / Inactive** | 182 days | 1.3 orders | £341 | 1,622 (37.4%) | 6.2% | Low-cost win-back campaigns |

### Key insights

- **Revenue is highly concentrated.** 16.4% of customers generate 64.9% of revenue, and the top two segments (43.3% of customers) generate 88.5%.
- **The largest segment is the least valuable.** Lost / Inactive customers are 37.4% of the base but only 6.2% of revenue.
- **At-Risk Regulars are the main opportunity.** They already spend meaningfully but have not purchased for over two months.

> Segment names are interpretations of each cluster's RFM profile. Cluster numbers are arbitrary, so assign names from the profile table, not the cluster number.

---

## ⚙️ Getting Started

### Requirements

- Python 3.9+
- `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `scipy`
- `kagglehub` (to download the dataset)
- `jupyter` (to run the notebook)

### Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy kagglehub jupyter
```

### Run

```bash
jupyter notebook ecommerce_customer_segmentation_documented.ipynb
```

The notebook downloads the dataset automatically with `kagglehub` on first run. Depending on your setup, Kaggle may ask you to authenticate.

---

## ⚠️ Limitations

- The silhouette score of about 0.34 indicates **moderate** separation. Customer behaviour is a continuum, so segment boundaries are somewhat arbitrary.
- K-Means assumes compact, roughly spherical clusters. The log transformation and scaling help to meet this assumption.
- Agglomerative silhouette scores were estimated on a 2,000-customer sample for speed, so they are approximate.
- The dataset covers one year of a single retailer, so the segments may not generalise to other businesses.

## 🚀 Possible Next Steps

- Add features such as average order value, product-category mix or purchase interval.
- Track how customers move between segments over time.
- Review the 62 DBSCAN noise customers individually.
- Deploy the fitted scaler and K-Means model to segment new customers automatically.
