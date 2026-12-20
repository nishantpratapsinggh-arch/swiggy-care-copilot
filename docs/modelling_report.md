# Modelling Report (Part B)

## 1. Customer Segmentation (K-Means)
Built customer-level table with **1048 unique customers** using `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days` (standardised).

### K-Means Evaluation (K = 2 to 6)
| K | Inertia | Silhouette Score |
| --- | --- | --- |
| 2.0 | 1473.63 | 0.5337 |
| 3.0 | 465.91 | 0.7 |
| 4.0 | 362.45 | 0.5825 |
| 5.0 | 305.23 | 0.5777 |
| 6.0 | 260.35 | 0.4919 |

**Choice of K = 3:** Inertia drops sharply from K=2 to K=3 and flattens afterward (clear elbow at K=3), while the silhouette score peaks at K=3. This indicates three well-separated, compact customer groups that align cleanly with distinct ordering behaviours (high-frequency loyalists, high-AOV regulars, and newer occasional buyers).

### Segment Profile Table
| segment | Customers | Mean_Orders_90d | Mean_AOV_INR | Mean_Tenure_Days | Order_Refund_Rate_Pct |
| --- | --- | --- | --- | --- | --- |
| Frequent Loyalists | 412 | 14.0 | 278.58 | 704.57 | 9.9 |
| High-Value Regulars | 270 | 5.12 | 740.0 | 510.99 | 12.78 |
| New / Occasional | 366 | 2.22 | 325.95 | 60.99 | 11.41 |
