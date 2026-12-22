# API Request Log & Serving Benchmark (Part F)

## 1. Server Start-Up Command & Health Check

Exact command used to start the local server:
```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

**`GET /health`** — HTTP `200` | Response time: **`1653.79 ms`**
```json
{
  "status": "ok",
  "model_version": "v2",
  "risk_threshold": 0.2
}
```

## 2. Live Local POST Request & Response Logs

### POST /predict-risk

#### Case 1: Valid High-Risk Order (`ORD000266`)
- **HTTP Status:** `200`
- **Response Time:** **`278.49 ms`**

**Request JSON:**
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```

**Response JSON:**
```json
{
  "refund_probability": 0.840557,
  "risk_threshold": 0.2,
  "is_high_risk": true,
  "model_version": "v2"
}
```

#### Case 2: Valid Low-Risk Order (`ORD000002`)
- **HTTP Status:** `200`
- **Response Time:** **`30.97 ms`**

**Request JSON:**
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```

**Response JSON:**
```json
{
  "refund_probability": 0.075182,
  "risk_threshold": 0.2,
  "is_high_risk": false,
  "model_version": "v2"
}
```

#### Case 3: Invalid Payload (negative order value & bad `city_tier`)
- **HTTP Status:** `422`
- **Response Time:** **`5.47 ms`**

**Request JSON:**
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Tier-9",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": -500,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```

**Response JSON:**
```json
{
  "detail": [
    {
      "type": "literal_error",
      "loc": [
        "body",
        "city_tier"
      ],
      "msg": "Input should be 'Metro' or 'Tier-2'",
      "input": "Tier-9",
      "ctx": {
        "expected": "'Metro' or 'Tier-2'"
      }
    },
    {
      "type": "greater_than",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Input should be greater than 0",
      "input": -500,
      "ctx": {
        "gt": 0.0
      }
    }
  ]
}
```

### POST /triage

#### Case 1: Valid Late Delivery Ticket
- **HTTP Status:** `200`
- **Response Time:** **`46.89 ms`**

**Request JSON:**
```json
{
  "ticket_text": "My order has not arrived and it is 50 minutes late."
}
```

**Response JSON:**
```json
{
  "category": "late_delivery",
  "confidence": 0.9963
}
```

#### Case 2: Valid Payment Failure Ticket
- **HTTP Status:** `200`
- **Response Time:** **`29.3 ms`**

**Request JSON:**
```json
{
  "ticket_text": "UPI money debited from bank but order not confirmed."
}
```

**Response JSON:**
```json
{
  "category": "payment_failure",
  "confidence": 0.9937
}
```

#### Case 3: Invalid Payload (blank whitespace `ticket_text`)
- **HTTP Status:** `422`
- **Response Time:** **`4.24 ms`**

**Request JSON:**
```json
{
  "ticket_text": "   "
}
```

**Response JSON:**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "ticket_text"
      ],
      "msg": "Value error, ticket_text must not be empty or whitespace-only.",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

### POST /ask

#### Case 1: Valid Order Delay Query
- **HTTP Status:** `200`
- **Response Time:** **`242.32 ms`**

**Request JSON:**
```json
{
  "message": "ORD000266 was delivered so late, what do I get?",
  "session_id": "demo-01"
}
```

**Response JSON:**
```json
{
  "session_id": "demo-01",
  "answer": "Order ORD000266 (Bengaluru, UPI) had a delay of 104 minutes (promised 30 min, actual 134 min). Under Policy P01 you receive INR 100 wallet credit automatically within 24 hours. Model refund risk is 0.8406 (high refund risk). [P01]",
  "trace": [
    {
      "thought": "Valid order ID ORD000266 (found in message; classified as wrong_or_missing_item). Calling get_order_details first to verify the order exists.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ORD000266 verified (delay 104 min). Calling check_delay_compensation to apply Policy P01.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Checking refund-risk score for ORD000266 with predict_refund_risk.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "refund_probability": 0.840557,
        "risk_threshold": 0.2,
        "is_high_risk": true
      }
    }
  ]
}
```

#### Case 2: Valid Policy Question
- **HTTP Status:** `200`
- **Response Time:** **`98.89 ms`**

**Request JSON:**
```json
{
  "message": "How long does a card refund take?",
  "session_id": "demo-01"
}
```

**Response JSON:**
```json
{
  "session_id": "demo-01",
  "answer": "P02 - Refund Timelines: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "No order ID present (classified as refund_status, conf=0.98); calling search_policy to retrieve relevant care policies.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": {
        "top_policy_id": "P02",
        "top_score": 0.722183,
        "num_results": 3
      }
    }
  ]
}
```

#### Case 3: Invalid Payload (empty `message` and `session_id`)
- **HTTP Status:** `422`
- **Response Time:** **`3.38 ms`**

**Request JSON:**
```json
{
  "message": "",
  "session_id": ""
}
```

**Response JSON:**
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    },
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

## 3. Batch versus Real-Time Prediction (`src/predict.py`)

| Mode | Workload | Total Time (ms) | Per-Order Time (ms) |
| --- | --- | --- | --- |
| Real-time (`predict_one`) | 100 sequential calls | 2731.13 | 27.3113 |
| Batch (`predict_batch`) | 1 call over 4,000 orders | 202.79 | 0.0507 |

- **Speed-up per order (Batch vs Real-Time):** **538.7x faster** in batch mode.
- **Consistency verification (20 orders):**
  - Max `|predict_one - predict_batch|` in memory = **`0.00e+00`** (strictly `< 1e-9`).
  - Max `|predict_one - predict_batch|` after CSV write/re-read = **`0.00e+00`** (strictly `< 1e-6`).

### When to Use Each Mode
- **Real-time (`predict_one` via `/predict-risk` and `/ask`):** Use during live customer support chats and incoming ticket triage, where an agent or copilot needs an immediate refund-risk score for one specific order within milliseconds before deciding whether to trigger human review (Policy P12).
- **Batch (`predict_batch`):** Use for scheduled offline operations—such as a nightly or hourly job scoring all delivered orders to generate a proactive outreach list for care managers and to feed weekly drift-monitoring dashboards—because vectorised feature building and inference amortise overhead across thousands of orders at a fraction of the per-order latency.
