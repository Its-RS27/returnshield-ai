# ReturnShield AI — System Specification

## 1. Objective
An Industrial Engineering & Reverse-Logistics Triage Dashboard that simulates a 4-stage e-commerce return hub, detects station bottlenecks, optimizes worker allocation, and uses Gemini AI to classify return notes and answer "What-If" operational scenarios.

## 2. Warehouse Flow (4 Stages)
1. **Receiving Dock** (Scanning & unloading)
2. **Inspection & Grading** (Quality check & disposition)
3. **Refurbish & Repack** (Cleaning, re-boxing, relabeling)
4. **Restock / Liquidation Dispatch** (Put-away or bulk salvage)

## 3. Dataset Schema (`returns_data.csv`)
- `return_id`: String (e.g., RET-1001)
- `timestamp`: Datetime over a 30-day period
- `category`: Electronics, Apparel, Home & Kitchen, Footwear
- `item_value_inr`: Float (₹500 to ₹25,000)
- `return_reason`: Size Issue, Damaged Box, Defective Item, Changed Mind, Wrong Item Sent
- `customer_note`: Realistic text note describing condition
- `inspection_mins`: Float (processing time at Inspection)
- `refurb_mins`: Float (processing time at Refurbish; 0 if scrapped/direct restock)
- `true_disposition`: Restock, Refurbish, Liquidate, Scrap

## 4. Tech Stack & Modular Files
- `data_gen.py`: Generates 2,000 rows of synthetic return data into `returns_data.csv`.
- `ie_engine.py`: Deterministic IE math (Arrival Rate, Service Rate, Utilization, Little's Law WIP, Bottleneck identification, and `scipy.optimize` worker allocation).
- `ai_advisor.py`: Uses `google-genai` SDK to triage raw customer notes and generate Lean Six Sigma floor recommendations.
- `app.py`: Clean Streamlit + Plotly dashboard combining live KPIs, what-if sliders, and the AI copilot.