# Lab 02 — AI in Everyday Challenges: *FoodLoop* (Group 3)

## Laboratory Session
- **Module:** PUSL 3205 – Large Language Models and Generative AI
- **Session:** Lab 02 – Prompt Engineering & AI in Everyday Life (Group 3: *The Food Waster*)
- **Artifacts:** [`group-activity/`](./group-activity), [`ppt_presentation/FoodLoop - Group 3 Presentation.pptx`](./ppt_presentation/FoodLoop%20-%20Group%203%20Presentation.pptx), [`screenshots/`](./screenshots)

## Objective
Apply Large Language Models (LLMs) and complementary machine learning techniques to solve an everyday university student challenge—reducing grocery/leftover food waste—through structured problem decomposition, prompt engineering, and system prototyping.

## Tasks and Implementation
1. **Problem Decomposition & Persona Alignment:** Used iterative LLM prompting to analyze hostel/boarding-house student constraints (limited cooking equipment, tight budgets, busy schedules).
2. **Architectural Separation of Concerns (ML vs. LLM):**
   - **Computer Vision / Barcode Parsing:** Automates item and quantity logging from receipts, barcodes, or photos.
   - **Random Forest Regressor (Tabular ML):** Learns personal purchase-consumption-waste ratios to recommend realistic shopping quantities.
   - **LLM Assistant (Generative AI):** Generates dorm-friendly recipes (<20 min, microwave/kettle/single hob) from expiring pantry items and drafts safety-tagged surplus marketplace listings.
3. **Prototyping & Pitch:** Designed end-to-end UI mock-ups and synthesized the solution into a group presentation (`FoodLoop - Group 3 Presentation.pptx`).

## Results and Evidence
- **Architecture & UI Mock-ups:**
  - [`screenshots/01-system-architecture.jpg`](./screenshots/01-system-architecture.jpg) — End-to-end data pipeline connecting SQL inventory, Vision, Random Forest Predictor, LLM Assistant, and Marketplace services.
  - [`screenshots/02-ui-inventory-dashboard.png`](./screenshots/02-ui-inventory-dashboard.png) — *My Pantry* dashboard with freshness indicators and *Use Soon* alerts.
  - [`screenshots/03-ui-llm-recipe-assistant.png`](./screenshots/03-ui-llm-recipe-assistant.png) — *AI Recipe Assistant* generating *Creamy Spinach & Cheese Toast* from expiring items.
  - [`screenshots/04-ui-student-marketplace.png`](./screenshots/04-ui-student-marketplace.png) — *Campus Food Marketplace* peer-to-peer surplus sharing feed.
- **Group Documentation:** [`group-activity/activity-outcomes.md`](./group-activity/activity-outcomes.md), [`group-activity/discussion-summary.md`](./group-activity/discussion-summary.md), [`group-activity/group-members.md`](./group-activity/group-members.md).

## Observations
- Separating deterministic tabular forecasting (Random Forest) from generative text tasks (LLM) yields a more reliable and cost-effective architecture than forcing an LLM to do numerical prediction.
- Explicit prompt constraints (equipment limits, prep time, allergen/expiry tags) are essential for safe, practical student outputs.

## Learning Outcomes
- Applied structured prompt engineering for ideation, constraint enforcement, and content generation.
- Designed a hybrid ML + LLM product architecture with explicit safety, cold-start, and ethical guardrails.
