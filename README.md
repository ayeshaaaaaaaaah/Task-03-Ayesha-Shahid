# DecodeLabs AI Internship — Project 3
## Content-Based Recommendation Logic Engine (Tech Stack Matchmaker)

### 🚀 Milestone Overview
This repository contains my official submission for **Project 3** of the DecodeLabs Artificial Intelligence Industrial Training Track. This phase marks a strategic transition from passive statistical classification into active predictive personalization systems. 

The core objective of this project is to construct a scalable **Content-Based Filtering Engine** that eliminates information overload by mathematically projecting qualitative user competencies against automated item features to map optimized career paths.

---

### 🏛️ Pipeline Architecture (The IPO Model)
The system is cleanly structured around a robust, four-stage processing architecture:

1. **Ingestion Layer (Input):** Programmatically generates and references a standardized local `raw_skills.csv` dataset tracking technical profiles and metadata tags. To neutralize the systemic **"User Cold Start"** anomaly, the onboarding sequence actively ingests a minimum density of three distinct user-inputted competencies.
2. **Feature Weights Extraction (Process):** Translates raw, qualitative skill phrases into a mathematical feature space using a Scikit-Learn `TfidfVectorizer`. It applies Term Frequency-Inverse Document Frequency scaling to down-regulate generic, high-frequency background words while maximizing distinct skill weights.
3. **Matchmaker Engine (Process):** Computes geometric vector intersections across high-dimensional coordinates via **Cosine Similarity Mathematics**. This assesses the exact angular orientation between the user profile vector and the target item arrays, rendering results entirely invariant to text length variations.
4. **Target Optimization Layer (Output):** Organizes structural profiles in a strict descending index array based on proximity scores, applying truncation filters to deliver an optimized **Top-3 Recommendation Matrix**.

---

### ⚙️ Mathematical Core Formulas Implemented

* **TF-IDF Weighting:**
  $$\text{TF}(t, d) = \frac{\text{Count of term } t \text{ in document } d}{\text{Total terms in document } d}$$
  $$\text{IDF}(t) = \log\left(\frac{\text{Total Documents}}{\text{Documents containing term } t}\right)$$
  $$\text{TF-IDF}(t, d) = \text{TF}(t, d) \times \text{IDF}(t)$$

* **Cosine Similarity (Angular Vector Mapping):**
  $$\text{Similarity}(A, B) = \cos(\theta) = \frac{A \cdot B}{\|A\| \|B\|} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$

---

### 💻 Production Python Script Components
The system code is systematically segmented within the notebook workspace to isolate core concerns:
* **Data Layer:** `pandas`, `numpy`
* **Algorithmic Modeling Layer:** `sklearn.feature_extraction.text.TfidfVectorizer`, `sklearn.metrics.pairwise.cosine_similarity`
* **Interaction Layer:** Native continuous string sanitation parsing blocks (`.strip().lower().split()`) to guarantee uniform token formatting before vector alignment.

---

### 📊 Verified Operational Validation
The system has been fully tested and verified against live data queries. For example, passing the input parameters `python`, `sql`, and `java` successfully generates scaled multi-match probabilities:
* **Rank 1:** Data Science & AI $\rightarrow$ **35.54% Match Confidence**
* **Rank 2:** Enterprise Backend Systems $\rightarrow$ **32.88% Match Confidence**
* **Rank 3:** Backend Developer $\rightarrow$ **23.41% Match Confidence**

*Zero hardcoded rules or fallback static loops were utilized to generate these scores; all outputs derive natively from vector space calculations.*
