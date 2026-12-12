# Krystal - your personal AI research assistant
*Answering your questions, Krystal Klear*

### 👥 **Team Members**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Brando Budhan    | @Bran7astic  | Ingestion, Frontend             |
| Arushi Agarwal   | @arushi-a1    | Validation  |
| Michelle Hong     | @seashello  | Retrieval                |

---

## 🎯 **Project Highlights**

- Developed a Retrieval Augmented Generation (RAG) chatbot, turning advanced AI Research into relevant business insights for KPMG.
- Locally-ran application and easy-to-use interface for any user.

---

## 👩🏽‍💻 **Setup and Installation**

<!-- **Provide step-by-step instructions so someone else can run your code and reproduce your results. Depending on your setup, include:**

* How to clone the repository
* How to install dependencies
* How to set up the environment
* How to access the dataset(s)
* How to run the notebook or scripts -->

Before installing, ensure you have the following tools installed: 
* **Conda:** https://www.anaconda.com/download/success?reg=auth

---
1. Clone the repository to your machine by running

    ```
    git clone https://github.com/Break-Through-Tech/KPMG-1L-ai-research-intelligence-agent-for-business-insight-translation.git
    ```
    ```
    cd KPMG-1L-ai-research-intelligence-agent-for-business-insight-translation
    ```

2. Create and activate Conda environment from environment.yml by running 
    ```
    conda env create -f environment.yml
    ```
    ```
    conda activate KPMG_1L
    ```

3. To install new packages:

    ```
    conda install <package name>
    conda env export --from-history > environment.yml
    ```
4. Everytime you pull new code, update your conda environment by running
    ```
    conda activate KPMG_1L

    conda env update --file environment.yml --prune
    ```

5. To use modules from the conda environment in a `.ipynb` jupyter notebook file:
    1. Open your `.ipynb` file in VS Code.
    2. Look at the top-right corner of the notebook window and click on Select Kernel (or click the existing kernel name if one is already selected).
    3. In the dropdown palette that opens, choose Python Environments...
    4. Select your specific Conda environment from the list. It should look something like: 
    `KPMG_1L (Python 3.14.7)`

6. Within this folder, create a `.env` file at the root (within the main folder). Within your .env, set `API_KEY` to a Gemini API key.
   ```
   API_KEY = ...
   ```
---
## Running Krystal
1. Enter this command into your terminal to run the backend:
    ```
    cd backend
    uvicorn main:app --reload --port 8000
    ```
2. To run the frontend, n a separate terminal:
   ```
   cd frontend
   npm run dev
   ```

Once both the frontend and backend are run, Krystal is ready to help!  

---

## 🏗️ **Project Overview**

- KPMG is a global leader in audit, tax, and advisory services, providing insights and expertise to a diverse clientele across various industries and countries
- With new research published every day, there is new information that can be useful and applied to any setting. However, with so much information, it is difficult to ingest everything at scale.
- This project enables efficiently monitoring and operationalizing the rapidly growing volume of AI research within a business setting. Turning technical knowledge into tangible solutions for non-technical leaders is extremely valuable.

---

## 📊 **Data Exploration**

* ArXiv is an open-source archive for millions of research papers. Hundreds of new papers are added every day in the growing field of Artificial Intelligence, which may be relevant for business needs.
* Each research paper contains an abstract, and detailed methodologies following it. Technical language creates a barrier between AI researchers and business leaders. 

---

## 🧠 **RAG Process**

## How RAG (Retrieval-Augmented Generation) Works

RAG lets a language model look up relevant information before answering, so responses can draw on your own or up-to-date data.

```mermaid
flowchart TD
    subgraph Indexing["1. Indexing (done ahead of time)"]
        A[Documents] --> B[Split into chunks]
        B --> C[Create embeddings]
        C --> D[(Vector database)]
    end

    subgraph Query["2. Query time"]
        E[User question] --> F[Embed question]
        F --> G[Retrieve relevant chunks directly from ArXiv]
        E --> H[Build prompt: question + chunks]
        G --> H
        H --> I[LLM -- we are using gemini-3.5-flash-lite]
        I --> J[Grounded answer]
    end

    D --> G
```

---

## 📈 **Results & Key Findings**

* New and complex information is condensed into readable paragraphs, understandable by anyone.
* Within a test-set of 75 questions, we tested our model and used it to improve.
  1.  The model was too cautious at first, refusing 8 of 10 valid questions
      - Fixed by rewording its instructions
  2.  The live search was too narrow (30 days, one category)
      - Fixed by widening to 6 months and 3 categories
  3. Near-miss questions score as high as real ones (up to 0.58 vs. a 0.47 floor for real questions)
      - Fixed by adding a score cutoff and making model confirm the passages actually answer the question first


---

## 🚀 **Next Steps**

* Optmizing time complexity: a new search takes over a minute to run
* Improving compute power: runs on a laptop on free-tier models (~15 AI requests a minute)
* Sourcing: include sources in responses, and combines sources

---

## 📝 **License**

This project is licensed under the MIT License.

---

## 🙏 **Acknowledgements** 

Thank you to Deanna DiMonte and Lauren Fang for their generous help and support throughout this project!
