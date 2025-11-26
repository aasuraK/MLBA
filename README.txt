Income Statement Fraud Detection Project

Folder structure:
- income_statements/
    - real/   (place your 100+ real income statement CSV files here)
    - fraud/  (place your 100+ fraudulent income statement CSV files here)
- output/      (auto-generated features dataset)
- models/      (trained model + metadata)
- data_prep.py (script to extract features from CSVs)
- train_model.py (script to train model and evaluate metrics)
- app.py (Streamlit app to check fraud/real for uploaded CSV)
- requirements.txt (dependencies)

Steps to run:
1. Install dependencies:
   pip install -r requirements.txt

2. Prepare data in the income_statements/real and income_statements/fraud folders.

3. Run feature extraction:
   python data_prep.py

4. Train and evaluate model:
   python train_model.py

5. Run app:
   streamlit run app.py
