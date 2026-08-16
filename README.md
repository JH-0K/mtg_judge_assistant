Setup

pip install -r requirements.txt

Install Ollama from ollama.com, then ollama pull llama3.1:8b

Download the Comprehensive Rules TXT from the official Wizards rules page and save it as data/comprehensive_rules.txt

python download_data.py to grab card data (~150 MB, one time)

streamlit run app.py, then click "Build / rebuild rules database" in the sidebar.
