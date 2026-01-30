# TestCaseSearchSummarizer

## Prerequisites

- Python 3.14.2

## Steps to run 

### Setup a virtual environment (recommended)

Run the following code in the root directory of the project
```sh
python -m venv venv
```
```sh
.\venv\Scripts\activate

# use command 'deactivate' to exit out of the virtual environment
```

### Install all dependencies
```sh
pip install -r requirements.txt
```

### Generate the sample test cases and embeddings for the sample test cases
```sh
python example_usage.py
```

### Search the sample test case with user query
```sh
python search_test_cases.py --query "give me test cases related to shopping cart" --embeddings ./embeddings_output --similarity-score 0.3 --summarize --openai_url https://api.llm7.io/v1
```
