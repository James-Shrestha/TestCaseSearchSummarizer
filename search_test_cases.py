"""
Test Case Semantic Search Tool
==============================
Search for similar test cases using vector embeddings.

Usage:
    # Single query (CLI mode)
    python search_test_cases.py --query "login validation" --embeddings ./embeddings_output
    
    # Interactive mode
    python search_test_cases.py --interactive --embeddings ./embeddings_output
    
    # With AI summarization
    python search_test_cases.py --query "login" --embeddings ./embeddings_output --summarize --openai_url http://your-api-url
"""

import os
import json
import argparse
import glob
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
import re
from sentence_transformers import SentenceTransformer
from openai import OpenAI


class TestCaseSummarizer:
    """
    Summarizes test cases using OpenAI API.
    """
    
    def __init__(
        self,
        base_url: str,
        api_key: str = "unused",
        model: str = "default"
    ):
        """
        Initialize the summarizer.
        
        Args:
            base_url: Custom OpenAI API URL
            api_key: API key (default: 'unused' for custom endpoints)
            model: Model name (default: 'default')
        """
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key
        )
        self.model = model
    
    def summarize_test_cases(
        self,
        query: str,
        test_cases: List[Dict]
    ) -> Dict:
        """
        Summarize search results using LLM.
        
        Args:
            query: Original search query
            test_cases: List of test case results from search
            
        Returns:
            Structured summary response
        """
        if not test_cases:
            return {
                "query": query,
                "summary": "No matching test cases found in the provided test files for your query. Please try a different search term.",
                "test_cases": []
            }
        
        # Build context from test cases
        test_case_texts = []
        for i, tc in enumerate(test_cases, 1):
            test_case_texts.append(
                f"Test Case {i}:\n"
                f"Filename: {tc['filename']}\n"
                f"Similarity Score: {tc['similarity_score']:.2%}\n"
                f"Content:\n{tc.get('full_content', tc['preview'])}\n"
            )
        
        context = "\n---\n".join(test_case_texts)
        
#         prompt = f"""You are a QA assistant analyzing test cases. The user searched for: "{query}"

# Here are the matching test cases:

# {context}

# Provide a structured JSON response with:
# 1. "summary": A brief 2-3 sentence summary answering the user's query based on the test cases found
# 2. "test_cases": An array of objects, each containing:
#    - "filename": The test case filename
#    - "brief_summary": A one-sentence summary of what this test case covers
#    - "relevance": Why this test case matches the query

# Respond ONLY with valid JSON, no markdown or explanation."""

        prompt = f"""
        You are a QA assistant analyzing test cases. The user searched for: "{query}"

Here are the matching test cases:

{context}

Provide a structured JSON response with the format 'response': Provide the full details of the test case, along with a summary in English. If the test case matches, include the story info, sprint number, and filename. Make sure the response is clear and written in English sentences (not JSON). If there are irrelevant test cases, ignore them.
If I ask for a summary, provide a summary.
If I ask for sql query in the test case, provide only the sql query used in the test case if available. 
If I ask for test cases, provide the test case itself. 
If I ask for the count of test cases in a sprint or story, return the count. 
If I am unsure which test case I need but describe it, return a summary of test cases that match my description, including the story info, sprint number, and filename.

Respond ONLY with valid JSON, no markdown or explanation.
        """

        try:
            # print(f"AI Prompt: {prompt}")
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful QA assistant that analyzes test cases and provides structured summaries. Always respond with valid JSON."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.3
            )
            
            result_text = response.choices[0].message.content.strip()
            
            # Clean up response if wrapped in markdown
            if result_text.startswith("```"):
                result_text = result_text.split("\n", 1)[1]
                result_text = result_text.rsplit("```", 1)[0]
            
            result = json.loads(result_text)
            result["query"] = query
            return result
            
        except json.JSONDecodeError as e:
            return {
                "query": query,
                "summary": f"Error parsing AI response: {e}",
                "raw_response": result_text,
                "test_cases": []
            }
        except Exception as e:
            return {
                "query": query,
                "summary": f"Error calling AI API: {e}",
                "test_cases": []
            }


class TestCaseSearcher:
    """
    Semantic search engine for test cases using pre-computed embeddings.
    """
    
    def __init__(
        self,
        embeddings_path: str,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize the searcher with pre-computed embeddings.
        
        Args:
            embeddings_path: Path to embeddings directory or JSON file
            model_name: Must match the model used to generate embeddings
        """
        self.model_name = model_name
        self.model = None  # Lazy load
        self.documents = []
        self.embeddings = None
        
        self._load_embeddings(embeddings_path)
    
    def _load_embeddings(self, embeddings_path: str):
        """Load embeddings from file or directory."""
        path = Path(embeddings_path)
        
        # If directory, find the latest embeddings JSON file
        if path.is_dir():
            json_files = sorted(glob.glob(str(path / "embeddings_*.json")))
            if not json_files:
                raise FileNotFoundError(f"No embeddings JSON files found in {path}")
            embeddings_file = json_files[-1]  # Latest file
            print(f"Loading embeddings from: {embeddings_file}")
        else:
            embeddings_file = str(path)
        
        # Load JSON embeddings
        with open(embeddings_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.documents = data["documents"]
        self.embeddings = np.array([doc["embedding"] for doc in self.documents])
        self.model_name = data.get("model", self.model_name)
        
        print(f"Loaded {len(self.documents)} test cases")
        print(f"Embedding dimension: {self.embeddings.shape[1]}")
        print(f"Model: {self.model_name}")
    
    def _get_model(self) -> SentenceTransformer:
        """Lazy load the model."""
        if self.model is None:
            print("Loading search model...")
            self.model = SentenceTransformer(self.model_name)
        return self.model
    
    def search(
        self,
        query: str,
        top_k: int = 5,
        min_similarity: float = 0.8,
        preview_length: int = 300,
        include_full_content: bool = False
    ) -> List[Dict]:
        """
        Search for test cases similar to the query.
        
        Args:
            query: Search query text
            top_k: Maximum number of results to return
            min_similarity: Minimum similarity score threshold (0-1)
            preview_length: Number of characters for content preview
            include_full_content: Include full content (for summarization)
            
        Returns:
            List of matching test cases with scores
        """
        # Generate query embedding
        model = self._get_model()
        query_embedding = model.encode([query], normalize_embeddings=True)[0]

        # Detect explicit story-id filter (e.g., "STORY-101" or "story 101")
        story_match = re.search(r"\b(STORY[-\s]?\d+)\b", query, re.IGNORECASE)
        if story_match:
            story_id = story_match.group(1).upper().replace(' ', '-')
            story_pattern = re.compile(rf"\b{re.escape(story_id)}\b", re.IGNORECASE)
            candidate_indices = [i for i, doc in enumerate(self.documents) if story_pattern.search(doc.get('content', ''))]

            if candidate_indices:
                subset_embeddings = self.embeddings[candidate_indices]
                subset_similarities = np.dot(subset_embeddings, query_embedding)
                sorted_sub = np.argsort(subset_similarities)[::-1]
                sorted_indices = [candidate_indices[i] for i in sorted_sub]
            else:
                sorted_indices = []
        else:
            # Detect explicit sprint filter in the query (e.g. "sprint 23")
            sprint_match = re.search(r"sprint\s*(\d+)", query, re.IGNORECASE)
            if sprint_match:
                sprint_num = sprint_match.group(1)
                sprint_pattern = re.compile(rf"\bsprint\s*[:#]?\s*{re.escape(sprint_num)}\b", re.IGNORECASE)
                candidate_indices = [i for i, doc in enumerate(self.documents) if sprint_pattern.search(doc.get('content', ''))]

                # If we found candidate docs matching the sprint, restrict search to them
                if candidate_indices:
                    subset_embeddings = self.embeddings[candidate_indices]
                    subset_similarities = np.dot(subset_embeddings, query_embedding)
                    sorted_sub = np.argsort(subset_similarities)[::-1]
                    sorted_indices = [candidate_indices[i] for i in sorted_sub]
                else:
                    # No docs matched the sprint metadata — proceed but results will be empty
                    sorted_indices = []
            else:
                # Calculate cosine similarities across all documents
                similarities = np.dot(self.embeddings, query_embedding)
                # Get indices sorted by similarity (descending)
                sorted_indices = np.argsort(similarities)[::-1]
        
        # Filter and collect results
        results = []
        for idx in sorted_indices:
            # Compute score directly to support both full and filtered searches
            score = float(np.dot(self.embeddings[idx], query_embedding))
            
            # Stop if below threshold
            if score < min_similarity:
                break
            
            # Stop if we have enough results
            if len(results) >= top_k:
                break
            
            doc = self.documents[idx]
            content = doc["content"]
            
            # Create preview
            if len(content) > preview_length:
                preview = content[:preview_length].rsplit(' ', 1)[0] + "..."
            else:
                preview = content
            
            result = {
                "filename": doc["filename"],
                "file_path": doc["file_path"],
                "similarity_score": score,
                "preview": preview
            }
            
            if include_full_content:
                result["full_content"] = content
            
            results.append(result)
        
        return results
    
    def interactive_search(
        self,
        top_k: int = 5,
        min_similarity: float = 0.8
    ):
        """
        Run interactive search mode.
        
        Args:
            top_k: Maximum results per search
            min_similarity: Minimum similarity threshold
        """
        print("\n" + "=" * 60)
        print("TEST CASE SEMANTIC SEARCH - Interactive Mode")
        print("=" * 60)
        print(f"Settings: top_k={top_k}, min_similarity={min_similarity}")
        print("Type 'quit' or 'exit' to stop")
        print("Type 'settings' to change search parameters")
        print("=" * 60 + "\n")
        
        # Pre-load the model
        self._get_model()
        
        while True:
            try:
                query = input("\n🔍 Enter search query: ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if query.lower() == 'settings':
                try:
                    new_k = input(f"  top_k (current={top_k}): ").strip()
                    if new_k:
                        top_k = int(new_k)
                    new_sim = input(f"  min_similarity (current={min_similarity}): ").strip()
                    if new_sim:
                        min_similarity = float(new_sim)
                    print(f"  Updated: top_k={top_k}, min_similarity={min_similarity}")
                except ValueError as e:
                    print(f"  Invalid input: {e}")
                continue
            
            # Perform search
            results = self.search(
                query=query,
                top_k=top_k,
                min_similarity=min_similarity
            )
            
            # Display results
            self._display_results(query, results, min_similarity)
    
    def _display_results(
        self,
        query: str,
        results: List[Dict],
        min_similarity: float
    ):
        """Display search results in a formatted way."""
        print(f"\n{'─' * 60}")
        print(f"Results for: \"{query}\"")
        print(f"{'─' * 60}")
        
        if not results:
            print(f"\n⚠️  No matching test cases found in the provided test files.")
            print("   Suggestions:")
            print("   - Use different keywords or rephrase your query")
            print("   - Verify that relevant test cases exist in your test files")
            return
        
        print(f"Found {len(results)} matching test case(s):\n")
        
        for i, result in enumerate(results, 1):
            score_bar = "█" * int(result['similarity_score'] * 20)
            score_pct = result['similarity_score'] * 100
            
            print(f"  {i}. 📄 {result['filename']}")
            print(f"     Score: {score_pct:.1f}% {score_bar}")
            print(f"     Path:  {result['file_path']}")
            print(f"     ┌{'─' * 50}")
            
            # Format preview with indentation
            preview_lines = result['preview'].split('\n')
            for line in preview_lines[:8]:  # Limit preview lines
                print(f"     │ {line}")
            if len(preview_lines) > 8:
                print(f"     │ ...")
            print(f"     └{'─' * 50}")
            print()
    
    def _display_summary(self, summary: Dict):
        """Display AI-generated summary."""
        print(f"\n{'═' * 60}")
        print("🤖 AI SUMMARY")
        print(f"{'═' * 60}")
        
        # print(f"\n📋 Query: \"{summary.get('query', 'N/A')}\"")
        # print(f"\n📝 Summary:\n   {summary.get('summary', 'No summary available.')}")
        
        # test_cases = summary.get('test_cases', [])
        # if test_cases:
        #     print(f"\n📁 Test Case Summaries:")
        #     for i, tc in enumerate(test_cases, 1):
        #         print(f"\n   {i}. {tc.get('filename', 'Unknown')}")
        #         print(f"      Brief: {tc.get('brief_summary', 'N/A')}")
        #         print(f"      Relevance: {tc.get('relevance', 'N/A')}")

        print(f"\n \"{summary.get('response', 'N/A')}\"")
        
        print(f"\n{'═' * 60}")


def main():
    parser = argparse.ArgumentParser(
        description="Search for similar test cases using semantic embeddings"
    )
    parser.add_argument(
        "--query", "-q",
        type=str,
        help="Search query (for single search mode)"
    )
    parser.add_argument(
        "--embeddings", "-e",
        type=str,
        default="./embeddings_output",
        help="Path to embeddings directory or JSON file"
    )
    parser.add_argument(
        "--top_k", "-k",
        type=int,
        default=5,
        help="Maximum number of results to return"
    )
    parser.add_argument(
        "--min_similarity", "-s",
        type=float,
        default=0.8,
        help="Minimum similarity score threshold (0-1)"
    )
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Run in interactive mode"
    )
    parser.add_argument(
        "--summarize",
        action="store_true",
        help="Enable AI summarization of results"
    )
    parser.add_argument(
        "--openai_url",
        type=str,
        default=None,
        help="Custom OpenAI API URL (required if --summarize is used)"
    )
    parser.add_argument(
        "--openai_key",
        type=str,
        default="unused",
        help="OpenAI API key (default: 'unused')"
    )
    parser.add_argument(
        "--openai_model",
        type=str,
        default="default",
        help="OpenAI model name (default: 'default')"
    )
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.query and not args.interactive:
        parser.error("Either --query or --interactive must be specified")
    
    if args.summarize and not args.openai_url:
        parser.error("--openai_url is required when --summarize is enabled")
    
    # Initialize searcher
    try:
        searcher = TestCaseSearcher(
            embeddings_path=args.embeddings
        )
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return 1
    
    # Initialize summarizer if needed
    summarizer = None
    if args.summarize:
        summarizer = TestCaseSummarizer(
            base_url=args.openai_url,
            api_key=args.openai_key,
            model=args.openai_model
        )
        print(f"AI Summarization enabled (URL: {args.openai_url})")
    
    # Run in appropriate mode
    if args.interactive:
        searcher.interactive_search(
            top_k=args.top_k,
            min_similarity=args.min_similarity
        )
    else:
        results = searcher.search(
            query=args.query,
            top_k=args.top_k,
            min_similarity=args.min_similarity,
            include_full_content=args.summarize
        )
        searcher._display_results(args.query, results, args.min_similarity)
        
        # Generate AI summary if enabled
        if summarizer and results:
            print("\n⏳ Generating AI summary...")
            summary = summarizer.summarize_test_cases(args.query, results)
            searcher._display_summary(summary)
    
    return 0


if __name__ == "__main__":
    exit(main())
