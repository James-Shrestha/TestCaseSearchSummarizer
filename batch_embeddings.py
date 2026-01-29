"""
Batch Vector Embeddings Generator for Test Case Files
======================================================
Processes thousands of text files containing test cases and generates
vector embeddings using Sentence-BERT.

Usage:
    python batch_embeddings.py --input_dir ./test_cases --output_dir ./embeddings
"""

import os
import json
import logging
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TestCaseEmbeddingGenerator:
    """
    Generates vector embeddings for test case files using Sentence-BERT.
    Optimized for processing thousands of files efficiently.
    """
    
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        batch_size: int = 64,
        max_seq_length: int = 512
    ):
        """
        Initialize the embedding generator.
        
        Args:
            model_name: Sentence-BERT model to use
                - "all-MiniLM-L6-v2": Fast, good quality (384 dims)
                - "all-mpnet-base-v2": Higher quality, slower (768 dims)
                - "paraphrase-multilingual-MiniLM-L12-v2": For multilingual
            batch_size: Number of texts to encode at once
            max_seq_length: Maximum sequence length (truncates longer texts)
        """
        logger.info(f"Loading model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.model_name = model_name
        logger.info(f"Model loaded. Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
    
    def read_text_file(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """
        Read a text file and extract content with metadata.
        
        Args:
            file_path: Path to the text file
            
        Returns:
            Dictionary with file content and metadata
        """
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read().strip()
            
            # Extract metadata from filename (customize based on your naming convention)
            # Example: "STORY-123_TestCase_Login.txt" -> story_id: "STORY-123"
            filename = file_path.stem
            
            return {
                "file_path": str(file_path),
                "filename": filename,
                "content": content,
                "char_count": len(content),
                "word_count": len(content.split()),
                "file_size_bytes": file_path.stat().st_size,
                "modified_time": datetime.fromtimestamp(
                    file_path.stat().st_mtime
                ).isoformat()
            }
        except Exception as e:
            logger.error(f"Error reading {file_path}: {e}")
            return None
    
    def discover_files(
        self,
        input_dir: str,
        extensions: List[str] = ['.txt', '.md', '.text'],
        recursive: bool = True
    ) -> List[Path]:
        """
        Discover all text files in the input directory.
        
        Args:
            input_dir: Directory containing test case files
            extensions: File extensions to process
            recursive: Whether to search subdirectories
            
        Returns:
            List of file paths
        """
        input_path = Path(input_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        
        files = []
        pattern = '**/*' if recursive else '*'
        
        for ext in extensions:
            files.extend(input_path.glob(f"{pattern}{ext}"))
        
        logger.info(f"Found {len(files)} files to process")
        return sorted(files)
    
    def load_all_files(
        self,
        file_paths: List[Path],
        num_workers: int = 4
    ) -> List[Dict[str, Any]]:
        """
        Load all files using parallel I/O.
        
        Args:
            file_paths: List of file paths to read
            num_workers: Number of parallel workers for file I/O
            
        Returns:
            List of file data dictionaries
        """
        logger.info(f"Loading {len(file_paths)} files with {num_workers} workers...")
        
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            results = list(tqdm(
                executor.map(self.read_text_file, file_paths),
                total=len(file_paths),
                desc="Reading files"
            ))
        
        # Filter out failed reads
        valid_results = [r for r in results if r is not None]
        logger.info(f"Successfully loaded {len(valid_results)}/{len(file_paths)} files")
        
        return valid_results
    
    def generate_embeddings(
        self,
        texts: List[str],
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings
            show_progress: Whether to show progress bar
            
        Returns:
            NumPy array of embeddings
        """
        logger.info(f"Generating embeddings for {len(texts)} texts...")
        
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True  # L2 normalize for cosine similarity
        )
        
        logger.info(f"Generated embeddings shape: {embeddings.shape}")
        return embeddings
    
    def process_directory(
        self,
        input_dir: str,
        output_dir: str,
        save_format: str = "all",
        chunk_size: int = 5000
    ) -> Dict[str, Any]:
        """
        Process all files in a directory and generate embeddings.
        
        Args:
            input_dir: Directory containing test case files
            output_dir: Directory to save embeddings
            save_format: "json", "numpy", "pickle", or "all"
            chunk_size: Save in chunks for very large datasets
            
        Returns:
            Processing statistics
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Discover and load files
        file_paths = self.discover_files(input_dir)
        file_data = self.load_all_files(file_paths)
        
        if not file_data:
            logger.warning("No valid files found to process")
            return {"status": "error", "message": "No valid files found"}
        
        # Extract texts for embedding
        texts = [item["content"] for item in file_data]
        
        # Generate embeddings
        embeddings = self.generate_embeddings(texts)
        
        # Combine data with embeddings
        results = []
        for i, item in enumerate(file_data):
            results.append({
                "id": i,
                "file_path": item["file_path"],
                "filename": item["filename"],
                "content": item["content"],
                "metadata": {
                    "char_count": item["char_count"],
                    "word_count": item["word_count"],
                    "file_size_bytes": item["file_size_bytes"],
                    "modified_time": item["modified_time"]
                },
                "embedding": embeddings[i].tolist()  # Convert for JSON serialization
            })
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        stats = self._save_results(results, embeddings, output_path, save_format, timestamp)
        
        return {
            "status": "success",
            "files_processed": len(results),
            "embedding_dimension": embeddings.shape[1],
            "model_used": self.model_name,
            "output_directory": str(output_path),
            **stats
        }
    
    def _save_results(
        self,
        results: List[Dict],
        embeddings: np.ndarray,
        output_path: Path,
        save_format: str,
        timestamp: str
    ) -> Dict[str, str]:
        """Save results in specified format(s)."""
        saved_files = {}
        
        # Save as JSON (includes content and metadata)
        if save_format in ["json", "all"]:
            json_path = output_path / f"embeddings_{timestamp}.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump({
                    "model": self.model_name,
                    "embedding_dimension": embeddings.shape[1],
                    "total_documents": len(results),
                    "generated_at": datetime.now().isoformat(),
                    "documents": results
                }, f, indent=2)
            saved_files["json"] = str(json_path)
            logger.info(f"Saved JSON: {json_path}")
        
        # Save embeddings as NumPy (efficient for large datasets)
        if save_format in ["numpy", "all"]:
            npy_path = output_path / f"embeddings_{timestamp}.npy"
            np.save(npy_path, embeddings)
            saved_files["numpy"] = str(npy_path)
            logger.info(f"Saved NumPy: {npy_path}")
            
            # Save metadata separately for numpy format
            metadata_path = output_path / f"metadata_{timestamp}.json"
            metadata = [{
                "id": r["id"],
                "file_path": r["file_path"],
                "filename": r["filename"],
                "metadata": r["metadata"]
            } for r in results]
            with open(metadata_path, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2)
            saved_files["metadata"] = str(metadata_path)
        
        # Save as pickle (fastest load time)
        if save_format in ["pickle", "all"]:
            import pickle
            pkl_path = output_path / f"embeddings_{timestamp}.pkl"
            with open(pkl_path, 'wb') as f:
                pickle.dump({
                    "embeddings": embeddings,
                    "results": results,
                    "model": self.model_name
                }, f)
            saved_files["pickle"] = str(pkl_path)
            logger.info(f"Saved Pickle: {pkl_path}")
        
        return saved_files


def find_similar_test_cases(
    query: str,
    embeddings_path: str,
    model_name: str = "all-MiniLM-L6-v2",
    top_k: int = 5
) -> List[Dict]:
    """
    Find test cases similar to a query text.
    
    Args:
        query: Search query text
        embeddings_path: Path to saved embeddings JSON
        model_name: Must match the model used for generating embeddings
        top_k: Number of results to return
        
    Returns:
        List of similar test cases with scores
    """
    # Load embeddings
    with open(embeddings_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    documents = data["documents"]
    embeddings = np.array([doc["embedding"] for doc in documents])
    
    # Generate query embedding
    model = SentenceTransformer(model_name)
    query_embedding = model.encode([query], normalize_embeddings=True)[0]
    
    # Calculate cosine similarities
    similarities = np.dot(embeddings, query_embedding)
    
    # Get top-k results
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        results.append({
            "filename": documents[idx]["filename"],
            "file_path": documents[idx]["file_path"],
            "similarity_score": float(similarities[idx]),
            "content_preview": documents[idx]["content"][:500] + "..."
            if len(documents[idx]["content"]) > 500 else documents[idx]["content"]
        })
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="Generate vector embeddings for test case files"
    )
    parser.add_argument(
        "--input_dir", "-i",
        type=str,
        required=True,
        help="Directory containing test case text files"
    )
    parser.add_argument(
        "--output_dir", "-o",
        type=str,
        default="./embeddings_output",
        help="Directory to save embeddings"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="all-MiniLM-L6-v2",
        choices=[
            "all-MiniLM-L6-v2",
            "all-mpnet-base-v2",
            "paraphrase-multilingual-MiniLM-L12-v2"
        ],
        help="Sentence-BERT model to use"
    )
    parser.add_argument(
        "--batch_size", "-b",
        type=int,
        default=64,
        help="Batch size for encoding"
    )
    parser.add_argument(
        "--format", "-f",
        type=str,
        default="all",
        choices=["json", "numpy", "pickle", "all"],
        help="Output format"
    )
    
    args = parser.parse_args()
    
    # Initialize and run
    generator = TestCaseEmbeddingGenerator(
        model_name=args.model,
        batch_size=args.batch_size
    )
    
    stats = generator.process_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        save_format=args.format
    )
    
    print("\n" + "=" * 50)
    print("PROCESSING COMPLETE")
    print("=" * 50)
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
