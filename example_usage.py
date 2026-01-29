"""
Example: How to use the batch embeddings generator
"""

from batch_embeddings import TestCaseEmbeddingGenerator, find_similar_test_cases
import os

# Create sample test case files for demonstration
def create_sample_test_files():
    """Create sample test case files to demonstrate the tool."""
    sample_dir = "./sample_test_cases"
    os.makedirs(sample_dir, exist_ok=True)
    
    test_cases = {
        "STORY-101_Login_Validation.txt": """
Test Case: User Login Validation
Story ID: STORY-101
Sprint: Sprint 23

Preconditions:
- User must have valid credentials
- Application is accessible

Test Steps:
1. Navigate to login page
2. Enter valid username
3. Enter valid password
4. Click Login button

Expected Results:
- User should be redirected to dashboard
- Welcome message should display username
- Session should be created
        """,
        
        "STORY-102_Password_Reset.txt": """
Test Case: Password Reset Flow
Story ID: STORY-102
Sprint: Sprint 23

Preconditions:
- User account exists in system
- Email service is operational

Test Steps:
1. Click "Forgot Password" link
2. Enter registered email address
3. Click "Send Reset Link"
4. Check email for reset link
5. Click reset link
6. Enter new password
7. Confirm new password

Expected Results:
- Reset email should be sent within 2 minutes
- Link should expire after 24 hours
- New password should meet complexity requirements
        """,
        
        "STORY-103_Shopping_Cart.txt": """
Test Case: Add Items to Shopping Cart
Story ID: STORY-103
Sprint: Sprint 23

Preconditions:
- User is logged in
- Products are available in catalog

Test Steps:
1. Browse product catalog
2. Select a product
3. Choose quantity
4. Click "Add to Cart"
5. Verify cart badge updates
6. Navigate to cart page

Expected Results:
- Product should appear in cart
- Quantity should be correct
- Price calculation should be accurate
- Cart should persist across sessions
        """,
        
        "STORY-104_Payment_Processing.txt": """
Test Case: Credit Card Payment Processing
Story ID: STORY-104
Sprint: Sprint 24

Preconditions:
- Items in shopping cart
- Payment gateway is available

Test Steps:
1. Proceed to checkout
2. Enter shipping address
3. Select credit card payment
4. Enter card details
5. Click "Pay Now"

Expected Results:
- Payment should be processed successfully
- Order confirmation should be displayed
- Email receipt should be sent
- Inventory should be updated
        """,
        
        "STORY-105_Search_Functionality.txt": """
Test Case: Product Search Feature
Story ID: STORY-105
Sprint: Sprint 24

Preconditions:
- Product database is populated
- Search index is updated

Test Steps:
1. Click search bar
2. Enter product name
3. Press Enter or click search icon
4. Review search results

Expected Results:
- Relevant products should appear
- Results should be sorted by relevance
- Filters should be available
- No results message for invalid searches
        """
    }
    
    for filename, content in test_cases.items():
        filepath = os.path.join(sample_dir, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content.strip())
    
    print(f"Created {len(test_cases)} sample test case files in {sample_dir}")
    return sample_dir


def main():
    # Step 1: Create sample files
    print("=" * 60)
    print("STEP 1: Creating sample test case files")
    print("=" * 60)
    sample_dir = create_sample_test_files()
    
    # Step 2: Generate embeddings
    print("\n" + "=" * 60)
    print("STEP 2: Generating embeddings")
    print("=" * 60)
    
    generator = TestCaseEmbeddingGenerator(
        model_name="all-MiniLM-L6-v2",
        batch_size=32
    )
    
    stats = generator.process_directory(
        input_dir=sample_dir,
        output_dir="./embeddings_output",
        save_format="all"
    )
    
    print("\nProcessing Statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Step 3: Search for similar test cases
    print("\n" + "=" * 60)
    print("STEP 3: Finding similar test cases")
    print("=" * 60)
    
    # Find JSON file
    import glob
    json_files = glob.glob("./embeddings_output/embeddings_*.json")
    if json_files:
        embeddings_file = json_files[0]
        
        # Search query
        query = "user authentication and login security"
        print(f"\nSearch Query: '{query}'")
        print("-" * 40)
        
        results = find_similar_test_cases(
            query=query,
            embeddings_path=embeddings_file,
            top_k=3
        )
        
        for i, result in enumerate(results, 1):
            print(f"\n{i}. {result['filename']}")
            print(f"   Similarity: {result['similarity_score']:.4f}")
            print(f"   Preview: {result['content_preview'][:200]}...")


if __name__ == "__main__":
    main()
