"""
Quick test script to verify Approach 3 implementation works correctly.
"""
from rag_utils import SimpleRAG, extract_text_from_txt
from pathlib import Path
import sys

def test_basic_functionality():
    """Test basic RAG functionality."""
    print("="*80)
    print("TESTING APPROACH 3 IMPLEMENTATION")
    print("="*80)
    
    # Test 1: Check if data file exists
    print("\n[Test 1] Checking for data files...")
    data_dir = Path("data")
    txt_files = list(data_dir.glob("*.txt"))
    
    if not txt_files:
        print("❌ FAIL: No .txt files found in data/ directory")
        return False
    
    print(f"✓ Found {len(txt_files)} text file(s): {txt_files[0].name}")
    
    # Test 2: Load and chunk text
    print("\n[Test 2] Loading and chunking text...")
    try:
        text = extract_text_from_txt(txt_files[0])
        print(f"✓ Loaded {len(text)} characters")
        
        rag = SimpleRAG(chunk_size=800, overlap=100)
        chunks = rag.chunk_text(text)
        print(f"✓ Created {len(chunks)} chunks")
        
        if len(chunks) == 0:
            print("❌ FAIL: No chunks created")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Error loading/chunking: {e}")
        return False
    
    # Test 3: Create embeddings
    print("\n[Test 3] Creating embeddings...")
    try:
        # Test with first chunk
        embedding = rag.get_embedding(chunks[0][:100])
        print(f"✓ Created embedding of dimension {len(embedding)}")
        
        if len(embedding) == 0:
            print("❌ FAIL: Empty embedding")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Error creating embedding: {e}")
        print(f"   Make sure OPENAI_API_KEY is set in your environment")
        return False
    
    # Test 4: Index the document
    print("\n[Test 4] Indexing document...")
    try:
        rag.index_text(text)
        print(f"✓ Indexed {len(rag.chunks)} chunks")
        print(f"✓ Created {rag.embeddings.shape} embeddings array")
        
    except Exception as e:
        print(f"❌ FAIL: Error indexing: {e}")
        return False
    
    # Test 5: Perform a query
    print("\n[Test 5] Performing test query...")
    try:
        response = rag.query(
            "What is this document about?",
            top_k=2,
            show_context=False
        )
        print(f"✓ Query successful")
        print(f"✓ Response length: {len(response)} characters")
        print(f"\nSample response (first 200 chars):")
        print("-" * 80)
        print(response[:200] + "..." if len(response) > 200 else response)
        print("-" * 80)
        
    except Exception as e:
        print(f"❌ FAIL: Error querying: {e}")
        return False
    
    # Test 6: Check cosine similarity
    print("\n[Test 6] Testing cosine similarity...")
    try:
        import numpy as np
        vec1 = np.array([1.0, 0.0, 0.0])
        vec2 = np.array([1.0, 0.0, 0.0])
        vec3 = np.array([0.0, 1.0, 0.0])
        
        sim_same = rag.cosine_similarity(vec1, vec2)
        sim_diff = rag.cosine_similarity(vec1, vec3)
        
        print(f"✓ Similarity (same vectors): {sim_same:.4f} (expected ~1.0)")
        print(f"✓ Similarity (different vectors): {sim_diff:.4f} (expected ~0.0)")
        
        if abs(sim_same - 1.0) > 0.01 or abs(sim_diff) > 0.01:
            print("❌ FAIL: Cosine similarity calculation incorrect")
            return False
            
    except Exception as e:
        print(f"❌ FAIL: Error testing cosine similarity: {e}")
        return False
    
    print("\n" + "="*80)
    print("✅ ALL TESTS PASSED!")
    print("="*80)
    print("\nYour Approach 3 implementation is working correctly!")
    print("\nNext steps:")
    print("  - Run: python 1-app-query.py")
    print("  - Run: python 2-app-front-end.py")
    print("  - Run: python 3-app-log.py")
    
    return True


if __name__ == "__main__":
    try:
        success = test_basic_functionality()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

