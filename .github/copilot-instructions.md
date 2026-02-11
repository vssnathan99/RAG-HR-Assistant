# RAG HR Assistant - AI Coding Agent Instructions

## Project Overview

This is a **Retrieval-Augmented Generation (RAG) system** for answering HR policy questions. The system reads HR policy documents, indexes them into a vector database, and uses LLM-based retrieval to answer user queries with relevant policy context.

## Architecture & Data Flow

The codebase follows a modular **RAG pipeline**:

```
PDF Document → Text Extraction → Chunking → Embedding → Vector Store → Query Processing → LLM Response
```

### Core Components

1. **[pdfreader.py](pdfreader.py)** - Extracts text from PDF documents using `pypdf.PdfReader`
   - Input: PDF file path
   - Output: List of page strings
   - Used in data preparation phase

2. **[chunker.py](chunker.py)** - Splits extracted text into overlapping chunks
   - Default: 900 char chunks with 150 char overlap
   - Prevents semantic loss across chunk boundaries
   - Called after text extraction in processing pipeline

3. **[embedder.py](embedder.py)** - Converts text to vector embeddings
   - Uses OpenAI's `text-embedding-3-small` (1536-dim vectors)
   - Two functions:
     - `embed_chunks()` - batch embed document chunks for storage
     - `embed_User_query()` - embed single user query for search
   - Requires `OPENAI_API_KEY` environment variable

4. **[vectorstore.py](vectorstore.py)** - Manages Pinecone vector database operations
   - `store_in_pinecone()` - upserts chunk embeddings in 100-vector batches
   - `search_in_pinecone()` - retrieves top-4 relevant chunks by similarity
   - Uses namespaces for data organization
   - Requires `PINECONE_API_KEY` and `PINECONE_INDEX_NAME`

5. **[llm.py](llm.py)** - Generates responses from retrieved context
   - Model: `gpt-3.5-turbo`
   - System prompt constrains answers to provided context
   - Temperature: 0.4 (factual, less creative)
   - Requires `OPENAI_API_KEY`

6. **[QueryProcessor.py](QueryProcessor.py)** - Main entry point orchestrating the RAG flow
   - Calls: embed query → search vector store → generate LLM response
   - Example: queries "What is the work timing policy?"

7. **[dataprocessor.py](dataprocessor.py)** - Data ingestion pipeline
   - Loads HR policy PDF from `./resources/HRPolicy.pdf`
   - Currently demonstrates text extraction; chunking/embedding steps are commented out
   - Used for initial data preparation, not query-time

## Key Patterns & Conventions

### Configuration Management
- All external secrets/config via `.env` file (loaded with `python-dotenv`)
- Required env vars: `OPENAI_API_KEY`, `PINECONE_API_KEY`, `PINECONE_INDEX_NAME`
- Never commit `.env` or API keys to repository

### Type Hints
- Functions use Python type hints: `List[str]`, `List[float]`, etc.
- No TypeScript/strict typing - Python 3.6+ conventions

### Error Handling
- Minimal error handling currently; PDF reader raises `FileNotFoundError` if file missing
- LLM gracefully indicates when context is insufficient (via system prompt)

### Data Flow Considerations
- **Chunking strategy**: 900-char chunks prevent breaking across sentences/paragraphs
- **Embedding dimensions**: 1536 (fixed by OpenAI model - don't change)
- **Vector search**: Always retrieves top-4 chunks by default (configurable in `search_in_pinecone`)
- **Namespaces**: Support multiple document collections; empty string is default

## Critical Setup Steps

1. **Install dependencies**: `pip install -r requirements.txt`
   - Core libs: `pypdf`, `openai`, `pinecone`, `python-dotenv`

2. **Configure environment**:
   - Set `OPENAI_API_KEY` (GPT-3.5-turbo access)
   - Set `PINECONE_API_KEY` and `PINECONE_INDEX_NAME` (vector DB)

3. **Initial data load** (if modified):
   - Run `python dataprocessor.py` to test PDF reading
   - Uncomment chunking/embedding lines and run to populate Pinecone index

4. **Query the system**:
   - Run `python QueryProcessor.py` to test end-to-end RAG

## Common Development Tasks

### Adding New Documents
- Place PDF in `./resources/`
- Update `pdf_path` in [dataprocessor.py](dataprocessor.py)
- Uncomment embedding/storage lines and run to index

### Tuning Chunk Parameters
- Edit `chunk_size` and `chunk_overlap` in [chunker.py](chunker.py)
- Larger chunks = more context per query (higher embedding cost)
- More overlap = smoother transitions (higher total chunks)

### Adjusting Query Behavior
- Change `top_k` in [vectorstore.py](vectorstore.py) line to retrieve more/fewer chunks
- Modify system prompt in [llm.py](llm.py) to change answer style
- Adjust `temperature` in [llm.py](llm.py) (0.0 = deterministic, 1.0 = creative)

### Testing a Query
- Edit `user_query` in [QueryProcessor.py](QueryProcessor.py) main block and run directly

## Integration Points & External Dependencies

- **OpenAI API**: Handles embedding and LLM generation (embedding via `client.embeddings.create()`, completion via `chat.completions.create()`)
- **Pinecone**: Vector database for similarity search (initialized with `Pinecone(api_key=...)` and `index` object)
- **pypdf**: PDF text extraction (simple page iteration, no OCR)

## Notes for Future Enhancement

- Currently minimal logging; add logging module for debugging vector search scores
- Error handling could catch API rate limits, missing embeddings, empty search results
- Batch query processing not implemented (single query at a time)
- No caching of embeddings or search results between runs
